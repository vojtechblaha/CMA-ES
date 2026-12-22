"""E03 input-design pilot: score variants on development functions, then compare them.

Each pilot model is trained without one split of five development functions and scored on that
split (Kendall loss). The design is chosen on these ten functions only, so final results must
also be reported on the other fourteen.

score:     one checkpoint on its split -> states.npz
summarize: all <variant>_<split>/states.npz -> pilot.json and a printed table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.ranking import ranking_distance  # noqa: E402
from scripts.local.analyze_pfn_offline import RUN_PATTERN, predict_run, read_greedy, score_function  # noqa: E402
from scripts.local.e00_validation import PORTFOLIO, require  # noqa: E402

METRIC = "kendall"
WARMUP_GENERATIONS = 10
SPLITS = {"A": (3, 8, 12, 17, 22), "B": (2, 7, 11, 16, 21)}
VARIANTS = ("raw", "scaled", "recent", "both")


def score(corpus: Path, checkpoint: Path, split: str, output: Path, device: str) -> None:
    import torch

    from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
    from pfn_cmaes.decision.recent_accuracy import RecentLosses

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(tuple(saved["surrogate_names"]) == PORTFOLIO, "Checkpoint portfolio mismatch")
    config = PFNDecisionConfig(**{**saved["pfn_config"], "device": device, "checkpoint_path": str(checkpoint)})
    models = {METRIC: PFNDecisionModel(config=config)}
    arrays: dict[str, list] = {"function": [], "instance": [], "loss": [], "logit": []}
    for path in sorted(corpus.glob("f*_i*_d5_s*/dataset.jsonl")):
        function, instance = map(int, RUN_PATTERN.fullmatch(path.parent.name).groups()[:2])
        require(function in SPLITS[split], f"{path.parent.name} is not in split {split}")
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if config.recent_losses:
            recent = RecentLosses(path.parent.name, PORTFOLIO, METRIC)
            for row in rows:
                row["metadata"]["recent_losses"] = recent.features()
                recent.update(row)
        rows = rows[WARMUP_GENERATIONS:]
        require(rows, f"No eligible states in {path.parent.name}")
        arrays["logit"].append(predict_run(rows, models)[METRIC])
        arrays["loss"].append(
            [[ranking_distance(r["true_ranks"], r["surrogate_ranks"][n], METRIC) for n in PORTFOLIO] for r in rows]
        )
        arrays["function"].append(np.full(len(rows), function))
        arrays["instance"].append(np.full(len(rows), instance))
    require({int(f[0]) for f in arrays["function"]} == set(SPLITS[split]), f"Split {split} is incomplete")
    np.savez_compressed(output, **{key: np.concatenate(value) for key, value in arrays.items()})


def summarize(states: dict[tuple[str, str], Path], greedy: dict) -> dict:
    """`states` maps (variant, split) to a states.npz; every variant must cover both splits."""
    report = {}
    for variant in VARIANTS:
        rows = []
        for split, functions in SPLITS.items():
            data = np.load(states[(variant, split)])
            training = sorted({f for f, m in greedy if m == METRIC} - set(functions))
            constant = np.mean([greedy[(f, METRIC)]["mean_loss"] for f in training], axis=0)
            sbs = int(np.argmin(constant))
            for function in functions:
                runs = []
                for instance in np.unique(data["instance"][data["function"] == function]):
                    mask = (data["function"] == function) & (data["instance"] == instance)
                    runs.append({"losses": {METRIC: data["loss"][mask]}, "logits": {METRIC: data["logit"][mask]}})
                row = score_function(runs, METRIC, constant, sbs)
                reference = greedy[(function, METRIC)]
                require(
                    np.allclose(reference["mean_loss"], row["mean_loss"], rtol=0, atol=1e-9),
                    f"GREEDY report covers different states: f{function}",
                )
                greedy_loss = reference["greedy"][str(reference["chosen_k"])]["loss"]
                row.update(function=function, sbs_loss=row["mean_loss"][sbs], greedy_loss=greedy_loss)
                rows.append(row)
        mean = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0] if k != "function"}
        gap = mean["sbs_loss"] - mean["oracle_loss"]
        report[variant] = {
            "pfn_loss": float(mean["pfn_loss"]),
            "sbs_loss": float(mean["sbs_loss"]),
            "oracle_loss": float(mean["oracle_loss"]),
            "gap_closed": float((mean["sbs_loss"] - mean["pfn_loss"]) / gap),
            "greedy_gap_closed": float((mean["sbs_loss"] - mean["greedy_loss"]) / gap),
            "centered_skill": float(1 - mean["centered_mse"] / mean["constant_centered_mse"]),
            "departs_from_sbs": float(mean["departs_from_sbs"]),
            "gain_over_sbs_per_function": {
                str(r["function"]): float(r["sbs_loss"] - r["pfn_loss"])
                for r in sorted(rows, key=lambda r: r["function"])
            },
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("score")
    one.add_argument("--corpus-root", type=Path, required=True)
    one.add_argument("--checkpoint", type=Path, required=True)
    one.add_argument("--split", choices=sorted(SPLITS), required=True)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--device", default="cpu")
    every = commands.add_parser("summarize")
    every.add_argument("--pilot-root", type=Path, required=True, help="Folder with <variant>_<split>/attempt_*/")
    every.add_argument("--greedy", type=Path, required=True)
    every.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new --output; existing results are preserved")
    if args.command == "score":
        score(args.corpus_root, args.checkpoint, args.split, args.output, args.device)
        return 0
    states = {}
    for variant in VARIANTS:
        for split in SPLITS:
            done = [
                status.parent
                for status in (args.pilot_root / f"{variant}_{split}").glob("attempt_*/status.txt")
                if status.read_text(encoding="utf-8").split() == ["exit_code=0", "stage=completed"]
            ]
            require(len(done) == 1, f"{variant}_{split}: {len(done)} completed attempts, expected one")
            states[(variant, split)] = done[0] / "states.npz"
    report = summarize(states, read_greedy(args.greedy))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for variant, r in report.items():
        print(
            f"{variant:7s} loss {r['pfn_loss']:.4f} (SBS {r['sbs_loss']:.4f}, oracle {r['oracle_loss']:.4f}) "
            f"gap closed {r['gap_closed']:+.3f} (GREEDY {r['greedy_gap_closed']:+.3f}) "
            f"centered skill {r['centered_skill']:+.3f} departs from SBS {r['departs_from_sbs']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
