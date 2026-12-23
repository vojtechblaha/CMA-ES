"""Held-out offline evaluation of the custom-PFN ranking selectors (E03).

Each function's states are scored by the checkpoint trained without that function. Same states
and aggregation as E01 and GREEDY: at least 100 prior true evaluations; state mean within run,
equal runs within function, equal functions. Reports:

- selection: loss of the chosen surrogate, regret against the per-state oracle and SBS-VBS gap
  closed, next to the best fixed surrogate (SBS) and optionally GREEDY from its own report;
- prediction: squared error against a constant per-surrogate predictor (mean training-function
  loss). The centered error removes each state's mean over surrogates, so it measures only what
  selection can use: differences between surrogates in the same state;
- behavior: action shares of PFN and oracle, and how often PFN departs from the SBS.

These are states from pure CMA-ES trajectories, so nothing here is an online result.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.ranking import RANKING_METRICS, ranking_distance  # noqa: E402
from scripts.local.e00_validation import CONTROL, PORTFOLIO, require  # noqa: E402

RUN_PATTERN = re.compile(r"f(\d+)_i(\d+)_d(\d+)_s(\d+)")
POPULATION = 10
BATCH_SIZE = 64


def load_models(models_root: Path, function: int, dimension: int) -> dict:
    """One held-out checkpoint per metric, rejected if it saw this function."""
    import torch

    from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel

    models = {}
    for metric in RANKING_METRICS:
        path = models_root / f"decision_model_dim{dimension}_heldout_f{function}_ranking_{metric}.pt"
        require(path.is_file(), f"Missing checkpoint: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(saved["held_out_function_id"] == function, f"Checkpoint holds out another function: {path}")
        require(saved["dimension"] == dimension, f"Checkpoint dimension mismatch: {path}")
        require(tuple(saved["surrogate_names"]) == PORTFOLIO, f"Checkpoint portfolio mismatch: {path}")
        require(saved["common_evolution_control"] == CONTROL, f"Checkpoint control mismatch: {path}")
        config = PFNDecisionConfig(**{**saved["pfn_config"], "device": "cpu", "checkpoint_path": str(path)})
        models[metric] = PFNDecisionModel(config=config)  # also checks target and metric
    features = {str(replace(m.config, checkpoint_path=None, ranking_metric="kendall")) for m in models.values()}
    require(len(features) == 1, f"Checkpoints of f{function} use different input features")
    return models


def predict_run(rows: list[dict], models: dict) -> dict[str, np.ndarray]:
    """Raw outputs (states x surrogates) per metric, through the training featurizer and collation."""
    import torch

    from pfn_cmaes.training.decision_model_trainer import (
        DecisionTrainingConfig,
        _record_to_training_sample,
        collate_variable_set_batch,
    )

    config = DecisionTrainingConfig(prediction_target="ranking")
    featurizer = next(iter(models.values())).featurizer
    outputs = {metric: [] for metric in models}
    for start in range(0, len(rows), BATCH_SIZE):
        batch = [
            _record_to_training_sample(r, surrogate_names=PORTFOLIO, featurizer=featurizer, training_config=config)
            for r in rows[start : start + BATCH_SIZE]
        ]
        context_x, context_y, context_mask, candidate_x, candidate_mask, action_ids, _ = collate_variable_set_batch(
            batch
        )
        with torch.no_grad():
            for metric, model in models.items():
                inputs = dict(
                    context_x=context_x,
                    context_y=context_y,
                    candidate_x=candidate_x,
                    action_ids=action_ids,
                    context_mask=context_mask,
                    candidate_mask=candidate_mask,
                )
                logits = model.backbone(**{name: value.to(model.device) for name, value in inputs.items()}).cpu()
                outputs[metric].append(logits.numpy().reshape(len(batch), len(PORTFOLIO)))
    result = {metric: np.concatenate(parts).astype(np.float64) for metric, parts in outputs.items()}
    require(all(np.isfinite(v).all() for v in result.values()), "PFN returned non-finite outputs")
    return result


def predict_eligible(run_id: str, rows: list[dict], models: dict, warmup: int) -> dict[str, np.ndarray]:
    """Outputs after the warm-up. Recent-loss inputs differ by metric and need the run's whole history."""
    from pfn_cmaes.decision.recent_accuracy import RecentLosses

    if not next(iter(models.values())).config.recent_losses:
        return predict_run(rows[warmup:], models)
    outputs = {}
    for metric, model in models.items():
        recent = RecentLosses(run_id, PORTFOLIO, metric)
        for row in rows:
            row["metadata"]["recent_losses"] = recent.features()
            recent.update(row)
        outputs.update(predict_run(rows[warmup:], {metric: model}))
    return outputs


def evaluate_function(job: tuple) -> list[dict]:
    """True losses and PFN outputs for every eligible state, one entry per run."""
    import torch

    function, paths, models_root, dimension, warmup = job
    torch.set_num_threads(1)
    # Attention produces denormals that slow CPU inference about 5x; outputs are unchanged.
    torch.set_flush_denormal(True)
    models = load_models(models_root, function, dimension)
    runs = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        for generation, row in enumerate(rows):
            require(row["generation_index"] == generation, f"Missing generation in {path}")
            require(row["function_id"] == function, f"Function mismatch in {path}")
        everything, rows = rows, rows[warmup:]
        entry = {"function": function, "instance": int(RUN_PATTERN.fullmatch(path.parent.name)[2]), "states": len(rows)}
        if rows:
            entry["logits"] = predict_eligible(path.parent.name, everything, models, warmup)
            entry["losses"] = {
                metric: np.asarray(
                    [
                        [ranking_distance(r["true_ranks"], r["surrogate_ranks"][name], metric) for name in PORTFOLIO]
                        for r in rows
                    ]
                )
                for metric in RANKING_METRICS
            }
        runs.append(entry)
    return runs


def center(values: np.ndarray) -> np.ndarray:
    return values - values.mean(axis=-1, keepdims=True)


def score_function(runs: list[dict], metric: str, constant: np.ndarray, sbs: int) -> dict:
    """Equal-run means of the state-level measures for one held-out function."""
    per_run = []
    for run in runs:
        losses, logits = run["losses"][metric], run["logits"][metric]
        predicted = 1.0 / (1.0 + np.exp(-logits))
        choice = np.argmin(logits, axis=1)  # as deployed: raw outputs, exact ties in portfolio order
        oracle = losses.min(axis=1)
        best = np.isclose(losses, oracle[:, None], rtol=0, atol=1e-12)
        per_run.append(
            {
                "mean_loss": losses.mean(axis=0),
                "oracle_loss": oracle.mean(),
                "pfn_loss": losses[np.arange(len(losses)), choice].mean(),
                "mse": np.mean((predicted - losses) ** 2),
                "constant_mse": np.mean((constant - losses) ** 2),
                "centered_mse": np.mean((center(predicted) - center(losses)) ** 2),
                "constant_centered_mse": np.mean((center(constant) - center(losses)) ** 2),
                "pfn_share": np.bincount(choice, minlength=len(PORTFOLIO)) / len(choice),
                "oracle_share": (best / best.sum(axis=1, keepdims=True)).mean(axis=0),
                "departs_from_sbs": np.mean(choice != sbs),
                "tied_prediction": np.mean((logits == logits.min(axis=1, keepdims=True)).sum(axis=1) > 1),
            }
        )
    return {key: np.mean([r[key] for r in per_run], axis=0) for key in per_run[0]}


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values, kind="stable")
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def compare(pfn: np.ndarray, other: np.ndarray, draws: np.ndarray) -> dict:
    """Function-paired difference; negative means PFN is better."""
    from scipy.stats import wilcoxon

    difference = pfn - other
    # Equal choices still differ by summation rounding, which must not count as wins.
    difference[np.abs(difference) < 1e-12] = 0.0
    low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
    return {
        "mean_difference": float(difference.mean()),
        "ci95": [float(low), float(high)],
        "functions_better": int((difference < 0).sum()),
        "functions_worse": int((difference > 0).sum()),
        "wilcoxon_p": float(wilcoxon(difference).pvalue) if np.any(difference) else 1.0,
    }


def read_greedy(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {(r["function_id"], r["metric"]): r for r in report["per_function"]}


def summarize(runs: list[dict], *, greedy: dict | None = None, bootstrap: int = 10000, seed: int = 42) -> dict:
    empty = sum(run["states"] == 0 for run in runs)
    by_function: dict[int, list[dict]] = {}
    for run in runs:
        if run["states"]:
            by_function.setdefault(run["function"], []).append(run)
    functions = sorted(by_function)
    require(len(functions) >= 2, "Need at least two functions for held-out comparison")
    draws = np.random.default_rng(seed).integers(len(functions), size=(bootstrap, len(functions)))

    summary, per_function, comparisons = {}, [], []
    for metric in RANKING_METRICS:
        means = {f: np.mean([r["losses"][metric].mean(axis=0) for r in by_function[f]], axis=0) for f in functions}
        rows = []
        for function in functions:
            training = [f for f in functions if f != function]
            constant = np.mean([means[f] for f in training], axis=0)
            sbs = int(np.argmin(constant))
            row = score_function(by_function[function], metric, constant, sbs)
            row.update(function_id=function, metric=metric, sbs=PORTFOLIO[sbs], sbs_loss=row["mean_loss"][sbs])
            if greedy is not None:
                reference = greedy[(function, metric)]
                # Equal means prove that both reports cover the same states.
                require(
                    np.allclose(reference["mean_loss"], row["mean_loss"], rtol=0, atol=1e-9)
                    and abs(reference["oracle_loss"] - row["oracle_loss"]) < 1e-9
                    and reference["sbs"] == row["sbs"],
                    f"GREEDY report covers different states: f{function} {metric}",
                )
                row["greedy_loss"] = reference["greedy"][str(reference["chosen_k"])]["loss"]
            rows.append(row)

        column = {k: np.asarray([r[k] for r in rows]) for k in rows[0] if k not in ("function_id", "metric", "sbs")}
        gap = column["sbs_loss"] - column["oracle_loss"]
        require(gap.mean() > 0, f"No SBS-VBS gap for {metric}")
        gain = column["sbs_loss"] - column["pfn_loss"]
        # A resample whose functions all have a zero gap has no defined ratio.
        drawn_gap = gap[draws].mean(axis=1)
        ratios = gain[draws].mean(axis=1)[drawn_gap > 0] / drawn_gap[drawn_gap > 0]
        left_out = [np.delete(gain, i).sum() / np.delete(gap, i).sum() for i in range(len(rows)) if gap.sum() > gap[i]]
        result = {
            name: float(column[name].mean())
            for name in ("oracle_loss", "sbs_loss", "pfn_loss", "departs_from_sbs", "tied_prediction")
        }
        result.update(
            pfn_regret=float((column["pfn_loss"] - column["oracle_loss"]).mean()),
            gap_closed=float(gain.mean() / gap.mean()),
            gap_closed_ci95=np.percentile(ratios, [2.5, 97.5]).tolist(),
            gap_closed_leave_one_out_range=[float(min(left_out)), float(max(left_out))],
            pfn_share=dict(zip(PORTFOLIO, column["pfn_share"].mean(axis=0).tolist(), strict=True)),
            oracle_share=dict(zip(PORTFOLIO, column["oracle_share"].mean(axis=0).tolist(), strict=True)),
        )
        for prefix in ("", "centered_"):
            error = float(column[f"{prefix}mse"].mean())
            baseline = float(column[f"constant_{prefix}mse"].mean())
            result[f"{prefix}prediction"] = {
                "mse": error,
                "constant_mse": baseline,
                "skill": 1 - error / baseline,
                "functions_better_than_constant": int((column[f"{prefix}mse"] < column[f"constant_{prefix}mse"]).sum()),
            }
        result["vs_sbs"] = compare(column["pfn_loss"], column["sbs_loss"], draws)
        comparisons.append(result["vs_sbs"])
        if greedy is not None:
            result["greedy_loss"] = float(column["greedy_loss"].mean())
            result["greedy_gap_closed"] = float((column["sbs_loss"] - column["greedy_loss"]).mean() / gap.mean())
            result["vs_greedy"] = compare(column["pfn_loss"], column["greedy_loss"], draws)
            comparisons.append(result["vs_greedy"])
        summary[metric] = result
        for row in rows:
            per_function.append({k: np.asarray(v).tolist() for k, v in row.items()})
    for comparison, adjusted in zip(comparisons, holm([c["wilcoxon_p"] for c in comparisons]), strict=True):
        comparison["holm_p"] = adjusted
    return {
        "scope": "Offline held-out prediction and selection on corpus states; not an online result",
        "functions": functions,
        "runs": len(runs) - empty,
        "runs_without_eligible_states": empty,
        "states": sum(run["states"] for run in runs),
        "protocol": {
            "aggregation": "state mean within run, equal runs within function, equal functions",
            "bootstrap": {"unit": "function", "samples": bootstrap, "seed": seed},
            "p_values": f"two-sided Wilcoxon over functions, Holm over {len(comparisons)} comparisons",
        },
        "summary": summary,
        "per_function": per_function,
    }


def collect(corpus: Path, models_root: Path, *, dimension: int = 5, min_true_evals: int = 100, workers: int = 1):
    require(min_true_evals % POPULATION == 0 and min_true_evals > 0, "min_true_evals must be a positive multiple of 10")
    paths: dict[int, list[Path]] = {}
    for path in sorted(corpus.glob("f*_i*_d*_s*/dataset.jsonl")):
        match = RUN_PATTERN.fullmatch(path.parent.name)
        require(match is not None, f"Malformed run directory: {path.parent}")
        if int(match[3]) == dimension:
            paths.setdefault(int(match[1]), []).append(path)
    require(paths, "No runs; check corpus root and dimension")
    jobs = [(f, paths[f], models_root, dimension, min_true_evals // POPULATION) for f in sorted(paths)]
    # spawn: forking a process that has loaded torch can deadlock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return [run for runs in pool.map(evaluate_function, jobs) for run in runs]


def save_states(path: Path, runs: list[dict]) -> None:
    """Per-state losses and raw outputs, so later analyses need no second inference pass."""
    runs = [r for r in runs if r["states"]]
    arrays = {key: np.repeat([r[key] for r in runs], [r["states"] for r in runs]) for key in ("function", "instance")}
    for metric in RANKING_METRICS:
        arrays[f"loss_{metric}"] = np.concatenate([r["losses"][metric] for r in runs])
        arrays[f"logit_{metric}"] = np.concatenate([r["logits"][metric] for r in runs]).astype(np.float32)
    np.savez_compressed(path, surrogates=np.asarray(PORTFOLIO), **arrays)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True, help="Flat folder with the held-out checkpoints")
    parser.add_argument("--greedy", type=Path, help="GREEDY report on the same states")
    parser.add_argument("--output-dir", type=Path, required=True, help="Receives pfn_offline.json and states.npz")
    parser.add_argument("--min-true-evals", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    report_path = args.output_dir / "pfn_offline.json"
    if report_path.exists():
        parser.error("Choose a new --output-dir; existing results are preserved")
    greedy = read_greedy(args.greedy) if args.greedy else None
    runs = collect(args.corpus_root, args.models_root, min_true_evals=args.min_true_evals, workers=args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_states(args.output_dir / "states.npz", runs)  # first: inference is the expensive part
    report = summarize(runs, greedy=greedy)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for metric, r in report["summary"].items():
        print(
            f"{metric}: oracle {r['oracle_loss']:.4f}, SBS {r['sbs_loss']:.4f}, PFN {r['pfn_loss']:.4f}, "
            f"gap closed {r['gap_closed']:.3f} {np.round(r['gap_closed_ci95'], 3).tolist()}, "
            f"GREEDY {r.get('greedy_gap_closed', float('nan')):.3f}, "
            f"centered skill {r['centered_prediction']['skill']:.3f}, departs from SBS {r['departs_from_sbs']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
