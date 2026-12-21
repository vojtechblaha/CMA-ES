"""GREEDY recent-accuracy baseline, offline on the ranking corpus (E01/E06 companion to E02).

At each eligible generation (at least 100 prior true evaluations, as in E01) GREEDY picks the
surrogate with the lowest mean ranking loss over the last k generations. Those losses use only
the points that deployment would truly evaluate: during the shared initialization all ten
candidates, afterwards the top half ranked by the surrogate GREEDY chose (EvaluateTopFraction
0.5). Every surrogate is scored on that same subset, which the corpus allows because it stores
all five surrogates' predictions and all true values. The corpus trajectory itself is pure
CMA-ES, so the states are E01's states, not GREEDY's own online trajectory.

Scored like E01: the chosen surrogate's full ten-candidate loss; state mean within run, equal
runs within function, equal functions. k is also chosen per held-out fold on the other 23
functions. Reports regret against the per-state oracle and SBS-VBS gap closed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.ranking import RANKING_METRICS, objective_ranks, ranking_distance  # noqa: E402
from scripts.local.e00_validation import PORTFOLIO, require  # noqa: E402

RUN_PATTERN = re.compile(r"f(\d+)_i(\d+)_d(\d+)_s(\d+)")
WINDOWS = (1, 3, 5, 10, 20, 50)
POPULATION, EVALUATED = 10, 5


def subset_losses(row: dict, points: np.ndarray, metric: str) -> np.ndarray:
    """Every surrogate's ranking loss on the truly evaluated points only."""
    truth = objective_ranks(np.asarray(row["true_y"], dtype=float)[points])
    return np.asarray(
        [
            ranking_distance(
                truth, objective_ranks(np.asarray(row["surrogate_predictions"][name], dtype=float)[points]), metric
            )
            for name in PORTFOLIO
        ]
    )


def greedy_run(rows: list[dict], metric: str, window: int, warmup_generations: int) -> list[tuple[float, float]]:
    """(chosen loss, oracle loss) per eligible generation for one run."""
    recent: deque[np.ndarray] = deque(maxlen=window)
    scored = []
    for generation, row in enumerate(rows):
        require(row["generation_index"] == generation, f"Missing generation in {row['run_id']}")
        full = np.asarray(
            [ranking_distance(row["true_ranks"], row["surrogate_ranks"][name], metric) for name in PORTFOLIO]
        )
        if generation < warmup_generations:
            evaluated = np.arange(POPULATION)
        else:
            require(recent, "GREEDY needs initialization data before its first decision")
            choice = int(np.argmin(np.mean(recent, axis=0)))  # exact ties: portfolio order
            scored.append((float(full[choice]), float(full.min())))
            prediction = np.asarray(row["surrogate_predictions"][PORTFOLIO[choice]], dtype=float)
            evaluated = np.argsort(prediction, kind="stable")[:EVALUATED]
        recent.append(subset_losses(row, evaluated, metric))
    return scored


def analyze_run(path: Path, warmup: int) -> dict | None:
    """Run means of the full losses and of GREEDY (chosen, oracle) per metric and window."""
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) <= warmup:
        return None
    result = {}
    for metric in RANKING_METRICS:
        full = np.asarray(
            [
                [ranking_distance(r["true_ranks"], r["surrogate_ranks"][name], metric) for name in PORTFOLIO]
                for r in rows[warmup:]
            ]
        )
        result[metric] = {"full": full.mean(axis=0)}
        for window in WINDOWS:
            result[metric][window] = np.asarray(greedy_run(rows, metric, window, warmup)).mean(axis=0)
    return result


def analyze(corpus: Path, *, dimension: int = 5, min_true_evals: int = 100, workers: int = 1) -> dict:
    require(min_true_evals % POPULATION == 0 and min_true_evals > 0, "min_true_evals must be a positive multiple of 10")
    warmup = min_true_evals // POPULATION
    jobs = []
    for path in sorted(corpus.glob("f*_i*_d*_s*/dataset.jsonl")):
        match = RUN_PATTERN.fullmatch(path.parent.name)
        require(match is not None, f"Malformed run directory: {path.parent}")
        function, _, run_dimension, _ = map(int, match.groups())
        if run_dimension == dimension:
            jobs.append((function, path))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(analyze_run, [p for _, p in jobs], [warmup] * len(jobs)))
    runs = defaultdict(list)  # (function, metric, k): run means of (chosen, oracle)
    sbs_inputs = defaultdict(list)  # (function, metric): run mean full losses, for the SBS
    count = 0
    for (function, _), result in zip(jobs, results, strict=True):
        if result is None:
            continue
        count += 1
        for metric, values in result.items():
            sbs_inputs[(function, metric)].append(values["full"])
            for window in WINDOWS:
                runs[(function, metric, window)].append(values[window])
    require(count, "No eligible runs; check corpus root and dimension")
    functions = sorted({key[0] for key in sbs_inputs})
    require(len(functions) >= 2, "Need at least two functions for held-out selection")

    per_function = {}
    for function in functions:
        for metric in RANKING_METRICS:
            mean_losses = np.mean(sbs_inputs[(function, metric)], axis=0)
            entry = {"mean_loss": mean_losses.tolist(), "greedy": {}}
            for window in WINDOWS:
                chosen, oracle = np.mean(runs[(function, metric, window)], axis=0)
                entry["greedy"][str(window)] = {"loss": float(chosen), "regret": float(chosen - oracle)}
            entry["oracle_loss"] = float(oracle)
            per_function[(function, metric)] = entry

    summary = {}
    for metric in RANKING_METRICS:
        rows = []
        for function in functions:
            training = [f for f in functions if f != function]
            sbs = int(np.argmin(np.mean([per_function[(f, metric)]["mean_loss"] for f in training], axis=0)))
            best_k = min(
                WINDOWS,
                key=lambda w: (np.mean([per_function[(f, metric)]["greedy"][str(w)]["loss"] for f in training]), w),
            )
            entry = per_function[(function, metric)]
            entry.update(sbs=PORTFOLIO[sbs], sbs_loss=entry["mean_loss"][sbs], chosen_k=best_k)
            rows.append(entry)
        oracle = float(np.mean([r["oracle_loss"] for r in rows]))
        sbs_loss = float(np.mean([r["sbs_loss"] for r in rows]))
        result = {"oracle_loss": oracle, "sbs_loss": sbs_loss, "sbs_vbs_gap": sbs_loss - oracle}
        variants = {f"k={w}": [r["greedy"][str(w)]["loss"] for r in rows] for w in WINDOWS}
        variants["k_chosen_per_fold"] = [r["greedy"][str(r["chosen_k"])]["loss"] for r in rows]
        for name, losses in variants.items():
            loss = float(np.mean(losses))
            result[name] = {
                "loss": loss,
                "regret": loss - oracle,
                "gap_closed": (sbs_loss - loss) / (sbs_loss - oracle) if sbs_loss > oracle else None,
                "functions_better_than_sbs": int(sum(x < r["sbs_loss"] for x, r in zip(losses, rows, strict=True))),
            }
        result["chosen_k_counts"] = {str(w): sum(r["chosen_k"] == w for r in rows) for w in WINDOWS}
        summary[metric] = result
    return {
        "scope": "Offline GREEDY on corpus states; deployment-consistent evaluated subset; not an online result",
        "runs": count,
        "functions": functions,
        "protocol": {
            "min_prior_true_evaluations": min_true_evals,
            "windows": WINDOWS,
            "evaluated_per_generation": EVALUATED,
            "aggregation": "state mean within run, equal runs within function, equal functions",
        },
        "summary": summary,
        "per_function": [{"function_id": f, "metric": m, **v} for (f, m), v in sorted(per_function.items())],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--min-true-evals", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new --output; existing results are preserved")
    report = analyze(args.corpus_root, min_true_evals=args.min_true_evals, workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for metric, result in report["summary"].items():
        chosen = result["k_chosen_per_fold"]
        print(
            f"{metric}: oracle {result['oracle_loss']:.4f}, SBS {result['sbs_loss']:.4f}, "
            f"GREEDY {chosen['loss']:.4f}, gap closed {chosen['gap_closed']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
