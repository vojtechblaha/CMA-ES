#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cocopp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coco_eval_table import DEFAULT_TARGETS  # noqa: E402

GROUPS = {
    "f6-f9": range(6, 10),
    "f10-f14": range(10, 15),
}
BUDGETS = (50, 100, 200, 500, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PFN with fixed LQ quadratic on conditioning-related BBOB groups."
    )
    parser.add_argument("--pfn-exdata", type=Path, default=Path("eval_results/exdata"))
    parser.add_argument("--pfn-experiment", default="full_run_phase3")
    parser.add_argument(
        "--lq-exdata",
        type=Path,
        default=Path("results/fixed/fixed_lq_quadratic_top30/exdata"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval_results/paper_summary/pfn_vs_lq_quadratic_groups.csv"),
    )
    return parser.parse_args()


def function_root(args: argparse.Namespace, method: str, function_id: int) -> Path:
    if method == "PFN":
        return args.pfn_exdata / f"{args.pfn_experiment}_bbob_dim5_f{function_id}"
    return args.lq_exdata / f"fixed_lq_quadratic_top30_bbob_dim5_f{function_id}"


def load_evaluations_by_instance(
    args: argparse.Namespace,
    method: str,
    function_id: int,
) -> dict[int, np.ndarray]:
    datasets = [
        dataset
        for dataset in cocopp.load(str(function_root(args, method, function_id)))
        if dataset.funcId == function_id and dataset.dim == 5
    ]
    if len(datasets) != 1:
        raise ValueError(f"Expected one COCO dataset for {method} f{function_id}, got {len(datasets)}")

    dataset = datasets[0]
    evaluations = np.asarray(dataset.detEvals(DEFAULT_TARGETS), dtype=float)
    if evaluations.ndim == 1:
        evaluations = evaluations.reshape(len(DEFAULT_TARGETS), -1)
    ids = [int(value) for value in dataset.instancenumbers]
    if evaluations.shape[1] != len(ids):
        raise ValueError(
            f"Instance/run mismatch for {method} f{function_id}: {len(ids)} ids versus {evaluations.shape[1]} runs"
        )
    return {instance_id: evaluations[:, index] for index, instance_id in enumerate(ids)}


def aggregate(
    args: argparse.Namespace,
    functions: range,
    instances: set[int] | None,
) -> list[dict[str, object]]:
    scores: dict[str, dict[int, list[float]]] = {
        method: {budget: [] for budget in BUDGETS} for method in ("PFN", "LQ quadratic top-30")
    }
    paired_differences: dict[int, list[float]] = {budget: [] for budget in BUDGETS}
    method_instances: dict[str, set[int] | None] = {method: None for method in scores}

    for function_id in functions:
        by_method = {method: load_evaluations_by_instance(args, method, function_id) for method in scores}
        current = set.intersection(*(set(runs) for runs in by_method.values()))
        if instances is not None:
            current &= instances

        for method, runs in by_method.items():
            selected = set(runs) if instances is None else current
            method_instances[method] = (
                selected if method_instances[method] is None else method_instances[method] & selected
            )
            for instance_id in sorted(selected):
                for budget in BUDGETS:
                    evaluations = runs[instance_id]
                    scores[method][budget].append(
                        float(np.count_nonzero(np.isfinite(evaluations) & (evaluations <= budget)))
                        / len(DEFAULT_TARGETS)
                    )

        if instances is not None:
            for instance_id in sorted(current):
                for budget in BUDGETS:
                    ratios = []
                    for method in ("PFN", "LQ quadratic top-30"):
                        evaluations = by_method[method][instance_id]
                        ratios.append(
                            float(np.count_nonzero(np.isfinite(evaluations) & (evaluations <= budget)))
                            / len(DEFAULT_TARGETS)
                        )
                    paired_differences[budget].append(ratios[0] - ratios[1])

    assert all(value is not None for value in method_instances.values())
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(0)
    for budget in BUDGETS:
        pfn = float(np.mean(scores["PFN"][budget]))
        lq = float(np.mean(scores["LQ quadratic top-30"][budget]))
        differences = np.asarray(paired_differences[budget], dtype=float)
        if len(differences):
            bootstrap_means = np.mean(
                rng.choice(differences, size=(10_000, len(differences)), replace=True),
                axis=1,
            )
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
        else:
            ci_low = ci_high = float("nan")
        rows.append(
            {
                "budget": budget,
                "pfn": pfn,
                "lq_quadratic_top30": lq,
                "pfn_minus_lq": pfn - lq,
                "pfn_instance_ids": ",".join(str(value) for value in sorted(method_instances["PFN"] or set())),
                "lq_instance_ids": ",".join(
                    str(value) for value in sorted(method_instances["LQ quadratic top-30"] or set())
                ),
                "paired_units": len(differences),
                "paired_bootstrap_ci_low": ci_low,
                "paired_bootstrap_ci_high": ci_high,
                "pfn_wins": int(np.count_nonzero(differences > 0)),
                "ties": int(np.count_nonzero(differences == 0)),
                "lq_wins": int(np.count_nonzero(differences < 0)),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    output: list[dict[str, object]] = []

    for group, functions in GROUPS.items():
        pfn_ids = set(load_evaluations_by_instance(args, "PFN", functions.start))
        lq_ids = set(load_evaluations_by_instance(args, "LQ quadratic top-30", functions.start))
        common_ids = pfn_ids & lq_ids

        for comparison, selected in (
            ("all_available", None),
            ("matched_common_instances", common_ids),
        ):
            for row in aggregate(args, functions, selected):
                output.append({"group": group, "comparison": comparison, **row})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
