#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coco_eval_table import (  # noqa: E402
    DEFAULT_TARGETS,
    cocopp_hit_data,
    newest_local_function_dir,
    ratio_at_evals,
)

BUDGETS = [50, 100, 200, 500, 1000]
FUNCTION_GROUPS = {
    "all": range(1, 25),
    "f6_f9": range(6, 10),
    "f10_f14": range(10, 15),
}
POLICY_ORDER = [
    "lq_linear_top50",
    "lq_quadratic_top30",
    "gp_matern_dts",
    "gp_matern_unc",
    "rf_lifelength",
    "svm_rank_top50",
    "real_only",
]
T_CRITICAL_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PFN with matched uniform-random and round-robin dynamic selectors."
    )
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=Path("results/dynamic_baselines_v1_matched_i1_15"),
    )
    parser.add_argument(
        "--pfn-exdata",
        type=Path,
        default=Path("results/full_run_v1_matched_i1_15/exdata"),
    )
    parser.add_argument("--pfn-experiment", default="full_run_v1_matched_i1_15")
    parser.add_argument(
        "--lq-exdata",
        type=Path,
        default=Path("results/fixed/fixed_lq_quadratic_top30/exdata"),
    )
    parser.add_argument("--lq-experiment", default="fixed_lq_quadratic_top30")
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--expected-uniform-seeds", type=int, default=10)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval_results/dynamic_baselines_v1_matched"),
    )
    return parser.parse_args()


def load_experiment(
    exdata: Path,
    experiment: str,
    dimension: int,
) -> dict[int, dict[int, float]]:
    targets = np.sort(DEFAULT_TARGETS)[::-1]
    rows: dict[int, dict[int, float]] = {}

    for function_id in range(1, 25):
        function_dir = newest_local_function_dir(exdata, dimension, function_id, experiment)
        if function_dir is None:
            raise RuntimeError(f"Missing f{function_id} COCO directory for experiment {experiment!r} under {exdata}")
        hit_data = cocopp_hit_data(function_dir, dimension, function_id, targets)
        if hit_data is None:
            raise RuntimeError(f"Could not read COCO data from {function_dir}")
        if hit_data.n_runs != 15:
            raise RuntimeError(f"Expected 15 instances for {experiment} f{function_id}, found {hit_data.n_runs}.")
        rows[function_id] = ratio_at_evals(hit_data, BUDGETS)

    return rows


def aggregate_scope(
    per_function: dict[int, dict[int, float]],
    functions: range,
) -> dict[int, float]:
    function_ids = list(functions)
    return {
        budget: float(np.mean([per_function[function_id][budget] for function_id in function_ids]))
        for budget in BUDGETS
    }


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    if len(array) < 2:
        return mean, mean, mean
    degrees_freedom = len(array) - 1
    critical = T_CRITICAL_975.get(degrees_freedom, 1.96)
    half_width = critical * float(np.std(array, ddof=1)) / math.sqrt(len(array))
    return mean, max(0.0, mean - half_width), min(1.0, mean + half_width)


def uniform_seed_directories(root: Path) -> list[tuple[int, Path]]:
    directories: list[tuple[int, Path]] = []
    for path in (root / "uniform_random").glob("seed_*"):
        if not path.is_dir():
            continue
        try:
            seed = int(path.name.removeprefix("seed_"))
        except ValueError:
            continue
        directories.append((seed, path))
    return sorted(directories)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selection_counts(root: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in root.rglob("generation_logs.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                selected = record.get("surrogate_name")
                if selected is not None:
                    counts[str(selected)] += 1
    return counts


def write_selection_frequencies(
    out: Path,
    uniform_directories: list[tuple[int, Path]],
    round_robin_root: Path,
) -> None:
    rows: list[dict] = []
    sources = [("uniform_random", str(seed), path) for seed, path in uniform_directories]
    if round_robin_root.is_dir():
        sources.append(("round_robin", "deterministic", round_robin_root))

    for method, seed, root in sources:
        counts = selection_counts(root)
        total = sum(counts.values())
        for policy in POLICY_ORDER:
            count = counts[policy]
            rows.append(
                {
                    "method": method,
                    "selector_seed": seed,
                    "policy": policy,
                    "count": count,
                    "share": count / total if total else float("nan"),
                }
            )
    write_csv(out / "selection_frequencies.csv", rows)


def plot_overall(summary_rows: list[dict], out: Path) -> None:
    plt.switch_backend("Agg")
    by_method = {row["method"]: row for row in summary_rows if row["scope"] == "all"}
    styles = {
        "PFN": ("#D55E00", "o", "-"),
        "LQ quadratic top-30": ("#0072B2", "s", "--"),
        "Uniform random": ("#009E73", "^", "-"),
        "Round robin": ("#6B6B6B", "D", ":"),
    }

    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    for method, (color, marker, linestyle) in styles.items():
        row = by_method.get(method)
        if row is None:
            continue
        values = np.asarray([row[f"evals_{budget}"] for budget in BUDGETS], dtype=float)
        ax.plot(
            BUDGETS,
            values,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=2.0,
            markersize=6,
            label=method,
        )
        if method == "Uniform random":
            low = np.asarray([row[f"ci95_low_{budget}"] for budget in BUDGETS], dtype=float)
            high = np.asarray([row[f"ci95_high_{budget}"] for budget in BUDGETS], dtype=float)
            ax.fill_between(BUDGETS, low, high, color=color, alpha=0.16, linewidth=0)

    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, [str(budget) for budget in BUDGETS])
    ax.set_xlabel("True-evaluation budget")
    ax.set_ylabel("Target-hit ratio")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "dynamic_baselines_overall.pdf", bbox_inches="tight")
    fig.savefig(out / "dynamic_baselines_overall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(summary_rows: list[dict], uniform_seed_count: int, out: Path) -> None:
    overall = {row["method"]: row for row in summary_rows if row["scope"] == "all"}
    if uniform_seed_count:
        experiment_note = (
            f"Uniform-random results are means over {uniform_seed_count} independent selector seeds. "
            "The 95% t intervals quantify selector-seed variability; CMA-ES uses the matched optimizer seed 42."
        )
    else:
        experiment_note = "Uniform-random evaluation is pending; this report contains the deterministic baselines."
    lines = [
        "# Dynamic baseline comparison",
        "",
        experiment_note,
        "",
        "| Method | 50 | 100 | 200 | 500 | 1000 | Budget mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ["PFN", "LQ quadratic top-30", "Uniform random", "Round robin"]:
        row = overall.get(method)
        if row is None:
            continue
        values = []
        for budget in BUDGETS:
            if method == "Uniform random":
                values.append(
                    f"{row[f'evals_{budget}']:.4f} [{row[f'ci95_low_{budget}']:.4f}, {row[f'ci95_high_{budget}']:.4f}]"
                )
            else:
                values.append(f"{row[f'evals_{budget}']:.4f}")
        lines.append(
            f"| {method} | "
            + " | ".join(values)
            + (
                f" | {row['mean_budgets']:.4f} "
                f"[{row['ci95_low_mean_budgets']:.4f}, {row['ci95_high_mean_budgets']:.4f}] |"
                if method == "Uniform random"
                else f" | {row['mean_budgets']:.4f} |"
            )
        )

    if "PFN" in overall and "Uniform random" in overall:
        pfn = overall["PFN"]
        random = overall["Uniform random"]
        differences = [pfn[f"evals_{budget}"] - random[f"evals_{budget}"] for budget in BUDGETS]
        lines.extend(
            [
                "",
                "PFN minus the uniform-random mean at budgets 50, 100, 200, 500, and 1000:",
                "`" + ", ".join(f"{value:+.4f}" for value in differences) + "`.",
            ]
        )

    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    uniform_directories = uniform_seed_directories(args.baseline_root)
    if len(uniform_directories) != args.expected_uniform_seeds:
        raise RuntimeError(
            f"Expected {args.expected_uniform_seeds} uniform-random seeds under "
            f"{args.baseline_root / 'uniform_random'}, found {len(uniform_directories)}."
        )

    pfn = load_experiment(args.pfn_exdata, args.pfn_experiment, args.dimension)
    lq = load_experiment(args.lq_exdata, args.lq_experiment, args.dimension)
    round_robin_root = args.baseline_root / "round_robin"
    round_robin = load_experiment(round_robin_root / "exdata", "round_robin", args.dimension)

    uniform_by_seed: dict[int, dict[int, dict[int, float]]] = {}
    for seed, seed_root in uniform_directories:
        uniform_by_seed[seed] = load_experiment(
            seed_root / "exdata",
            f"uniform_random_s{seed}",
            args.dimension,
        )

    per_seed_rows: list[dict] = []
    summary_rows: list[dict] = []
    point_methods = {
        "PFN": pfn,
        "LQ quadratic top-30": lq,
        "Round robin": round_robin,
    }
    per_function_rows: list[dict] = []
    for method, per_function in point_methods.items():
        for function_id, values in per_function.items():
            row = {"method": method, "function": function_id}
            row.update({f"evals_{budget}": values[budget] for budget in BUDGETS})
            row["mean_budgets"] = float(np.mean(list(values.values())))
            per_function_rows.append(row)

    for scope, functions in FUNCTION_GROUPS.items():
        for method, per_function in point_methods.items():
            values = aggregate_scope(per_function, functions)
            row = {"scope": scope, "method": method, "n_selector_seeds": 1}
            for budget in BUDGETS:
                row[f"evals_{budget}"] = values[budget]
                row[f"ci95_low_{budget}"] = values[budget]
                row[f"ci95_high_{budget}"] = values[budget]
            row["mean_budgets"] = float(np.mean(list(values.values())))
            row["ci95_low_mean_budgets"] = row["mean_budgets"]
            row["ci95_high_mean_budgets"] = row["mean_budgets"]
            summary_rows.append(row)

        seed_scope_values: dict[int, dict[int, float]] = {}
        for seed, per_function in uniform_by_seed.items():
            values = aggregate_scope(per_function, functions)
            seed_scope_values[seed] = values
            seed_row = {"scope": scope, "method": "Uniform random", "selector_seed": seed}
            seed_row.update({f"evals_{budget}": values[budget] for budget in BUDGETS})
            seed_row["mean_budgets"] = float(np.mean(list(values.values())))
            per_seed_rows.append(seed_row)

        if seed_scope_values:
            random_row = {
                "scope": scope,
                "method": "Uniform random",
                "n_selector_seeds": len(seed_scope_values),
            }
            for budget in BUDGETS:
                mean, low, high = mean_ci95([values[budget] for values in seed_scope_values.values()])
                random_row[f"evals_{budget}"] = mean
                random_row[f"ci95_low_{budget}"] = low
                random_row[f"ci95_high_{budget}"] = high
            random_row["mean_budgets"] = float(np.mean([random_row[f"evals_{budget}"] for budget in BUDGETS]))
            mean, low, high = mean_ci95([row["mean_budgets"] for row in per_seed_rows if row["scope"] == scope])
            random_row["mean_budgets"] = mean
            random_row["ci95_low_mean_budgets"] = low
            random_row["ci95_high_mean_budgets"] = high
            summary_rows.append(random_row)

    write_csv(args.out / "summary_target_hit_ratios.csv", summary_rows)
    write_csv(args.out / "per_function_target_hit_ratios.csv", per_function_rows)
    write_csv(args.out / "uniform_random_by_seed.csv", per_seed_rows)

    round_robin_comparisons: list[dict] = []
    for scope in FUNCTION_GROUPS:
        pfn_row = next(row for row in summary_rows if row["scope"] == scope and row["method"] == "PFN")
        lq_row = next(row for row in summary_rows if row["scope"] == scope and row["method"] == "LQ quadratic top-30")
        round_robin_row = next(row for row in summary_rows if row["scope"] == scope and row["method"] == "Round robin")
        for metric in [f"evals_{budget}" for budget in BUDGETS] + ["mean_budgets"]:
            round_robin_comparisons.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "pfn": pfn_row[metric],
                    "round_robin": round_robin_row[metric],
                    "pfn_minus_round_robin": pfn_row[metric] - round_robin_row[metric],
                    "lq_quadratic_top30": lq_row[metric],
                    "lq_minus_round_robin": lq_row[metric] - round_robin_row[metric],
                }
            )
    write_csv(args.out / "pfn_lq_vs_round_robin.csv", round_robin_comparisons)

    if uniform_by_seed:
        comparisons: list[dict] = []
        for scope in FUNCTION_GROUPS:
            pfn_row = next(row for row in summary_rows if row["scope"] == scope and row["method"] == "PFN")
            random_row = next(
                row for row in summary_rows if row["scope"] == scope and row["method"] == "Uniform random"
            )
            for metric in [f"evals_{budget}" for budget in BUDGETS] + ["mean_budgets"]:
                ci_suffix = metric.removeprefix("evals_")
                comparisons.append(
                    {
                        "scope": scope,
                        "metric": metric,
                        "pfn": pfn_row[metric],
                        "uniform_random_mean": random_row[metric],
                        "pfn_minus_uniform_mean": pfn_row[metric] - random_row[metric],
                        "difference_ci95_low": pfn_row[metric] - random_row[f"ci95_high_{ci_suffix}"],
                        "difference_ci95_high": pfn_row[metric] - random_row[f"ci95_low_{ci_suffix}"],
                    }
                )
        write_csv(args.out / "pfn_minus_uniform_random.csv", comparisons)
    write_selection_frequencies(args.out, uniform_directories, round_robin_root)
    plot_overall(summary_rows, args.out)
    write_markdown_report(summary_rows, len(uniform_directories), args.out)

    print(f"Wrote dynamic-baseline analysis to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
