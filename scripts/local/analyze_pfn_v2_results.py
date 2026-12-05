#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

BUDGETS = [50, 100, 200, 500, 1000]
METRICS = [f"evals_{budget}" for budget in BUDGETS] + ["mean_budgets"]
SURROGATES = [
    "lq_linear_top50",
    "lq_quadratic_top30",
    "gp_matern_dts",
    "gp_matern_unc",
    "rf_lifelength",
    "svm_rank_top50",
    "real_only",
]
GROUPS = [
    ("separable_f1_f5", "Separable functions (f1-f5)", range(1, 6)),
    ("low_moderate_f6_f9", "Low/moderate conditioning (f6-f9)", range(6, 10)),
    ("high_conditioning_f10_f14", "High conditioning unimodal (f10-f14)", range(10, 15)),
    ("multimodal_structured_f15_f19", "Multimodal, adequate structure (f15-f19)", range(15, 20)),
    ("multimodal_weak_f20_f24", "Multimodal, weak structure (f20-f24)", range(20, 25)),
    ("ill_conditioned_f6_f14", "Combined conditioning groups (f6-f14)", range(6, 15)),
    ("all_f1_f24", "All functions (f1-f24)", range(1, 25)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create reproducible PFN-v2 result comparisons.")
    parser.add_argument("--v1", type=Path, default=Path("eval_results/fixed_vs_pfn/per_function_target_ratios.csv"))
    parser.add_argument("--v2", type=Path, default=Path("eval_results/fixed_vs_pfn_v2/per_function_target_ratios.csv"))
    parser.add_argument("--runs", type=Path, default=Path("results/full_run_v2_eval"))
    parser.add_argument("--out", type=Path, default=Path("eval_results/pfn_v2_analysis"))
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def load_methods(rows: list[dict[str, str]]) -> tuple[dict[int, dict], dict[str, dict[int, dict]]]:
    pfn: dict[int, dict] = {}
    fixed: dict[str, dict[int, dict]] = {}
    for row in rows:
        function_id = int(row["function"])
        parsed = {metric: float(row[metric]) for metric in METRICS}
        if row["method_type"] == "trained":
            pfn[function_id] = parsed
        else:
            fixed.setdefault(row["method"], {})[function_id] = parsed
    return pfn, fixed


def stage_for_budget(true_evals: int) -> str:
    previous = 0
    for budget in BUDGETS:
        if true_evals <= budget:
            return f"{previous + 1}-{budget}"
        previous = budget
    return ">1000"


def online_selection_rows(runs_root: Path) -> tuple[list[dict], dict]:
    counts: Counter[tuple[str, str]] = Counter()
    total_by_stage: Counter[str] = Counter()
    total: Counter[str] = Counter()
    files = sorted(runs_root.glob("f*_i*_d5_s42/generation_logs.jsonl"))
    decisions = 0
    for path in files:
        cumulative_true = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                cumulative_true += int(record.get("num_true_evals", 0))
                surrogate = record.get("surrogate_name", "unknown")
                stage = stage_for_budget(cumulative_true)
                counts[(stage, surrogate)] += 1
                total_by_stage[stage] += 1
                total[surrogate] += 1
                decisions += 1

    stage_order = ["1-50", "51-100", "101-200", "201-500", "501-1000", ">1000"]
    rows = []
    for stage in stage_order + ["all"]:
        denominator = decisions if stage == "all" else total_by_stage[stage]
        if denominator == 0:
            continue
        for surrogate in SURROGATES:
            count = total[surrogate] if stage == "all" else counts[(stage, surrogate)]
            rows.append(
                {
                    "budget_stage": stage,
                    "surrogate": surrogate,
                    "decisions": count,
                    "stage_decisions": denominator,
                    "share": count / denominator,
                }
            )
    return rows, {"run_files": len(files), "online_decisions": decisions}


def main() -> None:
    args = parse_args()
    v1_pfn, _ = load_methods(read_rows(args.v1))
    v2_pfn, fixed = load_methods(read_rows(args.v2))
    methods = sorted(fixed)

    per_function = []
    for function_id in range(1, 25):
        for metric in METRICS:
            best_method = max(methods, key=lambda method: fixed[method][function_id][metric])
            best_fixed = fixed[best_method][function_id][metric]
            v1 = v1_pfn[function_id][metric]
            v2 = v2_pfn[function_id][metric]
            per_function.append(
                {
                    "function": function_id,
                    "metric": metric,
                    "pfn_v1": v1,
                    "pfn_v2": v2,
                    "v2_minus_v1": v2 - v1,
                    "best_fixed_method": best_method,
                    "best_fixed": best_fixed,
                    "v1_minus_best_fixed": v1 - best_fixed,
                    "v2_minus_best_fixed": v2 - best_fixed,
                    "v2_beats_v1": v2 > v1,
                    "v2_beats_best_fixed": v2 > best_fixed,
                }
            )

    budget_summary = []
    for metric in METRICS:
        v1 = mean(v1_pfn[f][metric] for f in range(1, 25))
        v2 = mean(v2_pfn[f][metric] for f in range(1, 25))
        fixed_means = {method: mean(fixed[method][f][metric] for f in range(1, 25)) for method in methods}
        best_global_method = max(fixed_means, key=fixed_means.get)
        best_global = fixed_means[best_global_method]
        fixed_oracle = mean(max(fixed[method][f][metric] for method in methods) for f in range(1, 25))
        selected = [row for row in per_function if row["metric"] == metric]
        budget_summary.append(
            {
                "metric": metric,
                "pfn_v1": v1,
                "pfn_v2": v2,
                "v2_minus_v1": v2 - v1,
                "best_global_fixed_method": best_global_method,
                "best_global_fixed": best_global,
                "v2_minus_best_global_fixed": v2 - best_global,
                "per_function_fixed_oracle": fixed_oracle,
                "v2_minus_fixed_oracle": v2 - fixed_oracle,
                "functions_v2_beats_v1": sum(row["v2_beats_v1"] for row in selected),
                "functions_v2_beats_best_fixed": sum(row["v2_beats_best_fixed"] for row in selected),
            }
        )

    group_rows = []
    for group_key, group_label, function_range in GROUPS:
        functions = list(function_range)
        for metric in METRICS:
            v1 = mean(v1_pfn[f][metric] for f in functions)
            v2 = mean(v2_pfn[f][metric] for f in functions)
            fixed_means = {method: mean(fixed[method][f][metric] for f in functions) for method in methods}
            best_group_method = max(fixed_means, key=fixed_means.get)
            best_group = fixed_means[best_group_method]
            fixed_oracle = mean(max(fixed[method][f][metric] for method in methods) for f in functions)
            group_rows.append(
                {
                    "group": group_key,
                    "group_label": group_label,
                    "metric": metric,
                    "pfn_v1": v1,
                    "pfn_v2": v2,
                    "v2_minus_v1": v2 - v1,
                    "best_group_fixed_method": best_group_method,
                    "best_group_fixed": best_group,
                    "v2_minus_best_group_fixed": v2 - best_group,
                    "per_function_fixed_oracle": fixed_oracle,
                    "v2_minus_fixed_oracle": v2 - fixed_oracle,
                }
            )

    win_rows = []
    for metric in METRICS:
        win_rows.append(
            {
                "metric": metric,
                "v2_beats_v1_functions": " ".join(
                    f"f{row['function']}" for row in per_function if row["metric"] == metric and row["v2_beats_v1"]
                ),
                "v2_beats_best_fixed_functions": " ".join(
                    f"f{row['function']}"
                    for row in per_function
                    if row["metric"] == metric and row["v2_beats_best_fixed"]
                ),
            }
        )

    online_rows, run_metadata = online_selection_rows(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "budget_summary.csv", budget_summary)
    write_rows(args.out / "per_function_comparison.csv", per_function)
    write_rows(args.out / "group_comparison.csv", group_rows)
    write_rows(args.out / "function_wins.csv", win_rows)
    write_rows(args.out / "online_selection_distribution.csv", online_rows)
    with (args.out / "analysis_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                **run_metadata,
                "functions": len(v2_pfn),
                "fixed_methods": methods,
                "budgets_are_raw_true_evaluations": BUDGETS,
                "target_count": 51,
                "instances_per_function": 15,
            },
            handle,
            indent=2,
        )
    print(f"Wrote PFN-v2 analysis to {args.out}")


if __name__ == "__main__":
    main()
