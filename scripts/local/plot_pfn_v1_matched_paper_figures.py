#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = [50, 100, 200, 500, 1000]
BUDGET_COLUMNS = [f"evals_{budget}" for budget in BUDGETS]
GROUPS = [
    ("low_moderate_conditioning", r"(a) Low/moderate conditioning ($f_6$--$f_9$)"),
    ("high_conditioning_unimodal", r"(b) High conditioning, unimodal ($f_{10}$--$f_{14}$)"),
]
FIXED_SURROGATES = {
    "gp_matern_dts",
    "gp_matern_unc",
    "lq_linear_top50",
    "lq_quadratic_top30",
    "rf_lifelength",
    "svm_rank_top50",
}
ACTION_ORDER = [
    "lq_linear_top50",
    "lq_quadratic_top30",
    "gp_matern_dts",
    "gp_matern_unc",
    "rf_lifelength",
    "svm_rank_top50",
    "real_only",
]
ACTION_LABELS = [
    "LQ linear",
    "LQ quadratic",
    "GP Matern\nDTS",
    "GP Matern\nUNC",
    "RF",
    "SVM",
    "Real only",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create matched-instance PFN v1 paper figures.")
    parser.add_argument(
        "--groups-csv",
        type=Path,
        default=Path("eval_results/fixed_vs_pfn_v1_matched/group_target_ratios.csv"),
    )
    parser.add_argument(
        "--online-csv",
        type=Path,
        default=Path("eval_results/analysis/surrogate_usage_v1_matched/overall.csv"),
    )
    parser.add_argument(
        "--offline-csv",
        type=Path,
        default=Path("eval_results/paper_summary/oracle_pfn_distribution.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval_results/paper_summary/figures_v1_matched"),
    )
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.color": "#d9d9d9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf")
    fig.savefig(output_dir / f"{stem}.png", dpi=400)
    plt.close(fig)


def plot_group_performance(groups_csv: Path, output_dir: Path) -> None:
    data = pd.read_csv(groups_csv)
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.15), sharex=True)

    colors = {
        "pfn": "#D55E00",
        "lq": "#7B3294",
        "strong": "#0072B2",
        "weak": "#5C5C5C",
        "band": "#9ECAE1",
    }

    for ax, (group_key, title) in zip(axes, GROUPS, strict=True):
        group = data[data["group"] == group_key].set_index("method")
        fixed = group.loc[sorted(FIXED_SURROGATES), BUDGET_COLUMNS].astype(float)
        pfn = group.loc["PFN", BUDGET_COLUMNS].astype(float).to_numpy()
        lq = group.loc["lq_quadratic_top30", BUDGET_COLUMNS].astype(float).to_numpy()
        strongest = fixed.max(axis=0).to_numpy()
        weakest = fixed.min(axis=0).to_numpy()

        x = np.arange(len(BUDGETS))
        ax.fill_between(x, weakest, strongest, color=colors["band"], alpha=0.28, zorder=1)
        ax.plot(
            x,
            strongest,
            color=colors["strong"],
            linestyle="--",
            marker="s",
            markersize=4.5,
            linewidth=1.5,
            label="Strongest fixed surrogate",
            zorder=3,
        )
        ax.plot(
            x,
            weakest,
            color=colors["weak"],
            linestyle=":",
            marker="v",
            markersize=4.5,
            linewidth=1.3,
            label="Weakest fixed surrogate",
            zorder=3,
        )
        ax.plot(
            x,
            lq,
            color=colors["lq"],
            linestyle="-.",
            marker="D",
            markersize=4.0,
            linewidth=1.35,
            label="LQ quadratic top-30",
            zorder=4,
        )
        ax.plot(
            x,
            pfn,
            color=colors["pfn"],
            marker="o",
            markersize=4.7,
            linewidth=1.8,
            label="PFN selector",
            zorder=5,
        )

        ax.set_title(title, pad=8)
        ax.set_xticks(x, [str(budget) for budget in BUDGETS])
        ax.set_xlabel("True-evaluation budget")
        ax.grid(axis="y")
        ax.set_ylim(bottom=0)

        if group_key == "high_conditioning_unimodal":
            budget_index = BUDGETS.index(200)
            delta = pfn[budget_index] - lq[budget_index]
            midpoint = (pfn[budget_index] + lq[budget_index]) / 2
            ax.annotate(
                rf"PFN$-$LQ = {delta:+.4f}" + "\n" + r"95% CI [0.0024, 0.0204]",
                xy=(budget_index, midpoint),
                xytext=(0.18, 0.285),
                arrowprops={"arrowstyle": "-", "color": colors["pfn"], "lw": 0.8},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
                color=colors["pfn"],
                fontsize=7.5,
                ha="left",
                va="center",
            )

    axes[0].set_ylabel("Target-hit ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [3, 2, 0, 1]
    fig.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=1.2,
        handlelength=2.2,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.17, top=0.79, wspace=0.24)
    save_figure(fig, output_dir, "figure2_conditioning_groups_matched")


def plot_selector_distribution(online_csv: Path, offline_csv: Path, output_dir: Path) -> None:
    online = pd.read_csv(online_csv).set_index("surrogate")
    offline = pd.read_csv(offline_csv).set_index("surrogate")
    online_values = np.array([online.loc[action, "pct"] for action in ACTION_ORDER], dtype=float)
    prediction_values = np.array([offline.loc[action, "pfn_pct"] for action in ACTION_ORDER], dtype=float)
    oracle_values = np.array([offline.loc[action, "oracle_pct"] for action in ACTION_ORDER], dtype=float)

    fig, ax = plt.subplots(figsize=(7.05, 3.05))
    x = np.arange(len(ACTION_ORDER))
    width = 0.24
    series = [
        (online_values, -width, "#0072B2", "Online PFN choices (matched)"),
        (prediction_values, 0.0, "#E69F00", "PFN predictions on held-out states"),
        (oracle_values, width, "#009E73", "Oracle top-1 on held-out states"),
    ]

    for values, offset, color, label in series:
        bars = ax.bar(x + offset, values, width, color=color, label=label, edgecolor="white", linewidth=0.35)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=2, fontsize=6.7)

    ax.set_ylabel("Share (%)")
    ax.set_xticks(x, ACTION_LABELS)
    ax.set_ylim(0, 74)
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.82)
    save_figure(fig, output_dir, "figure3_selector_distribution_matched")


def main() -> int:
    args = parse_args()
    configure_style()
    plot_group_performance(args.groups_csv, args.output_dir)
    plot_selector_distribution(args.online_csv, args.offline_csv, args.output_dir)
    print(f"Wrote matched paper figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
