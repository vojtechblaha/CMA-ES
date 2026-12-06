#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BUDGETS = [50, 100, 200, 500, 1000]
COLUMNS = [f"evals_{budget}" for budget in BUDGETS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot matched PFN per-function gaps.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("eval_results/fixed_vs_pfn_v1_matched/per_function_target_ratios.csv"),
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
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def matrices(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pfn = data[data["method"] == "PFN"].set_index("function").sort_index()
    fixed = data[data["method_type"] == "fixed"]
    best_rows = []
    lq_rows = []
    for function_id in range(1, 25):
        pfn_values = pfn.loc[function_id, COLUMNS].astype(float).to_numpy()
        function_fixed = fixed[fixed["function"] == function_id]
        best_values = function_fixed[COLUMNS].astype(float).max(axis=0).to_numpy()
        lq_values = (
            function_fixed[function_fixed["method"] == "lq_quadratic_top30"].iloc[0][COLUMNS].astype(float).to_numpy()
        )
        best_rows.append(pfn_values - best_values)
        lq_rows.append(pfn_values - lq_values)
    return np.asarray(best_rows).T, np.asarray(lq_rows).T


def main() -> int:
    args = parse_args()
    configure_style()
    data = pd.read_csv(args.input)
    vs_best, vs_lq = matrices(data)
    max_abs = float(max(abs(vs_best).max(), abs(vs_lq).max()))
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    fig, axes = plt.subplots(2, 1, figsize=(7.05, 3.45), sharex=True)
    titles = [
        "(a) PFN minus strongest fixed policy",
        "(b) PFN minus LQ quadratic top-30",
    ]
    images = []
    for ax, values, title in zip(axes, [vs_best, vs_lq], titles, strict=True):
        image = ax.imshow(values, cmap="RdBu", norm=norm, aspect="auto", interpolation="nearest")
        images.append(image)
        ax.set_title(title, pad=5)
        ax.set_yticks(np.arange(len(BUDGETS)), [str(budget) for budget in BUDGETS])
        ax.set_ylabel("Budget")
        ax.set_xticks(np.arange(24), [rf"$f_{{{index}}}$" for index in range(1, 25)])
        ax.set_xticks(np.arange(-0.5, 24, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(BUDGETS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.4, alpha=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for boundary in [4.5, 8.5, 13.5, 18.5]:
            ax.axvline(boundary, color="black", linewidth=0.8)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if value > 1e-12:
                    ax.text(column, row, "+", ha="center", va="center", fontsize=7.2, color="black")

    axes[-1].set_xlabel("BBOB function")
    colorbar = fig.colorbar(images[0], ax=axes, orientation="horizontal", fraction=0.055, pad=0.17, aspect=45)
    colorbar.set_label("Target-hit ratio difference (blue: PFN better; red: PFN worse)")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.94, bottom=0.22, hspace=0.34)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "figure_per_function_budget_heatmap_matched"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=400)
    plt.close(fig)
    print(f"Wrote {stem}.pdf and {stem}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
