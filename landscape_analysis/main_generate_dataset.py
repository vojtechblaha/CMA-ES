#!/usr/bin/env python3
"""Unified dataset-generation entry point.

Examples
--------
python main_generate_dataset.py --dataset coco-noiseless --dimension 10
python main_generate_dataset.py --dataset coco-noisy --dimension 10
python main_generate_dataset.py --dataset synthetic --dimension 10 --n-functions 200
"""
from __future__ import annotations

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

import argparse
from pathlib import Path

from landscape_embeddings.cma_collect import COCO_DATASETS, COCO_INSTANCES, CollectConfig, collect_dimension
from landscape_embeddings.data.dataset import resolve_dataset_dir
from landscape_embeddings.data.targets import DATASET_KEYS
from landscape_embeddings.synthetic import SyntheticCollectConfig, SyntheticGeneratorConfig, collect_synthetic_dimension


def _pair(text: str, cast=float):
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected MIN,MAX")
    try:
        return cast(parts[0]), cast(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate one of the benchmark datasets used by the landscape-embedding study.")
    p.add_argument("--dataset", choices=DATASET_KEYS, required=True)
    p.add_argument("--dimension", type=int, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--budget-per-dim", type=int, default=1000)
    p.add_argument("--sigma0", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--functions", default=None,
        help="COCO only: comma-separated function IDs to (re)generate, e.g. 5 or 5,7,12. Default: all functions.",
    )
    p.add_argument(
        "--future-target-max-prefix-per-dim", type=int, default=50,
        help=(
            "COCO: guarantee enough retained evaluations for future-improvement targets "
            "when probing up to this points-per-dim prefix (default 50)."
        ),
    )
    p.add_argument(
        "--allow-noisifier-fallback", action="store_true",
        help="For coco-noisy: fall back to cocoex.noiser.Noisifier on f1-f24 if legacy bbob-noisy is unavailable.",
    )

    # Synthetic-only options; harmlessly ignored for COCO.
    p.add_argument("--n-functions", type=int, default=200)
    p.add_argument("--instances", type=int, default=15, help="Synthetic instances. COCO is fixed to instances 1-15.")
    p.add_argument("--conditioning-range", type=lambda x: _pair(x, float), default=(0.0, 6.0), metavar="LOG10_MIN,LOG10_MAX")
    p.add_argument("--separable-probability", type=float, default=0.35)
    p.add_argument("--interaction-range", type=lambda x: _pair(x, float), default=(0.15, 1.0), metavar="MIN,MAX")
    p.add_argument("--no-multimodality-probability", type=float, default=0.35)
    p.add_argument("--multimodality-range", type=lambda x: _pair(x, float), default=(0.10, 1.0), metavar="MIN,MAX")
    p.add_argument("--frequency-range", type=lambda x: _pair(x, int), default=(1, 6), metavar="MIN,MAX")
    p.add_argument("--no-ruggedness-probability", type=float, default=0.25)
    p.add_argument("--ruggedness-range", type=lambda x: _pair(x, float), default=(0.05, 1.0), metavar="MIN,MAX")
    p.add_argument("--noiseless-probability", type=float, default=0.50)
    p.add_argument("--log10-noise-range", type=lambda x: _pair(x, float), default=(-4.0, -0.7), metavar="MIN,MAX")
    p.add_argument("--effective-dimensionality-range", type=lambda x: _pair(x, float), default=(0.35, 1.0), metavar="MIN,MAX")
    p.add_argument("--global-structure-range", type=lambda x: _pair(x, float), default=(0.25, 2.0), metavar="MIN,MAX")
    p.add_argument("--funnel-bias-range", type=lambda x: _pair(x, float), default=(0.0, 1.5), metavar="MIN,MAX")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    out = resolve_dataset_dir(a.data_root, a.dataset)
    if a.dataset in COCO_DATASETS:
        required_budget_per_dim = int(a.future_target_max_prefix_per_dim) + 100
        if a.budget_per_dim < required_budget_per_dim:
            raise SystemExit(
                f"--budget-per-dim={a.budget_per_dim} is too small for future-improvement targets: "
                f"need at least prefix {a.future_target_max_prefix_per_dim}d + future 100d = {required_budget_per_dim}d."
            )
        function_ids = None
        if a.functions:
            try:
                function_ids = tuple(sorted({int(v.strip()) for v in a.functions.split(",") if v.strip()}))
            except ValueError as exc:
                raise SystemExit("--functions must be comma-separated integer function IDs") from exc
            if not function_ids:
                raise SystemExit("--functions did not contain any function IDs")
        cfg = CollectConfig(
            dimension=a.dimension,
            output_dir=out,
            dataset=a.dataset,
            budget_per_dim=a.budget_per_dim,
            sigma0=a.sigma0,
            seed=a.seed,
            overwrite=a.overwrite,
            allow_noisifier_fallback=a.allow_noisifier_fallback,
            future_target_max_prefix_per_dim=a.future_target_max_prefix_per_dim,
            function_ids=function_ids,
        )
        files = collect_dimension(cfg)
        print(f"Dataset: {a.dataset}; fixed COCO instances: {COCO_INSTANCES}")
        if a.dataset == "coco-noiseless":
            print(f"Stored/available trajectories: {len(files)} (expected 360)")
        else:
            print(f"Stored/available trajectories: {len(files)} (legacy bbob-noisy: 450; Noisifier fallback: 360)")
    else:
        g = SyntheticGeneratorConfig(
            log10_conditioning_min=a.conditioning_range[0],
            log10_conditioning_max=a.conditioning_range[1],
            separable_probability=a.separable_probability,
            interaction_min=a.interaction_range[0],
            interaction_max=a.interaction_range[1],
            no_multimodality_probability=a.no_multimodality_probability,
            multimodality_min=a.multimodality_range[0],
            multimodality_max=a.multimodality_range[1],
            multimodality_frequency_min=a.frequency_range[0],
            multimodality_frequency_max=a.frequency_range[1],
            no_ruggedness_probability=a.no_ruggedness_probability,
            ruggedness_min=a.ruggedness_range[0],
            ruggedness_max=a.ruggedness_range[1],
            noiseless_probability=a.noiseless_probability,
            log10_noise_std_min=a.log10_noise_range[0],
            log10_noise_std_max=a.log10_noise_range[1],
            effective_dimensionality_min=a.effective_dimensionality_range[0],
            effective_dimensionality_max=a.effective_dimensionality_range[1],
            global_structure_min=a.global_structure_range[0],
            global_structure_max=a.global_structure_range[1],
            funnel_bias_min=a.funnel_bias_range[0],
            funnel_bias_max=a.funnel_bias_range[1],
        )
        g.validate()
        files = collect_synthetic_dimension(
            SyntheticCollectConfig(
                dimension=a.dimension,
                output_dir=out,
                n_functions=a.n_functions,
                instances=a.instances,
                budget_per_dim=a.budget_per_dim,
                sigma0=a.sigma0,
                seed=a.seed,
                overwrite=a.overwrite,
                generator=g,
            )
        )
        print(f"Dataset: synthetic; functions={a.n_functions}; instances={a.instances}")
        print(f"Stored/available trajectories: {len(files)}")
    print(f"Output directory: {out.resolve()}")


if __name__ == "__main__":
    main()
