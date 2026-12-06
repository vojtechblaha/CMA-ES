#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

import argparse
import subprocess
import sys
from pathlib import Path

from landscape_embeddings.data.dataset import find_trajectory_files, resolve_dataset_dir
from landscape_embeddings.data.targets import DATASET_KEYS, FUTURE_IMPROVEMENT_HORIZONS_D
from landscape_embeddings.data.trajectory import load_trajectory
from landscape_embeddings.embedders.registry import APPROACHES, CANONICAL_APPROACHES
from landscape_embeddings.models.probe import CLASSIFICATION_HEADS, REGRESSION_HEADS


def csv_ints(x: str) -> list[int]:
    return [int(v) for v in x.split(",") if v.strip()]


def csv_strs(x: str) -> list[str]:
    return [v.strip() for v in x.split(",") if v.strip()]


def infer_functions(data_dir: Path, dataset: str, dimension: int) -> list[int]:
    return sorted({int(load_trajectory(p).metadata["function_id"]) for p in find_trajectory_files(data_dir, dimension, dataset)})




def validate_coco_readiness(data_dir: Path, dataset: str, dimension: int, points_per_dim: list[int], functions: list[int]) -> None:
    """Fail before a long matrix run when any COCO holdout lacks future-label budget."""
    if dataset not in {"coco-noiseless", "coco-noisy"}:
        return
    max_ppd = max(int(v) for v in points_per_dim)
    required = int(dimension) * (max_ppd + max(FUTURE_IMPROVEMENT_HORIZONS_D))
    lengths: dict[int, list[int]] = {int(fid): [] for fid in functions}
    for path in find_trajectory_files(data_dir, dimension, dataset):
        try:
            tr = load_trajectory(path)
            fid = int(tr.metadata.get("function_id", -1))
            if fid in lengths:
                lengths[fid].append(int(len(tr.y)))
        except Exception:
            continue
    bad = []
    for fid in functions:
        vals = lengths.get(int(fid), [])
        usable = sum(v >= required for v in vals)
        if usable == 0:
            bad.append((int(fid), len(vals), max(vals) if vals else 0))
    if bad:
        preview = ", ".join(f"f{fid}(files={n}, max_evals={mx})" for fid, n, mx in bad[:12])
        more = "" if len(bad) <= 12 else f" ... +{len(bad)-12} more"
        raise SystemExit(
            f"Dataset is not ready for max ppd={max_ppd}: need >= {required} evaluations per trajectory "
            f"(prefix {max_ppd}d + future {max(FUTURE_IMPROVEMENT_HORIZONS_D)}d). "
            f"Missing/short holdouts: {preview}{more}. Re-run main_generate_dataset.py with the current collector; "
            "short legacy trajectories are regenerated automatically."
        )

def main() -> None:
    p = argparse.ArgumentParser(description="Run a grid of leave-one-function-out probing experiments.")
    p.add_argument("--dataset", choices=DATASET_KEYS, default="coco-noiseless")
    p.add_argument("--dimension", type=int, required=True)
    p.add_argument("--approaches", type=csv_strs, default=list(CANONICAL_APPROACHES),
                   help="Comma-separated methods. Default: all canonical methods (legacy aliases excluded).")
    p.add_argument("--functions", type=csv_ints, default=None,
                   help="Comma-separated held-out function IDs. Default: 1..24 for noiseless; discovered IDs for noisy/synthetic.")
    p.add_argument("--points-per-dim", type=csv_ints, default=[5, 10, 20, 50])
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--use-cmaes-values", action="store_true",
                   help="Append CMA-ES optimizer-state features to every representation before probing.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--classification-head", choices=CLASSIFICATION_HEADS, default="linear")
    p.add_argument("--regression-head", choices=REGRESSION_HEADS, default="linear")
    p.add_argument("--probe", choices=CLASSIFICATION_HEADS, default=None,
                   help="Deprecated shorthand setting both task-family heads.")
    p.add_argument("--probe-hidden-layers", default="128,64")
    p.add_argument("--probe-alpha", type=float, default=1.0)
    p.add_argument("--probe-n-estimators", type=int, default=500)
    p.add_argument("--probe-c", type=float, default=1.0)
    p.add_argument("--probe-gamma", default="scale")
    p.add_argument("--probe-max-iter", type=int, default=1000)
    p.add_argument("--probe-n-jobs", type=int, default=-1)
    p.add_argument("--probe-mlp-activation", choices=("relu", "gelu", "tanh", "silu"), default="gelu")
    p.add_argument("--probe-mlp-dropout", type=float, default=0.1)
    p.add_argument("--probe-mlp-learning-rate", type=float, default=1e-3)
    p.add_argument("--probe-mlp-weight-decay", type=float, default=1e-4)
    p.add_argument("--probe-mlp-batch-size", type=int, default=64)
    p.add_argument("--probe-mlp-patience", type=int, default=30)
    p.add_argument("--probe-mlp-min-delta", type=float, default=1e-5)
    p.add_argument("--probe-tree-max-depth", type=int, default=None)
    p.add_argument("--probe-tree-min-samples-leaf", type=int, default=1)
    p.add_argument("--probe-tree-max-features", default="default")
    p.add_argument("--probe-hgb-learning-rate", type=float, default=0.05)
    p.add_argument("--probe-hgb-max-leaf-nodes", type=int, default=31)
    p.add_argument("--probe-hgb-l2", type=float, default=0.0)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=20)
    a = p.parse_args()
    if a.probe is not None:
        a.classification_head = a.probe
        a.regression_head = a.probe

    invalid = set(a.approaches) - set(APPROACHES)
    if invalid:
        raise SystemExit(f"Unknown approaches: {sorted(invalid)}")
    data_dir = resolve_dataset_dir(a.data_root, a.dataset)
    functions = a.functions
    if functions is None:
        if a.dataset == "coco-noiseless":
            functions = list(range(1, 25))
        elif a.dataset == "coco-noisy":
            functions = infer_functions(data_dir, a.dataset, a.dimension)
        else:
            functions = infer_functions(data_dir, a.dataset, a.dimension)
    if not functions:
        raise SystemExit(f"No function IDs found for {a.dataset} in {data_dir}")
    validate_coco_readiness(data_dir, a.dataset, a.dimension, a.points_per_dim, functions)
    for method in a.approaches:
        for ppd in a.points_per_dim:
            for fid in functions:
                cmd = [
                    sys.executable, "main_probe.py",
                    "--dataset", a.dataset,
                    "--approach", method,
                    "--test-function", str(fid),
                    "--points-per-dim", str(ppd),
                    "--dimension", str(a.dimension),
                    "--data-root", str(a.data_root),
                    "--results-dir", str(a.results_dir),
                    "--device", a.device,
                    "--seed", str(a.seed),
                    "--classification-head", a.classification_head,
                    "--regression-head", a.regression_head,
                    "--probe-hidden-layers", a.probe_hidden_layers,
                    "--probe-alpha", str(a.probe_alpha),
                    "--probe-n-estimators", str(a.probe_n_estimators),
                    "--probe-c", str(a.probe_c),
                    "--probe-gamma", str(a.probe_gamma),
                    "--probe-max-iter", str(a.probe_max_iter),
                    "--probe-n-jobs", str(a.probe_n_jobs),
                    "--probe-mlp-activation", a.probe_mlp_activation,
                    "--probe-mlp-dropout", str(a.probe_mlp_dropout),
                    "--probe-mlp-learning-rate", str(a.probe_mlp_learning_rate),
                    "--probe-mlp-weight-decay", str(a.probe_mlp_weight_decay),
                    "--probe-mlp-batch-size", str(a.probe_mlp_batch_size),
                    "--probe-mlp-patience", str(a.probe_mlp_patience),
                    "--probe-mlp-min-delta", str(a.probe_mlp_min_delta),
                    "--probe-tree-min-samples-leaf", str(a.probe_tree_min_samples_leaf),
                    "--probe-tree-max-features", str(a.probe_tree_max_features),
                    "--probe-hgb-learning-rate", str(a.probe_hgb_learning_rate),
                    "--probe-hgb-max-leaf-nodes", str(a.probe_hgb_max_leaf_nodes),
                    "--probe-hgb-l2", str(a.probe_hgb_l2),
                    "--latent-dim", str(a.latent_dim),
                    "--epochs", str(a.epochs),
                    "--batch-size", str(a.batch_size),
                    "--learning-rate", str(a.learning_rate),
                    "--patience", str(a.patience),
                ]
                if a.use_cmaes_values:
                    cmd += ["--use-cmaes-values"]
                if a.probe_tree_max_depth is not None:
                    cmd += ["--probe-tree-max-depth", str(a.probe_tree_max_depth)]
                print("RUN", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
