#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import ensure_src_on_path, preload_torch_on_windows

ensure_src_on_path()
# On Windows, load PyTorch before NumPy/SciPy/sklearn DLLs. This prevents a
# known loader-order WinError 1114 while remaining a no-op in ELA-only envs.
preload_torch_on_windows()

import argparse
import json
import platform
import sys
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from landscape_embeddings.data.dataset import (
    find_trajectory_files,
    load_landscape_samples,
    resolve_dataset_dir,
    stratified_split_by_function,
)
from landscape_embeddings.data.trajectory import load_trajectory
from landscape_embeddings.data.targets import (
    DATASET_KEYS,
    FUTURE_IMPROVEMENT_CLASS_NAMES,
    FUTURE_IMPROVEMENT_CLASS_THRESHOLDS,
    FUTURE_IMPROVEMENT_HORIZONS_D,
    FUTURE_IMPROVEMENT_TARGET_VERSION,
    target_specs_for_dataset,
)
from landscape_embeddings.embedders.base import EmbedderConfig
from landscape_embeddings.embedders.registry import APPROACHES, make_embedder
from landscape_embeddings.metrics import evaluate_properties, regression_scales
from landscape_embeddings.models.probe import (
    CLASSIFICATION_HEADS,
    REGRESSION_HEADS,
    LandscapePropertyProbe,
    ProbeConfig,
)


def dependency_versions() -> dict[str, str | None]:
    """Record package versions that can materially affect feature numerics."""
    packages = [
        "numpy", "scipy", "pandas", "scikit-learn", "torch",
        "pflacco", "ripser", "tabpfn", "cma", "coco-experiment",
        "deep-ela", "deep_ela",
    ]
    out: dict[str, str | None] = {}
    for name in packages:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out



def cmaes_matrix(samples) -> tuple[np.ndarray, tuple[str, ...]]:
    if not samples:
        return np.empty((0, 0), dtype=np.float32), tuple()
    names = samples[0].cmaes_feature_names
    if not names:
        raise ValueError("CMA-ES values requested but trajectory does not expose CMA-ES state features")
    rows = []
    for sample in samples:
        if sample.cmaes_values is None or tuple(sample.cmaes_feature_names or ()) != tuple(names):
            raise ValueError(f"Inconsistent/missing CMA-ES state for trajectory {sample.trajectory_id}")
        rows.append(np.asarray(sample.cmaes_values, dtype=np.float32))
    return np.stack(rows, axis=0), tuple(names)


def append_cmaes_values(z: np.ndarray, samples) -> tuple[np.ndarray, tuple[str, ...]]:
    cma, names = cmaes_matrix(samples)
    if cma.shape[0] != z.shape[0]:
        raise ValueError("CMA-ES feature row count does not match embedding row count")
    return np.concatenate([z, cma], axis=1), names


def sanitize_embedding_matrix(name: str, z: np.ndarray, expected_rows: int) -> tuple[np.ndarray, dict[str, int]]:
    """Validate an embedding matrix and replace +/-inf with NaN for train-only imputation."""
    arr = np.asarray(z)
    if arr.ndim != 2:
        raise ValueError(f"{name} embedding must be 2-D, got shape {arr.shape}")
    if arr.shape[0] != expected_rows:
        raise ValueError(f"{name} embedding row count {arr.shape[0]} != expected {expected_rows}")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} embedding has zero features")
    # Keep embeddings in float64 through the probe preprocessing. In particular,
    # TinyTLA has many almost-constant persistence-image coordinates where premature
    # float32 conversion makes downstream scaling substantially less stable.
    arr = arr.astype(np.float64, copy=True)
    posinf = int(np.isposinf(arr).sum())
    neginf = int(np.isneginf(arr).sum())
    nan = int(np.isnan(arr).sum())
    if posinf or neginf:
        arr[np.isinf(arr)] = np.nan
    return arr, {
        "rows": int(arr.shape[0]),
        "features": int(arr.shape[1]),
        "nan_values": nan,
        "positive_infinity_values_sanitized": posinf,
        "negative_infinity_values_sanitized": neginf,
        "all_missing_columns": int(np.all(np.isnan(arr), axis=0).sum()),
    }


def _raw_coco_budget_status(data_dir: Path, dataset: str, dimension: int, required: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Return all and usable trajectory lengths grouped by function ID."""
    all_lengths: dict[int, list[int]] = {}
    usable: dict[int, list[int]] = {}
    for path in find_trajectory_files(data_dir, dimension, dataset):
        try:
            tr = load_trajectory(path)
            fid = int(tr.metadata.get("function_id", -1))
            if fid < 0:
                continue
            n = int(len(tr.y))
            all_lengths.setdefault(fid, []).append(n)
            if n >= required:
                usable.setdefault(fid, []).append(n)
        except Exception:
            continue
    return all_lengths, usable


def _expected_coco_functions(dataset: str, all_lengths: dict[int, list[int]]) -> list[int]:
    if dataset == "coco-noiseless":
        return list(range(1, 25))
    # Legacy bbob-noisy convention is f101..f130; Noisifier fallback uses f1..f24.
    ids = sorted(all_lengths)
    if any(fid >= 100 for fid in ids):
        return list(range(101, 131))
    return list(range(1, 25)) if ids else []


def ensure_coco_dataset_ready(a: argparse.Namespace, data_dir: Path) -> None:
    """Repair short legacy COCO trajectories in-place before probing.

    We require all 15 COCO instances for every expected function to have enough
    evaluations for the observed prefix plus the longest future target. Valid
    trajectories are retained by the collector; only short/old ones are replaced.
    """
    if not a.dataset.startswith("coco-"):
        return
    required = int(a.dimension) * (int(a.points_per_dim) + max(FUTURE_IMPROVEMENT_HORIZONS_D))
    all_lengths, usable = _raw_coco_budget_status(data_dir, a.dataset, a.dimension, required)
    expected = _expected_coco_functions(a.dataset, all_lengths)
    # If a direct noisy directory is empty we cannot know whether legacy or fallback
    # is intended; normal generation should be run first in that case.
    if not expected:
        return
    bad = [fid for fid in expected if len(usable.get(fid, [])) < 15]
    if not bad:
        return
    if not a.auto_regenerate_short_coco:
        return

    print(
        "COCO dataset contains short/legacy trajectories; automatically repairing "
        f"{len(bad)} function(s): " + ",".join(f"f{fid}" for fid in bad),
        flush=True,
    )
    from landscape_embeddings.cma_collect import CollectConfig, collect_dimension

    # Keep the normal generous collection budget. It is intentionally much larger
    # than the minimum prefix+100d requirement and valid existing trajectories are
    # skipped, so this only costs work for stale files/functions.
    repair_budget_per_dim = max(int(a.coco_repair_budget_per_dim), int(a.points_per_dim) + max(FUTURE_IMPROVEMENT_HORIZONS_D))
    cfg = CollectConfig(
        dimension=int(a.dimension),
        output_dir=data_dir,
        dataset=a.dataset,
        budget_per_dim=repair_budget_per_dim,
        sigma0=float(a.coco_repair_sigma0),
        seed=int(a.coco_repair_seed),
        overwrite=False,
        allow_noisifier_fallback=bool(a.dataset == "coco-noisy"),
        future_target_max_prefix_per_dim=max(50, int(a.points_per_dim)),
        function_ids=tuple(bad),
    )
    collect_dimension(cfg)

    all_after, usable_after = _raw_coco_budget_status(data_dir, a.dataset, a.dimension, required)
    still_bad = [fid for fid in expected if len(usable_after.get(fid, [])) < 15]
    if still_bad:
        details = []
        for fid in still_bad:
            vals = all_after.get(fid, [])
            details.append(
                f"f{fid}: usable={len(usable_after.get(fid, []))}/15, "
                f"max_evals={max(vals) if vals else 0}"
            )
        raise SystemExit("Automatic COCO repair did not produce a complete dataset: " + "; ".join(details))
    print("COCO trajectory repair complete; all expected functions have 15 usable instances.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe a landscape representation with leave-one-function-out evaluation.")
    p.add_argument("--dataset", choices=DATASET_KEYS, default="coco-noiseless",
                   help="coco-noiseless, coco-noisy, or synthetic")
    p.add_argument("--approach", required=True, choices=APPROACHES)
    p.add_argument("--test-function", type=int, required=True,
                   help="Function family held out completely (1-24 noiseless; noisy IDs depend on variant; 1..N synthetic).")
    p.add_argument("--points-per-dim", type=int, required=True)
    p.add_argument("--dimension", type=int, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Optional direct dataset directory; overrides --data-root/<dataset>.")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument(
        "--auto-regenerate-short-coco", action=argparse.BooleanOptionalAction, default=True,
        help="Automatically regenerate short/legacy COCO trajectories before probing (default: enabled).",
    )
    p.add_argument("--coco-repair-budget-per-dim", type=int, default=1000,
                   help="Budget per dimension used only for automatic COCO trajectory repair.")
    p.add_argument("--coco-repair-sigma0", type=float, default=2.0)
    p.add_argument("--coco-repair-seed", type=int, default=42)
    p.add_argument(
        "--use-cmaes-values", action="store_true",
        help="Append the CMA-ES optimizer-state snapshot at the observed prefix to the learned/handcrafted embedding.",
    )
    p.add_argument(
        "--classification-head", choices=CLASSIFICATION_HEADS, default="linear",
        help="Downstream head used for binary/multiclass landscape properties.",
    )
    p.add_argument(
        "--regression-head", choices=REGRESSION_HEADS, default="linear",
        help="Downstream head used for continuous landscape properties.",
    )
    p.add_argument(
        "--probe", choices=CLASSIFICATION_HEADS, default=None,
        help="Deprecated shorthand: set BOTH --classification-head and --regression-head to the same value.",
    )
    p.add_argument("--probe-hidden-layers", default="128,64",
                   help="Comma-separated MLP hidden widths, e.g. 256,128,64.")
    p.add_argument("--probe-alpha", type=float, default=1.0,
                   help="Regularization alpha for ridge heads (classifier uses C=1/alpha).")
    p.add_argument("--probe-n-estimators", type=int, default=500,
                   help="Number of trees for random_forest/extra_trees heads.")
    p.add_argument("--probe-c", type=float, default=1.0, help="C for rbf_svm heads.")
    p.add_argument("--probe-gamma", default="scale", help="Gamma for rbf_svm heads; default 'scale'.")
    p.add_argument("--probe-max-iter", type=int, default=1000,
                   help="Maximum epochs/iterations for MLP and iterative sklearn heads.")
    p.add_argument("--probe-n-jobs", type=int, default=-1)
    p.add_argument("--ela-n-jobs", type=int, default=None, help="Parallel workers for cold ELA feature extraction; default min(8, CPU-1).")
    p.add_argument("--ela-cache-dir", default=None, help="Persistent ELA cache directory; default .cache/ela.")
    p.add_argument("--probe-mlp-activation", choices=("relu", "gelu", "tanh", "silu"), default="gelu")
    p.add_argument("--probe-mlp-dropout", type=float, default=0.1)
    p.add_argument("--probe-mlp-learning-rate", type=float, default=1e-3)
    p.add_argument("--probe-mlp-weight-decay", type=float, default=1e-4)
    p.add_argument("--probe-mlp-batch-size", type=int, default=64)
    p.add_argument("--probe-mlp-patience", type=int, default=30)
    p.add_argument("--probe-mlp-min-delta", type=float, default=1e-5)
    p.add_argument("--probe-tree-max-depth", type=int, default=None)
    p.add_argument("--probe-tree-min-samples-leaf", type=int, default=1)
    p.add_argument("--probe-tree-max-features", default="default",
                   help="default, sqrt, log2, none, integer, or floating fraction for RF/ExtraTrees. default=sklearn task-specific default.")
    p.add_argument("--probe-hgb-learning-rate", type=float, default=0.05)
    p.add_argument("--probe-hgb-max-leaf-nodes", type=int, default=31)
    p.add_argument("--probe-hgb-l2", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=20)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    if a.probe is not None:
        # Backwards-compatible shorthand; explicit task-family flags win only when
        # the shorthand is absent to avoid silently mixing configurations.
        a.classification_head = a.probe
        a.regression_head = a.probe
    try:
        probe_hidden_layers = tuple(int(v.strip()) for v in a.probe_hidden_layers.split(",") if v.strip())
    except ValueError as exc:
        raise SystemExit("--probe-hidden-layers must be a comma-separated list of integers") from exc
    if not probe_hidden_layers:
        raise SystemExit("--probe-hidden-layers must contain at least one width")
    if any(v <= 0 for v in probe_hidden_layers):
        raise SystemExit("--probe-hidden-layers widths must all be positive")
    if not 0.0 <= a.probe_mlp_dropout < 1.0:
        raise SystemExit("--probe-mlp-dropout must be in [0,1)")
    if a.probe_mlp_learning_rate <= 0 or a.probe_mlp_batch_size <= 0 or a.probe_mlp_patience <= 0:
        raise SystemExit("MLP learning rate, batch size, and patience must be positive")
    tmf = a.probe_tree_max_features.strip().lower() if isinstance(a.probe_tree_max_features, str) else a.probe_tree_max_features
    if tmf == "none":
        tree_max_features = None
    elif tmf in {"default", "sqrt", "log2"}:
        tree_max_features = tmf
    else:
        try:
            tree_max_features = float(tmf) if "." in str(tmf) else int(tmf)
        except ValueError as exc:
            raise SystemExit("--probe-tree-max-features must be default, sqrt, log2, none, integer, or float") from exc
    gamma_text = str(a.probe_gamma).strip().lower()
    if gamma_text in {"scale", "auto"}:
        probe_gamma = gamma_text
    else:
        try:
            probe_gamma = float(gamma_text)
        except ValueError as exc:
            raise SystemExit("--probe-gamma must be 'scale', 'auto', or a positive float") from exc
        if probe_gamma <= 0:
            raise SystemExit("--probe-gamma numeric value must be > 0")
    if a.probe_alpha < 0 or a.probe_n_estimators <= 0 or a.probe_tree_min_samples_leaf <= 0:
        raise SystemExit("probe alpha must be >=0; n-estimators and tree-min-samples-leaf must be positive")
    if a.dataset == "coco-noiseless" and not 1 <= a.test_function <= 24:
        raise SystemExit("For coco-noiseless --test-function must be in 1..24")
    data_dir = a.data_dir if a.data_dir is not None else resolve_dataset_dir(a.data_root, a.dataset)
    ensure_coco_dataset_ready(a, data_dir)
    seen = load_landscape_samples(
        data_dir, a.dataset, a.dimension, a.points_per_dim, exclude_function=a.test_function
    )
    heldout = load_landscape_samples(
        data_dir, a.dataset, a.dimension, a.points_per_dim, only_function=a.test_function
    )
    if not seen:
        raise SystemExit(f"No training samples found in {data_dir}. Generate the selected dataset and/or lower --points-per-dim.")
    if not heldout:
        required = int(a.dimension) * (int(a.points_per_dim) + max(FUTURE_IMPROVEMENT_HORIZONS_D)) if a.dataset.startswith("coco-") else int(a.dimension) * int(a.points_per_dim)
        raw_lengths = []
        for path in find_trajectory_files(data_dir, a.dimension, a.dataset):
            try:
                tr = load_trajectory(path)
                if int(tr.metadata.get("function_id", -1)) == int(a.test_function):
                    raw_lengths.append(int(len(tr.y)))
            except Exception:
                continue
        detail = ""
        if raw_lengths:
            detail = (
                f" Found {len(raw_lengths)} raw f{a.test_function} trajectories, "
                f"evaluation lengths min/median/max={min(raw_lengths)}/"
                f"{int(np.median(raw_lengths))}/{max(raw_lengths)}; need >= {required}."
            )
            if a.dataset.startswith("coco-"):
                detail += " Automatic repair was attempted; rerun with --no-auto-regenerate-short-coco only if you intentionally want manual dataset management."
        raise SystemExit(
            f"No held-out function f{a.test_function} samples with enough evaluations found in {data_dir}." + detail
        )
    dataset_variants = sorted({str(s.metadata.get("noise_variant", "none")) for s in [*seen, *heldout]})
    if a.dataset == "coco-noisy" and len(dataset_variants) > 1:
        raise SystemExit(
            "The selected coco-noisy directory mixes incompatible noise variants "
            f"{dataset_variants}. Keep legacy bbob-noisy and Noisifier-fallback data in separate directories "
            "and select one with --data-dir."
        )
    train, val, test = stratified_split_by_function(seen, a.seed)
    if not train or not test:
        raise SystemExit("Not enough instances to create train/test splits; collect more instances.")

    specs = target_specs_for_dataset(a.dataset)
    print(
        f"dataset={a.dataset} approach={a.approach} d={a.dimension} ppd={a.points_per_dim} "
        f"heldout=f{a.test_function} | train={len(train)} val={len(val)} "
        f"id_test={len(test)} heldout={len(heldout)}"
    )
    print("targets=" + ",".join(f"{s.name}:{s.task}" for s in specs))

    cfg = EmbedderConfig(
        device=a.device, seed=a.seed, latent_dim=a.latent_dim, epochs=a.epochs,
        batch_size=a.batch_size, learning_rate=a.learning_rate, patience=a.patience,
        ela_n_jobs=a.ela_n_jobs, ela_cache_dir=a.ela_cache_dir,
    )
    embedder = make_embedder(a.approach, a.dimension, cfg)
    embedder.fit(train, val)
    Z_train, q_train = sanitize_embedding_matrix("train", embedder.transform(train), len(train))
    if val:
        Z_val, q_val = sanitize_embedding_matrix("validation", embedder.transform(val), len(val))
    else:
        Z_val = np.empty((0, Z_train.shape[1]), dtype=np.float64)
        q_val = {"rows": 0, "features": int(Z_train.shape[1]), "nan_values": 0,
                 "positive_infinity_values_sanitized": 0, "negative_infinity_values_sanitized": 0,
                 "all_missing_columns": 0}
    Z_test, q_test = sanitize_embedding_matrix("test", embedder.transform(test), len(test))
    Z_heldout, q_heldout = sanitize_embedding_matrix("heldout", embedder.transform(heldout), len(heldout))
    cmaes_feature_names: tuple[str, ...] = tuple()
    embedding_dim_before_cmaes = int(Z_train.shape[1])
    if a.use_cmaes_values:
        Z_train, cmaes_feature_names = append_cmaes_values(Z_train, train)
        if val:
            Z_val, val_names = append_cmaes_values(Z_val, val)
            if val_names != cmaes_feature_names:
                raise SystemExit("CMA-ES feature schema mismatch in validation split")
        Z_test, test_names = append_cmaes_values(Z_test, test)
        Z_heldout, heldout_names = append_cmaes_values(Z_heldout, heldout)
        if test_names != cmaes_feature_names or heldout_names != cmaes_feature_names:
            raise SystemExit("CMA-ES feature schema mismatch across splits")
        print(f"CMA-ES values appended: {len(cmaes_feature_names)} optimizer-state features")
    if any(v["positive_infinity_values_sanitized"] or v["negative_infinity_values_sanitized"]
           for v in (q_train, q_val, q_test, q_heldout)):
        print("NOTE: non-finite embedding values were sanitized to NaN and will be train-only imputed.")

    probe_cfg = ProbeConfig(
        classification_kind=a.classification_head,
        regression_kind=a.regression_head,
        seed=a.seed,
        hidden_layers=probe_hidden_layers,
        alpha=a.probe_alpha,
        n_estimators=a.probe_n_estimators,
        c=a.probe_c,
        gamma=probe_gamma,
        max_iter=a.probe_max_iter,
        n_jobs=a.probe_n_jobs,
        device=a.device,
        mlp_activation=a.probe_mlp_activation,
        mlp_dropout=a.probe_mlp_dropout,
        mlp_learning_rate=a.probe_mlp_learning_rate,
        mlp_weight_decay=a.probe_mlp_weight_decay,
        mlp_batch_size=a.probe_mlp_batch_size,
        mlp_patience=a.probe_mlp_patience,
        mlp_min_delta=a.probe_mlp_min_delta,
        tree_max_depth=a.probe_tree_max_depth,
        tree_min_samples_leaf=a.probe_tree_min_samples_leaf,
        tree_max_features=tree_max_features,
        hgb_learning_rate=a.probe_hgb_learning_rate,
        hgb_max_leaf_nodes=a.probe_hgb_max_leaf_nodes,
        hgb_l2_regularization=a.probe_hgb_l2,
    )
    probe = LandscapePropertyProbe(specs, config=probe_cfg).fit(
        Z_train, train, Z_val if val else None, val if val else None
    )
    reg_scale = regression_scales(train, specs)
    metrics = {
        "in_distribution_test": evaluate_properties(test, probe.predict(Z_test), specs, reg_scale),
        "heldout_function": evaluate_properties(heldout, probe.predict(Z_heldout), specs, reg_scale),
    }
    if val:
        metrics["validation"] = evaluate_properties(val, probe.predict(Z_val), specs, reg_scale)

    now = datetime.now(timezone.utc)
    result = {
        "timestamp_utc": now.isoformat(),
        "dataset": a.dataset,
        "data_dir": str(data_dir),
        "dataset_variants": dataset_variants,
        "approach": a.approach,
        "paper_faithful": bool(embedder.paper_faithful),
        "fidelity_class": str(embedder.fidelity_class),
        "implementation_fidelity": str(embedder.implementation_fidelity),
        "source_fidelity": str(embedder.source_fidelity),
        "task_adaptation": str(embedder.task_adaptation),
        "published_weights_used": bool(embedder.published_weights_used),
        "training_objective": str(embedder.training_objective),
        "representation_requires_training": bool(embedder.requires_training),
        "classification_head": a.classification_head,
        "regression_head": a.regression_head,
        "probe_config": probe_cfg.to_dict(),
        "probe_training_info": probe.training_info,
        "test_function": a.test_function,
        "dimension": a.dimension,
        "points_per_dim": a.points_per_dim,
        "n_points": a.dimension * a.points_per_dim,
        "embedding_dim": int(Z_train.shape[1]),
        "embedding_dim_before_cmaes": embedding_dim_before_cmaes,
        "use_cmaes_values": bool(a.use_cmaes_values),
        "cmaes_feature_names": list(cmaes_feature_names),
        "cmaes_feature_dim": len(cmaes_feature_names),
        "embedding_quality": {"train": q_train, "validation": q_val, "test": q_test, "heldout": q_heldout},
        "embedder_diagnostics": embedder.diagnostics() if hasattr(embedder, "diagnostics") else {},
        "target_specs": [vars(s) for s in specs],
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test), "heldout": len(heldout)},
        "trajectory_ids": {
            "train": [s.trajectory_id for s in train],
            "validation": [s.trajectory_id for s in val],
            "test": [s.trajectory_id for s in test],
            "heldout": [s.trajectory_id for s in heldout],
        },
        "metrics": metrics,
        # Explicit top-level view for downstream analysis; the same information is
        # retained under metrics.<split>.targets for backwards compatibility.
        "per_target_metrics": {
            split: block.get("targets", {}) for split, block in metrics.items()
        },
        "future_improvement_targets": (
            {
                "version": FUTURE_IMPROVEMENT_TARGET_VERSION,
                "horizons_per_dimension": list(FUTURE_IMPROVEMENT_HORIZONS_D),
                "regression_target": "log10(1 + absolute_improvement / robust_observed_prefix_scale)",
                "classification_thresholds_relative_improvement": list(FUTURE_IMPROVEMENT_CLASS_THRESHOLDS),
                "classification_class_names": list(FUTURE_IMPROVEMENT_CLASS_NAMES),
            }
            if a.dataset in {"coco-noiseless", "coco-noisy"} else None
        ),
        "config": {**vars(a), "data_root": str(a.data_root), "data_dir": str(data_dir), "results_dir": str(a.results_dir)},
        "runtime": {"python": sys.version, "platform": platform.platform(), "packages": dependency_versions()},
    }

    result_variant = "with_cmaes_values" if a.use_cmaes_values else "embedding_only"
    out_dir = a.results_dir / result_variant / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{a.approach}_d{a.dimension}_ppd{a.points_per_dim}_holdout_f{a.test_function:04d}"
        f"_cls-{a.classification_head}_reg-{a.regression_head}_seed{a.seed}"
    )
    detail_path = out_dir / f"{stem}.json"
    detail_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    metrics_path = a.results_dir / result_variant / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")

    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Saved: {detail_path}")


if __name__ == "__main__":
    main()
