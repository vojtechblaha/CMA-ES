from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .bbob_properties import targets_for_function
from .future_improvement import future_improvement_targets
from .targets import FUTURE_IMPROVEMENT_HORIZONS_D
from .targets import TargetSpec, target_specs_for_dataset
from .trajectory import load_trajectory
from .cmaes_features import CMAES_FEATURE_NAMES, cmaes_features_at_prefix


@dataclass
class LandscapeSample:
    X: np.ndarray
    y: np.ndarray
    function_id: int
    instance_id: int
    dimension: int
    trajectory_id: str
    n_points: int
    dataset: str
    target_values: dict[str, float | int] | None = None
    lower_bounds: np.ndarray | None = None
    upper_bounds: np.ndarray | None = None
    metadata: dict[str, Any] | None = None
    cmaes_values: np.ndarray | None = None
    cmaes_feature_names: tuple[str, ...] | None = None

    @property
    def target_specs(self) -> tuple[TargetSpec, ...]:
        return target_specs_for_dataset(self.dataset)

    @property
    def targets(self) -> dict[str, float | int]:
        if self.target_values is not None:
            return self.target_values
        if self.dataset in {"coco-noiseless", "coco-noisy"}:
            return targets_for_function(self.function_id, self.dataset).as_dict()
        raise ValueError(f"Sample {self.trajectory_id!r} has no target_values")


def resolve_dataset_dir(data_root: Path | str, dataset: str) -> Path:
    return Path(data_root) / dataset


def find_trajectory_files(data_dir: Path | str, dimension: int, dataset: str | None = None) -> list[Path]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    candidates = sorted(data_dir.glob(f"*_d{int(dimension)}_*.npz"))
    if not candidates:
        candidates = sorted(data_dir.glob("*.npz"))
    if dataset is None:
        return candidates
    prefix = {
        "coco-noiseless": "coco_noiseless_",
        "coco-noisy": "coco_noisy_",
        "synthetic": "synthetic_",
    }.get(dataset)
    if prefix:
        by_name = [p for p in candidates if p.name.startswith(prefix)]
        if by_name:
            return by_name
    # Metadata fallback keeps custom filenames usable.
    out: list[Path] = []
    for path in candidates:
        try:
            tr = load_trajectory(path)
        except Exception:
            continue
        if str(tr.metadata.get("dataset")) == dataset and int(tr.metadata.get("dimension", dimension)) == int(dimension):
            out.append(path)
    return out


def _bounds(md: dict[str, Any], key: str, dimension: int) -> np.ndarray | None:
    value = md.get(key)
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        arr = np.repeat(arr, dimension)
    return arr if arr.size == dimension else None


def load_landscape_samples(
    data_dir: Path | str,
    dataset: str,
    dimension: int,
    points_per_dim: int,
    *,
    exclude_function: int | None = None,
    only_function: int | None = None,
) -> list[LandscapeSample]:
    n_points = int(dimension) * int(points_per_dim)
    if n_points <= 0:
        raise ValueError("dimension * points_per_dim must be positive")
    out: list[LandscapeSample] = []
    for path in find_trajectory_files(data_dir, dimension, dataset):
        tr = load_trajectory(path)
        md = dict(tr.metadata)
        fid = int(md["function_id"])
        iid = int(md.get("instance_id", 0))
        if exclude_function is not None and fid == int(exclude_function):
            continue
        if only_function is not None and fid != int(only_function):
            continue
        if len(tr.y) < n_points:
            continue
        if dataset == "synthetic":
            target_values = md.get("landscape_targets")
        else:
            # COCO property targets are augmented with leakage-free future optimization
            # targets. Embeddings only see the prefix, while labels use the retained
            # continuation of the same CMA trajectory.
            required = n_points + max(FUTURE_IMPROVEMENT_HORIZONS_D) * int(dimension)
            if len(tr.y) < required:
                continue
            target_values = targets_for_function(fid, dataset).as_dict()
            future_values, future_diag = future_improvement_targets(tr.y, n_points, dimension)
            target_values.update(future_values)
            md["derived_future_improvement"] = future_diag
        cma_snapshot = cmaes_features_at_prefix(tr, n_points, dimension) if dataset in {"coco-noiseless", "coco-noisy", "synthetic"} else None
        if cma_snapshot is not None:
            md["derived_cmaes_snapshot"] = {
                "generation_index": int(cma_snapshot.generation_index),
                "state_source": cma_snapshot.state_source,
                "feature_names": list(cma_snapshot.names),
            }
        out.append(
            LandscapeSample(
                X=np.asarray(tr.X[:n_points], dtype=np.float32),
                y=np.asarray(tr.y[:n_points], dtype=np.float32),
                function_id=fid,
                instance_id=iid,
                dimension=int(dimension),
                trajectory_id=path.stem,
                n_points=n_points,
                dataset=dataset,
                target_values=target_values,
                lower_bounds=_bounds(md, "lower_bounds", dimension),
                upper_bounds=_bounds(md, "upper_bounds", dimension),
                metadata=md,
                cmaes_values=None if cma_snapshot is None else np.asarray(cma_snapshot.values, dtype=np.float32),
                cmaes_feature_names=None if cma_snapshot is None else tuple(cma_snapshot.names),
            )
        )
    return out


def stratified_split_by_function(
    samples: list[LandscapeSample], seed: int = 42
) -> tuple[list[LandscapeSample], list[LandscapeSample], list[LandscapeSample]]:
    """Split instances inside each *seen* function family into train/val/test.

    With the standard 15 instances this yields 9/3/3 instances per function. Entire
    trajectories remain intact, so no evaluated point can leak between splits.
    """
    if not samples:
        return [], [], []
    rng = np.random.default_rng(seed)
    by_function: dict[int, list[LandscapeSample]] = {}
    for s in samples:
        by_function.setdefault(int(s.function_id), []).append(s)
    train: list[LandscapeSample] = []
    val: list[LandscapeSample] = []
    test: list[LandscapeSample] = []
    for fid in sorted(by_function):
        group = list(by_function[fid])
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        n = len(group)
        if n == 1:
            train.extend(group)
            continue
        if n == 2:
            train.append(group[0]); test.append(group[1]); continue
        n_val = max(1, int(round(0.20 * n)))
        n_test = max(1, int(round(0.20 * n)))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        n_train = n - n_val - n_test
        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])
    return train, val, test
