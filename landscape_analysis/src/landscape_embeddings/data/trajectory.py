from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CMATrajectory:
    X: np.ndarray
    y: np.ndarray
    population_indices: np.ndarray
    generation_end: np.ndarray
    state_before: dict[str, np.ndarray]
    state_after: dict[str, np.ndarray]
    metadata: dict[str, Any]


def save_trajectory(path: Path | str, trajectory: CMATrajectory) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "X": np.asarray(trajectory.X),
        "y": np.asarray(trajectory.y),
        "population_indices": np.asarray(trajectory.population_indices),
        "generation_end": np.asarray(trajectory.generation_end),
        "metadata_json": np.asarray(json.dumps(trajectory.metadata, sort_keys=True)),
    }
    payload.update({f"state_before__{k}": np.asarray(v) for k, v in trajectory.state_before.items()})
    payload.update({f"state_after__{k}": np.asarray(v) for k, v in trajectory.state_after.items()})
    np.savez_compressed(path, **payload)


def _decode_metadata(raw: np.ndarray | str | bytes) -> dict[str, Any]:
    value: Any = raw
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(str(value))


def load_trajectory(path: Path | str) -> CMATrajectory:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        meta_key = "metadata_json" if "metadata_json" in keys else "metadata"
        if meta_key not in keys:
            raise ValueError(f"Trajectory {path} has no metadata_json/metadata field")
        before = {
            key.split("state_before__", 1)[1]: np.array(z[key], copy=True)
            for key in z.files if key.startswith("state_before__")
        }
        after = {
            key.split("state_after__", 1)[1]: np.array(z[key], copy=True)
            for key in z.files if key.startswith("state_after__")
        }
        # Compatibility with an earlier possible sb__/sa__ prefix.
        if not before:
            before = {key[4:]: np.array(z[key], copy=True) for key in z.files if key.startswith("sb__")}
        if not after:
            after = {key[4:]: np.array(z[key], copy=True) for key in z.files if key.startswith("sa__")}
        return CMATrajectory(
            X=np.array(z["X"], copy=True),
            y=np.array(z["y"], copy=True),
            population_indices=np.array(z["population_indices"], copy=True),
            generation_end=np.array(z["generation_end"], copy=True),
            state_before=before,
            state_after=after,
            metadata=_decode_metadata(z[meta_key]),
        )
