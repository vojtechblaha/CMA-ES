from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence
import hashlib
import json
import os
import warnings

import numpy as np
import pandas as pd

from .base import LandscapeEmbedder
from ..data.dataset import LandscapeSample

_CACHE_SCHEMA = "ela-cache-v2-pflacco-1.2.2"


def _pflacco_imports():
    try:
        from pflacco.classical_ela_features import (
            calculate_dispersion,
            calculate_ela_distribution,
            calculate_ela_level,
            calculate_ela_meta,
            calculate_information_content,
            calculate_nbc,
            calculate_pca,
        )
    except ImportError as exc:
        raise RuntimeError("ELA requires pflacco: pip install -e '.[ela]'") from exc
    return (
        calculate_dispersion,
        calculate_ela_distribution,
        calculate_ela_level,
        calculate_ela_meta,
        calculate_information_content,
        calculate_nbc,
        calculate_pca,
    )


def _compute_feature_payload(X_arr: np.ndarray, y_arr: np.ndarray, seed: int, scale_objective: bool):
    """Pure worker used by joblib/loky for parallel ELA extraction."""
    X_arr = np.asarray(X_arr, dtype=float)
    y_np = np.asarray(y_arr, dtype=float)
    if not np.isfinite(X_arr).all() or not np.isfinite(y_np).all():
        raise ValueError("ELA inputs must be finite")
    if scale_objective:
        lo = float(np.min(y_np)); hi = float(np.max(y_np))
        y_np = np.zeros_like(y_np) if hi - lo <= 1e-15 else (y_np - lo) / (hi - lo)
    X = pd.DataFrame(X_arr, columns=[f"x{i}" for i in range(X_arr.shape[1])])
    y = pd.Series(y_np)
    out: dict[str, float] = {}
    diag = {"runtime_warnings_captured": 0, "subgroup_exceptions": {}, "nonfinite_values_sanitized": 0}
    for fn in _pflacco_imports():
        try:
            kwargs = {"seed": int(seed)} if fn.__name__ == "calculate_information_content" else {}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                vals = fn(X, y, **kwargs)
            diag["runtime_warnings_captured"] += sum(1 for w in caught if issubclass(w.category, RuntimeWarning))
            if isinstance(vals, Mapping):
                for k, v in vals.items():
                    key = str(k); low = key.lower()
                    if "costs_runtime" in low or low.endswith(".runtime") or low.endswith("_runtime"):
                        continue
                    if np.isscalar(v):
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            continue
                        if not np.isfinite(fv):
                            diag["nonfinite_values_sanitized"] += 1
                            fv = float("nan")
                        out[key] = fv
        except Exception:
            name = fn.__name__
            diag["subgroup_exceptions"][name] = int(diag["subgroup_exceptions"].get(name, 0)) + 1
    return out, diag


class ClassicalELAEmbedder(LandscapeEmbedder):
    """Classical pflacco ELA with persistent cross-fold cache and parallel cold-start extraction."""

    name = "ela"
    paper_faithful = True
    implementation_fidelity = (
        "official pflacco implementation with the 2025 comparison feature groups: "
        "disp, ela_distr, ela_level, ela_meta, ic, nbc, pca; raw objective values"
    )
    source_fidelity = "official maintained pflacco feature implementations"
    task_adaptation = "none; scalar concatenation, persistent deterministic cache, downstream train-only imputation"
    training_objective = "none"
    published_weights_used = False
    fidelity_class = "official_library_published_configuration"

    def __init__(self, seed: int = 42, scale_objective: bool = False, n_jobs: int | None = None, cache_dir: str | None = None):
        self.seed = int(seed)
        self.scale_objective = bool(scale_objective)
        self.feature_names_: list[str] | None = None
        self._feature_cache: dict[str, dict[str, float]] = {}
        base_cache = cache_dir or os.environ.get("CMA_ES_ADA_ELA_CACHE_DIR", ".cache/ela")
        self._cache_dir = Path(base_cache) / ("scaled" if self.scale_objective else "raw")
        cpu = os.cpu_count() or 1
        default_jobs = max(1, min(8, cpu - 1 if cpu > 1 else 1))
        self.n_jobs = int(n_jobs if n_jobs is not None else os.environ.get("CMA_ES_ADA_ELA_N_JOBS", str(default_jobs)))
        if self.n_jobs == 0:
            self.n_jobs = 1
        self._diagnostics = self._fresh_diagnostics()

    @staticmethod
    def _imports():
        return _pflacco_imports()

    def _compute_local(self, sample: LandscapeSample):
        X_arr = np.asarray(sample.X, dtype=float)
        y_np = np.asarray(sample.y, dtype=float)
        if not np.isfinite(X_arr).all() or not np.isfinite(y_np).all():
            raise ValueError("ELA inputs must be finite")
        if self.scale_objective:
            lo = float(np.min(y_np)); hi = float(np.max(y_np))
            y_np = np.zeros_like(y_np) if hi - lo <= 1e-15 else (y_np - lo) / (hi - lo)
        X = pd.DataFrame(X_arr, columns=[f"x{i}" for i in range(X_arr.shape[1])])
        y = pd.Series(y_np)
        out = {}
        diag = {"runtime_warnings_captured": 0, "subgroup_exceptions": {}, "nonfinite_values_sanitized": 0}
        for fn in self._imports():
            try:
                kwargs = {"seed": self.seed} if fn.__name__ == "calculate_information_content" else {}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", RuntimeWarning)
                    vals = fn(X, y, **kwargs)
                diag["runtime_warnings_captured"] += sum(1 for w in caught if issubclass(w.category, RuntimeWarning))
                if isinstance(vals, Mapping):
                    for k, v in vals.items():
                        key = str(k); low = key.lower()
                        if "costs_runtime" in low or low.endswith(".runtime") or low.endswith("_runtime"):
                            continue
                        if np.isscalar(v):
                            try: fv = float(v)
                            except (TypeError, ValueError): continue
                            if not np.isfinite(fv):
                                diag["nonfinite_values_sanitized"] += 1
                                fv = float("nan")
                            out[key] = fv
            except Exception:
                name = getattr(fn, "__name__", "unknown")
                diag["subgroup_exceptions"][name] = int(diag["subgroup_exceptions"].get(name, 0)) + 1
        return out, diag

    @staticmethod
    def _fresh_diagnostics() -> dict[str, Any]:
        return {
            "samples_computed": 0,
            "memory_cache_hits": 0,
            "disk_cache_hits": 0,
            "disk_cache_writes": 0,
            "runtime_warnings_captured": 0,
            "subgroup_exceptions": {},
            "nonfinite_values_sanitized": 0,
        }

    def _cache_key(self, sample: LandscapeSample) -> str:
        h = hashlib.sha256()
        h.update(_CACHE_SCHEMA.encode())
        h.update(str(self.seed).encode())
        h.update(b"scaled" if self.scale_objective else b"raw")
        h.update(np.asarray(sample.X, dtype=np.float32).tobytes(order="C"))
        h.update(np.asarray(sample.y, dtype=np.float32).tobytes(order="C"))
        return h.hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self._cache_dir / key[:2] / f"{key}.json"

    def _read_disk_cache(self, key: str) -> dict[str, float] | None:
        if "_imports" in self.__dict__:
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if payload.get("schema") != _CACHE_SCHEMA:
                return None
            values = {str(k): (float("nan") if v is None else float(v)) for k, v in payload.get("values", {}).items()}
            self._diagnostics["disk_cache_hits"] += 1
            return values
        except Exception:
            return None

    def _write_disk_cache(self, key: str, values: dict[str, float]) -> None:
        if "_imports" in self.__dict__:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        safe = {k: (None if not np.isfinite(v) else float(v)) for k, v in values.items()}
        tmp.write_text(json.dumps({"schema": _CACHE_SCHEMA, "values": safe}, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, p)
        self._diagnostics["disk_cache_writes"] += 1

    def _merge_diag(self, diag: dict[str, Any]) -> None:
        self._diagnostics["runtime_warnings_captured"] += int(diag.get("runtime_warnings_captured", 0))
        self._diagnostics["nonfinite_values_sanitized"] += int(diag.get("nonfinite_values_sanitized", 0))
        dst = self._diagnostics["subgroup_exceptions"]
        for k, v in diag.get("subgroup_exceptions", {}).items():
            dst[k] = int(dst.get(k, 0)) + int(v)

    def _many(self, samples: Sequence[LandscapeSample]) -> list[dict[str, float]]:
        samples = list(samples)
        results: list[dict[str, float] | None] = [None] * len(samples)
        missing_idx: list[int] = []
        keys: list[str] = []
        for i, s in enumerate(samples):
            key = self._cache_key(s); keys.append(key)
            if key in self._feature_cache:
                self._diagnostics["memory_cache_hits"] += 1
                results[i] = self._feature_cache[key]
                continue
            cached = self._read_disk_cache(key)
            if cached is not None:
                # JSON null becomes impossible through float(None); older/partial cache is ignored above.
                self._feature_cache[key] = cached
                results[i] = cached
            else:
                missing_idx.append(i)

        if missing_idx:
            jobs = max(1, min(abs(self.n_jobs), len(missing_idx)))
            if jobs == 1 or len(missing_idx) == 1:
                computed = [self._compute_local(samples[i]) for i in missing_idx]
            else:
                try:
                    from joblib import Parallel, delayed
                    computed = Parallel(n_jobs=jobs, backend="loky", batch_size=1)(
                        delayed(_compute_feature_payload)(samples[i].X, samples[i].y, self.seed, self.scale_objective)
                        for i in missing_idx
                    )
                except Exception:
                    # Robust fallback for restricted Windows/HPC environments.
                    computed = [
                        _compute_feature_payload(samples[i].X, samples[i].y, self.seed, self.scale_objective)
                        for i in missing_idx
                    ]
            for i, (vals, diag) in zip(missing_idx, computed):
                key = keys[i]
                self._feature_cache[key] = vals
                results[i] = vals
                self._diagnostics["samples_computed"] += 1
                self._merge_diag(diag)
                try:
                    self._write_disk_cache(key, vals)
                except Exception:
                    pass
        return [r if r is not None else {} for r in results]

    def _one(self, sample: LandscapeSample) -> dict[str, float]:
        return self._many([sample])[0]

    def diagnostics(self) -> dict[str, Any]:
        return {
            **self._diagnostics,
            "cache_hits": int(self._diagnostics.get("memory_cache_hits", 0)) + int(self._diagnostics.get("disk_cache_hits", 0)),
            "feature_count": len(self.feature_names_ or []),
            "memory_cached_samples": len(self._feature_cache),
            "persistent_cache_dir": str(self._cache_dir),
            "n_jobs": self.n_jobs,
        }

    def fit(self, train_samples: Sequence[LandscapeSample], val_samples=None):
        # Keep the in-memory cache across fit/transform in one process. Persistent cache
        # intentionally survives across LOFO folds and separate invocations.
        self._diagnostics = self._fresh_diagnostics()
        names: set[str] = set()
        for f in self._many(train_samples):
            names.update(f.keys())
        if not names:
            raise RuntimeError("pflacco did not produce any ELA features on the training data")
        self.feature_names_ = sorted(names)
        return self

    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        if self.feature_names_ is None:
            self.fit(samples)
        assert self.feature_names_ is not None
        feats = self._many(samples)
        rows = [[f.get(k, np.nan) for k in self.feature_names_] for f in feats]
        return np.asarray(rows, dtype=np.float32)


class ScaledClassicalELAEmbedder(ClassicalELAEmbedder):
    name = "ela_scaled"
    paper_faithful = True
    implementation_fidelity = (
        "official pflacco implementation with the 2025 comparison feature groups: "
        "disp, ela_distr, ela_level, ela_meta, ic, nbc, pca; objective min-max scaled to [0,1] per instance"
    )
    source_fidelity = "official maintained pflacco feature implementations"
    task_adaptation = "none; scalar concatenation, persistent deterministic cache, downstream train-only imputation"

    def __init__(self, seed: int = 42, n_jobs: int | None = None, cache_dir: str | None = None):
        super().__init__(seed=seed, scale_objective=True, n_jobs=n_jobs, cache_dir=cache_dir)
