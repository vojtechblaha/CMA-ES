from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trajectory import CMATrajectory


CMAES_FEATURE_NAMES = (
    "cma_eval_count",
    "cma_eval_count_per_dim",
    "cma_generation",
    "cma_generation_progress",
    "cma_popsize",
    "cma_mu",
    "cma_sigma",
    "cma_log10_sigma",
    "cma_log10_condition_number",
    "cma_mean_norm_per_sqrt_dim",
    "cma_mean_abs_mean",
    "cma_stds_mean",
    "cma_stds_min",
    "cma_stds_max",
    "cma_pc_norm_per_sqrt_dim",
    "cma_p_sigma_norm_per_sqrt_dim",
    "cma_cov_trace_per_dim",
    "cma_cov_logdet_per_dim",
    "cma_cov_eig_log10_mean",
    "cma_cov_eig_log10_std",
)


@dataclass(frozen=True)
class CMAESFeatureSnapshot:
    values: np.ndarray
    names: tuple[str, ...]
    generation_index: int
    state_source: str


def _finite_float(x, default=np.nan) -> float:
    try:
        value = float(np.asarray(x).reshape(()))
    except Exception:
        return float(default)
    return value if np.isfinite(value) else float(default)


def _state_value(state: dict[str, np.ndarray], key: str, index: int | None):
    arr = state.get(key)
    if arr is None:
        return None
    arr = np.asarray(arr)
    if index is None:
        return arr[0] if arr.ndim >= 1 and len(arr) else None
    if arr.ndim == 0 or index < 0 or index >= len(arr):
        return None
    return arr[index]


def cmaes_features_at_prefix(tr: CMATrajectory, n_points: int, dimension: int) -> CMAESFeatureSnapshot:
    """Return a compact CMA-ES optimizer-state vector at an observed prefix.

    If the prefix ends inside a generation, CMA-ES has not called ``tell`` for that
    partial generation yet. In that case the state after the last fully completed
    generation is the causally correct state. If no generation is complete, the
    first pre-``tell`` state is used.
    """
    d = int(dimension)
    if d <= 0 or n_points <= 0:
        raise ValueError("dimension and n_points must be positive")
    ends = np.asarray(tr.generation_end, dtype=np.int64).reshape(-1)
    completed = int(np.searchsorted(ends, int(n_points), side="right") - 1)
    if completed >= 0:
        state = tr.state_after
        idx = completed
        source = "state_after_completed_generation"
        completed_evals = int(ends[completed])
        next_end = int(ends[completed + 1]) if completed + 1 < len(ends) else completed_evals + int(tr.metadata.get("popsize", 1))
    else:
        state = tr.state_before
        idx = 0 if tr.state_before else None
        source = "state_before_first_generation"
        completed_evals = 0
        next_end = int(ends[0]) if len(ends) else int(tr.metadata.get("popsize", 1))

    popsize = _finite_float(_state_value(state, "popsize", idx), tr.metadata.get("popsize", np.nan))
    mu = _finite_float(_state_value(state, "mu", idx), tr.metadata.get("mu", np.nan))
    sigma = _finite_float(_state_value(state, "sigma", idx))
    cond = _finite_float(_state_value(state, "condition_number", idx))
    countiter = _finite_float(_state_value(state, "countiter", idx), max(completed + 1, 0))
    countevals_state = _finite_float(_state_value(state, "countevals", idx), completed_evals)

    mean = np.asarray(_state_value(state, "mean", idx), dtype=np.float64).reshape(-1) if _state_value(state, "mean", idx) is not None else np.full(d, np.nan)
    stds = np.asarray(_state_value(state, "stds", idx), dtype=np.float64).reshape(-1) if _state_value(state, "stds", idx) is not None else np.full(d, np.nan)
    pc = np.asarray(_state_value(state, "pc", idx), dtype=np.float64).reshape(-1) if _state_value(state, "pc", idx) is not None else np.full(d, np.nan)
    ps = np.asarray(_state_value(state, "p_sigma", idx), dtype=np.float64).reshape(-1) if _state_value(state, "p_sigma", idx) is not None else np.full(d, np.nan)
    C = np.asarray(_state_value(state, "C", idx), dtype=np.float64) if _state_value(state, "C", idx) is not None else np.full((d, d), np.nan)

    eig = np.full(d, np.nan, dtype=np.float64)
    if C.shape == (d, d) and np.all(np.isfinite(C)):
        try:
            eig = np.linalg.eigvalsh((C + C.T) * 0.5)
            eig = np.maximum(eig, np.finfo(np.float64).tiny)
        except np.linalg.LinAlgError:
            pass
    logeig = np.log10(eig) if np.all(eig > 0) else np.full_like(eig, np.nan)
    logdet = float(np.sum(np.log(eig)) / d) if np.all(np.isfinite(eig)) and np.all(eig > 0) else np.nan

    denom = max(next_end - completed_evals, 1)
    generation_progress = float(np.clip((int(n_points) - completed_evals) / denom, 0.0, 1.0))
    sqrt_d = np.sqrt(float(d))
    values = np.asarray([
        float(n_points),
        float(n_points) / d,
        countiter,
        generation_progress,
        popsize,
        mu,
        sigma,
        np.log10(max(sigma, np.finfo(float).tiny)) if np.isfinite(sigma) and sigma > 0 else np.nan,
        np.log10(max(cond, 1.0)) if np.isfinite(cond) and cond > 0 else np.nan,
        np.linalg.norm(mean) / sqrt_d if mean.size and np.any(np.isfinite(mean)) else np.nan,
        np.nanmean(np.abs(mean)) if mean.size and np.any(np.isfinite(mean)) else np.nan,
        np.nanmean(stds) if stds.size and np.any(np.isfinite(stds)) else np.nan,
        np.nanmin(stds) if stds.size and np.any(np.isfinite(stds)) else np.nan,
        np.nanmax(stds) if stds.size and np.any(np.isfinite(stds)) else np.nan,
        np.linalg.norm(pc) / sqrt_d if pc.size and np.any(np.isfinite(pc)) else np.nan,
        np.linalg.norm(ps) / sqrt_d if ps.size and np.any(np.isfinite(ps)) else np.nan,
        np.trace(C) / d if C.shape == (d, d) and np.all(np.isfinite(C)) else np.nan,
        logdet,
        np.nanmean(logeig) if np.any(np.isfinite(logeig)) else np.nan,
        np.nanstd(logeig) if np.any(np.isfinite(logeig)) else np.nan,
    ], dtype=np.float32)
    return CMAESFeatureSnapshot(values=values, names=CMAES_FEATURE_NAMES, generation_index=max(completed, -1), state_source=source)
