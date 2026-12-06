from __future__ import annotations

from typing import Any

import numpy as np

from .targets import (
    FUTURE_IMPROVEMENT_CLASS_THRESHOLDS,
    FUTURE_IMPROVEMENT_HORIZONS_D,
    FUTURE_IMPROVEMENT_TARGET_VERSION,
    future_improvement_class_name,
    future_improvement_regression_name,
)


def robust_objective_scale(observed_y: np.ndarray) -> float:
    """Translation-robust objective scale estimated only from the observed prefix.

    The scale is deliberately based on spread, not the absolute objective level, so
    BBOB objective offsets do not dominate the normalization.
    """
    y = np.asarray(observed_y, dtype=float).reshape(-1)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 1.0
    q10, q25, q50, q75, q90 = np.quantile(y, [0.10, 0.25, 0.50, 0.75, 0.90])
    spread90 = float(q90 - q10)
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(y - q50))) * 1.4826
    # Floating-point floor only; unlike abs(median), this preserves near translation invariance.
    floor = np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(y))))
    return max(spread90, iqr, mad, floor, 1e-15)


def future_improvement_targets(
    full_y: np.ndarray,
    prefix_evaluations: int,
    dimension: int,
) -> tuple[dict[str, float | int], dict[str, Any]]:
    """Derive leakage-free future optimization targets from one full CMA trajectory.

    Features/embeddings are built from evaluations [0:prefix_evaluations]. Targets use
    only later evaluations. Objective minimization is assumed, as in BBOB/CMA-ES.
    """
    y = np.asarray(full_y, dtype=float).reshape(-1)
    prefix = int(prefix_evaluations)
    d = int(dimension)
    if prefix <= 0 or d <= 0:
        raise ValueError("prefix_evaluations and dimension must be positive")
    if y.size < prefix:
        raise ValueError(f"trajectory has {y.size} evaluations, fewer than prefix {prefix}")
    observed = y[:prefix]
    finite_observed = observed[np.isfinite(observed)]
    if finite_observed.size == 0:
        raise ValueError("observed objective prefix contains no finite values")

    current_best = float(np.min(finite_observed))
    scale = robust_objective_scale(finite_observed)
    target_values: dict[str, float | int] = {}
    by_horizon: dict[str, Any] = {}

    for h in FUTURE_IMPROVEMENT_HORIZONS_D:
        end = prefix + int(h) * d
        if y.size < end:
            raise ValueError(
                f"trajectory has {y.size} evaluations but {end} are required for the {h}d future target"
            )
        candidate = y[:end]
        candidate = candidate[np.isfinite(candidate)]
        if candidate.size == 0:
            raise ValueError(f"no finite objective values through future horizon {h}d")
        future_best = float(np.min(candidate))
        raw_improvement = max(0.0, current_best - future_best)
        relative_improvement = raw_improvement / scale
        log_improvement = float(np.log10(1.0 + relative_improvement))
        cls = int(np.digitize(relative_improvement, FUTURE_IMPROVEMENT_CLASS_THRESHOLDS, right=False))
        target_values[future_improvement_regression_name(h)] = log_improvement
        target_values[future_improvement_class_name(h)] = cls
        by_horizon[f"{h}d"] = {
            "horizon_evaluations": int(h * d),
            "best_before": current_best,
            "best_after": future_best,
            "absolute_improvement": raw_improvement,
            "relative_improvement": float(relative_improvement),
            "log10_1p_relative_improvement": log_improvement,
            "class": cls,
        }

    diagnostics = {
        "version": FUTURE_IMPROVEMENT_TARGET_VERSION,
        "prefix_evaluations": prefix,
        "dimension": d,
        "robust_observed_scale": float(scale),
        "class_thresholds_relative_improvement": list(FUTURE_IMPROVEMENT_CLASS_THRESHOLDS),
        "horizons": by_horizon,
    }
    return target_values, diagnostics
