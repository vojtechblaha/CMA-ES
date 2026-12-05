"""Ranking targets, aligned with candidate rows (smaller objective is better)."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, rankdata, weightedtau
from sklearn.metrics import ndcg_score

PREDICTION_TARGETS = ("improvement", "ranking")
RANKING_METRICS = ("kendall", "weighted_kendall", "ndcg")


def objective_ranks(values: np.ndarray) -> np.ndarray:
    """One-based average ranks, retaining ties and the original candidate order."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Ranking values must be a nonempty finite vector.")
    return rankdata(values, method="average")


def validate_ranks(ranks: np.ndarray, size: int) -> np.ndarray:
    ranks = np.asarray(ranks, dtype=float)
    if ranks.shape != (size,) or size < 1 or not np.isfinite(ranks).all():
        raise ValueError("Ranks must be finite and aligned with candidate_x.")
    if not np.array_equal(ranks, objective_ranks(ranks)):
        raise ValueError("Expected one-based average ranks (including ties).")
    return ranks


def ranking_distance(true_ranks: np.ndarray, surrogate_ranks: np.ndarray, metric: str) -> float:
    """Return loss in [0, 1]; zero is best. Constant truth has no ordering loss.

    Kendall losses use (1 - tau) / 2. A constant predictor against nonconstant
    truth receives 0.5 (undefined correlation is interpreted as no information).
    Weighted tau uses additive hyperbolic weights determined by TRUE rank only;
    tied truth items receive equal weights. NDCG uses linear gain n - true_rank,
    logarithmic discount over the full population and averages predicted ties.
    """
    if metric not in RANKING_METRICS:
        raise ValueError(f"Unknown ranking metric: {metric!r}")
    truth = np.asarray(true_ranks, dtype=float)
    if truth.ndim != 1:
        raise ValueError("true_ranks must be a vector.")
    truth = validate_ranks(truth, len(truth))
    pred = validate_ranks(surrogate_ranks, len(truth))
    if len(truth) < 2 or np.ptp(truth) == 0:
        return 0.0
    if metric == "ndcg":
        return float(np.clip(1.0 - ndcg_score((len(truth) - truth)[None, :], -pred[None, :]), 0, 1))
    if np.ptp(pred) == 0:
        return 0.5
    if metric == "kendall":
        tau = kendalltau(truth, pred, variant="b").statistic
    else:
        importance = rankdata(truth, method="min").astype(np.int64) - 1
        tau = weightedtau(truth, pred, rank=importance, additive=True).statistic
    return float(np.clip((1.0 - tau) / 2.0, 0, 1))


def checkpoint_filename(
    dimension: int, held_out_function_id: int, prediction_target: str = "improvement", ranking_metric: str = "kendall"
) -> str:
    suffix = f"_ranking_{ranking_metric}" if prediction_target == "ranking" else ""
    return f"decision_model_dim{dimension}_heldout_f{held_out_function_id}{suffix}.pt"
