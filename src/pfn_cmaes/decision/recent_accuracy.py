"""Lagged per-surrogate ranking losses as selector inputs.

Only points that a deployed run would have evaluated enter the losses: all candidates during the
shared initialization, afterwards the top half ranked by one surrogate. The corpus follows pure
CMA-ES, so no selector's own choices exist there; a seeded random surrogate stands in for them,
which keeps the inputs independent of any particular selection policy. Online runs call `observe`
with the points their own choices evaluated.
"""

from __future__ import annotations

import zlib
from collections import deque
from typing import Any, Sequence

import numpy as np

from ..ranking import objective_ranks, ranking_distance

RECENT_WINDOWS = (1, 5, 20)


class RecentLosses:
    """Feed one run's records in generation order; `features` never uses the current generation."""

    def __init__(
        self,
        run_id: str,
        surrogate_names: Sequence[str],
        metric: str,
        warmup_generations: int = 10,
        windows: Sequence[int] = RECENT_WINDOWS,
    ) -> None:
        self.windows = tuple(windows)
        self.names = list(surrogate_names)
        self.metric = metric
        self.warmup_generations = warmup_generations
        self.recent: deque[np.ndarray] = deque(maxlen=max(self.windows))
        self.rng = np.random.default_rng(zlib.crc32(run_id.encode()))
        self.generation = 0

    def features(self) -> np.ndarray:
        """Mean loss per window and surrogate, flattened; 0.5 (no ordering information) before any data."""
        if not self.recent:
            return np.full(len(self.windows) * len(self.names), 0.5)
        losses = np.asarray(self.recent)
        return np.concatenate([losses[-window:].mean(axis=0) for window in self.windows])

    def update(self, record: dict[str, Any]) -> None:
        if int(record["generation_index"]) != self.generation:
            raise ValueError(f"Recent losses need consecutive generations: {record['run_id']} at {self.generation}")
        truth = np.asarray(record["true_y"], dtype=float)
        predictions = [np.asarray(record["surrogate_predictions"][name], dtype=float) for name in self.names]
        evaluated = np.arange(len(truth))
        behavior = int(self.rng.integers(len(self.names)))
        if self.generation >= self.warmup_generations:
            evaluated = np.argsort(predictions[behavior], kind="stable")[: max(1, len(truth) // 2)]
        self.observe(truth[evaluated], [p[evaluated] for p in predictions])

    def observe(self, truth: np.ndarray, predictions: Sequence[np.ndarray]) -> None:
        """Add one generation: true values of the evaluated points and every surrogate's predictions there."""
        ranks = objective_ranks(truth)
        self.recent.append(np.asarray([ranking_distance(ranks, objective_ranks(p), self.metric) for p in predictions]))
        self.generation += 1
