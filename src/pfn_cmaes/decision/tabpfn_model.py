"""Nearest-landscape in-context regression with pretrained TabPFN V3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from ..interfaces import DecisionModel
from ..landscape_features import new_tabpfn_v3
from ..ranking import RANKING_METRICS, ranking_distance
from ..types import GenerationState, SurrogateDecision
from .precomputed_context import load_context_bank


class LandscapeContextBank:
    """Exclude the held-out function before schema, imputation and scaling.

    Rows are generations, with one regression label per surrogate. Each query
    retrieves min(1000, available) rows; all surrogates use the same neighbors.
    """

    def __init__(
        self,
        root: Path,
        *,
        dimension: int,
        excluded_function: int,
        surrogate_names: list[str],
        feature_protocol: dict,
        common_evolution_control: dict,
        ranking_metric: str,
        context_size: int = 1000,
        precomputed: Path | None = None,
    ):
        if context_size < 1 or ranking_metric not in RANKING_METRICS:
            raise ValueError("Invalid context size or ranking metric.")
        self.surrogate_names = list(surrogate_names)
        self.context_size = context_size
        self.excluded_function = excluded_function
        self.dimension = dimension
        self.ranking_metric = ranking_metric
        if precomputed is None:
            rows, targets, ids = self._raw_rows(root, feature_protocol, common_evolution_control)
            self.feature_names = sorted(set().union(*(row.keys() for row in rows)))
            values = self._matrix(rows)
        else:
            self.feature_names, values, targets, ids = load_context_bank(
                precomputed,
                excluded_function=excluded_function,
                surrogate_names=self.surrogate_names,
                feature_protocol=feature_protocol,
                common_evolution_control=common_evolution_control,
                ranking_metric=ranking_metric,
            )
            values[~np.isfinite(values)] = np.nan
        # All-missing columns are dropped using context data only.
        keep = np.any(np.isfinite(values), axis=0)
        if not keep.any():
            raise ValueError("Context has no finite landscape features.")
        self.feature_names = [name for name, valid in zip(self.feature_names, keep, strict=True) if valid]
        values = values[:, keep]
        self.medians = np.nanmedian(values, axis=0)
        values = np.where(np.isfinite(values), values, self.medians)
        self.mean = values.mean(axis=0)
        self.scale = values.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0
        self.x = (values - self.mean) / self.scale
        self.y = np.asarray(targets, dtype=float)
        self.ids = ids

    def _raw_rows(self, root: Path, feature_protocol: dict, common_evolution_control: dict) -> tuple[list, list, list]:
        rows, targets, ids = [], [], []
        for path in sorted(Path(root).glob("f*_i*_d*_s*/dataset.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record["function_id"] == self.excluded_function:
                        continue
                    features = record.get("landscape_features")
                    if record.get("prediction_target") != "ranking" or features is None:
                        continue
                    protocol = record.get("metadata", {}).get("feature_protocol", {})
                    if protocol.get("name") != feature_protocol["name"]:
                        continue
                    if protocol != feature_protocol:
                        raise ValueError(f"Feature protocol mismatch in {path}:{line_number}")
                    if record["metadata"].get("common_evolution_control") != common_evolution_control:
                        raise ValueError(f"Evolution control mismatch in {path}:{line_number}")
                    if set(record["surrogate_ranks"]) != set(self.surrogate_names):
                        raise ValueError(f"Surrogate portfolio mismatch in {path}:{line_number}")
                    target = [
                        ranking_distance(record["true_ranks"], record["surrogate_ranks"][name], self.ranking_metric)
                        for name in self.surrogate_names
                    ]
                    if not isinstance(features, dict) or not features:
                        raise ValueError(f"Malformed landscape features in {path}:{line_number}")
                    rows.append(features)
                    targets.append(target)
                    ids.append(
                        {
                            "function_id": record["function_id"],
                            "dimension": record["dimension"],
                            "run_id": record["run_id"],
                            "generation_index": record["generation_index"],
                            "line": line_number,
                        }
                    )
        if not rows:
            raise ValueError(f"No eligible landscape records in {root}, excluding function {self.excluded_function}.")
        return rows, targets, ids

    def _matrix(self, rows: list[dict]) -> np.ndarray:
        values = np.asarray([[row.get(name, np.nan) for name in self.feature_names] for row in rows], dtype=float)
        return np.where(np.isfinite(values), values, np.nan)

    def nearest(self, features: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        query = self._matrix([features])
        query = (np.where(np.isfinite(query), query, self.medians) - self.mean) / self.scale
        distances = np.sum((self.x - query) ** 2, axis=1)
        k = min(self.context_size, len(self.x))
        # Stable tie handling makes selection independent of partial-sort implementations.
        indices = np.argsort(distances, kind="stable")[:k]
        return self.x[indices], self.y[indices], query, indices, np.sqrt(distances[indices])


class TabPFNV3DecisionModel(DecisionModel):
    def __init__(
        self,
        bank: LandscapeContextBank,
        *,
        device: str = "cpu",
        seed: int = 42,
        n_estimators: int = 2,
        regressor_factory: Callable | None = None,
    ):
        self.bank = bank
        self._regressor = None
        self._factory = regressor_factory or (
            lambda: new_tabpfn_v3(device=device, seed=seed, n_estimators=n_estimators)
        )

    def score(self, state: GenerationState, surrogate_names: list[str]) -> SurrogateDecision:
        if surrogate_names != self.bank.surrogate_names:
            raise ValueError("Runtime surrogate order differs from the context bank.")
        features = state.metadata.get("landscape_features")
        if features is None:
            raise ValueError("TabPFNv3 selection requires 100 past true evaluations.")
        x, y, query, indices, distances = self.bank.nearest(features)
        if self._regressor is None:
            self._regressor = self._factory()
        predictions = []
        for column in range(len(surrogate_names)):
            # fit constructs a new in-context task; it does not optimize weights.
            self._regressor.fit(x, y[:, column])
            prediction = float(np.asarray(self._regressor.predict(query)).reshape(-1)[0])
            predictions.append(prediction)
        if not np.isfinite(predictions).all():
            raise RuntimeError("TabPFNv3 returned nonfinite ranking predictions.")
        predicted = dict(zip(surrogate_names, predictions, strict=True))
        return SurrogateDecision(
            goodness={name: -value for name, value in predicted.items()},
            chosen_surrogate_name=surrogate_names[int(np.argmin(predictions))],
            metadata={
                "model_type": "tabpfn_v3",
                "prediction_target": "ranking",
                "ranking_metric": self.bank.ranking_metric,
                "predicted_distances": predicted,
                "context_count": len(indices),
                "context_pool_size": len(self.bank.x),
                "excluded_function": self.bank.excluded_function,
                "query_dimension": self.bank.dimension,
                "context_records": [self.bank.ids[int(i)] for i in indices],
                "context_distances": distances.tolist(),
            },
        )
