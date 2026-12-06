from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def nested_get(d: dict[str, Any] | None, *path: str):
    cur: Any = d
    for key in path:
        if cur is None or not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def probe_signature(result: dict[str, Any]) -> str:
    """Stable short signature preventing accidental mixing of probe hyperparameters."""
    payload = {
        "classification_head": result.get("classification_head"),
        "regression_head": result.get("regression_head"),
        "seed": nested_get(result, "config", "seed"),
        "probe_config": result.get("probe_config") or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def result_family_key(result: dict[str, Any]) -> tuple[Any, ...]:
    variants = tuple(result.get("dataset_variants") or ())
    return (
        result.get("dataset"),
        result.get("approach"),
        result.get("dimension"),
        result.get("points_per_dim"),
        result.get("classification_head"),
        result.get("regression_head"),
        bool(result.get("use_cmaes_values", nested_get(result, "config", "use_cmaes_values") or False)),
        nested_get(result, "config", "seed"),
        variants,
        probe_signature(result),
    )


def latest_results_per_holdout(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last JSONL occurrence for each configuration + held-out function.

    metrics.jsonl is append-only, therefore file order is the most direct definition of
    "latest evaluation" and is robust even for legacy rows with missing timestamps.
    """
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for result in results:
        key = (*result_family_key(result), result.get("test_function"))
        if key not in latest:
            order.append(key)
        latest[key] = result
    return [latest[k] for k in order]


def pooled_balanced_accuracy(
    results: list[dict[str, Any]],
    split: str,
    target_name: str | None = None,
) -> float | None:
    """Balanced accuracy from confusion matrices pooled across benchmark folds."""
    by_target: dict[str, np.ndarray] = {}
    for result in results:
        targets = nested_get(result, "metrics", split, "targets") or {}
        for name, metrics in targets.items():
            if target_name is not None and name != target_name:
                continue
            cm = metrics.get("confusion_matrix") if isinstance(metrics, dict) else None
            if cm is None:
                continue
            a = np.asarray(cm, dtype=np.int64)
            if a.ndim != 2 or a.shape[0] != a.shape[1]:
                continue
            if name in by_target:
                if by_target[name].shape == a.shape:
                    by_target[name] += a
            else:
                by_target[name] = a.copy()

    scores: list[float] = []
    for cm in by_target.values():
        support = cm.sum(axis=1)
        valid = support > 0
        if int(valid.sum()) < 2:
            continue
        recalls = np.diag(cm)[valid] / support[valid]
        scores.append(float(np.mean(recalls)))
    return float(np.mean(scores)) if scores else None
