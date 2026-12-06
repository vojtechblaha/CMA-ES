from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from .data.dataset import LandscapeSample
from .data.targets import TargetSpec
from .models.probe import ProbePredictions


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def regression_scales(samples: list[LandscapeSample], target_specs: tuple[TargetSpec, ...]) -> dict[str, float]:
    """Training-set standard deviations used to normalize regression errors.

    Leave-one-function-out held-out sets contain many instances of *one* family and
    therefore have constant family-level targets. Normalizing RMSE by the held-out
    target std would be undefined, so all splits use the training distribution scale.
    """
    out: dict[str, float] = {}
    for spec in target_specs:
        if spec.task != "regression":
            continue
        vals = np.asarray([s.targets[spec.name] for s in samples], dtype=float)
        std = float(np.std(vals))
        out[spec.name] = std if std > 1e-12 else 1.0
    return out


def evaluate_properties(
    samples: list[LandscapeSample],
    pred: ProbePredictions,
    target_specs: tuple[TargetSpec, ...],
    regression_scale: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "targets": {}, "summary": {}}
    targets: dict[str, Any] = {}
    cls_accuracy: list[float] = []
    cls_balanced: list[float] = []
    regression_nrmse: list[float] = []
    by_category: dict[str, dict[str, list[float]]] = {}
    for spec in target_specs:
        y = np.asarray([s.targets[spec.name] for s in samples])
        p = pred.values[spec.name]
        if spec.task in {"binary", "multiclass"}:
            y = y.astype(int)
            probs = np.asarray(p, dtype=float)
            yh = np.argmax(probs, axis=1)
            acc = _safe_float(accuracy_score(y, yh))
            labels = list(range(int(spec.n_classes or 2)))
            cm = confusion_matrix(y, yh, labels=labels)
            support = cm.sum(axis=1)
            predicted = cm.sum(axis=0)
            m: dict[str, Any] = {
                "accuracy": acc,
                "macro_f1": _safe_float(f1_score(y, yh, average="macro", zero_division=0)),
                "class_labels": labels,
                "class_support": support.astype(int).tolist(),
                "prediction_counts": predicted.astype(int).tolist(),
                "confusion_matrix": cm.astype(int).tolist(),
            }
            if acc is not None:
                cls_accuracy.append(float(acc))
                by_category.setdefault(spec.category, {}).setdefault("classification_accuracy", []).append(float(acc))
            m["nll"] = _safe_float(log_loss(y, np.clip(probs, 1e-9, 1.0), labels=labels))
            if len(np.unique(y)) > 1:
                m["balanced_accuracy"] = _safe_float(balanced_accuracy_score(y, yh))
                m["balanced_accuracy_valid"] = True
                if m["balanced_accuracy"] is not None:
                    cls_balanced.append(float(m["balanced_accuracy"]))
                    by_category.setdefault(spec.category, {}).setdefault("classification_balanced_accuracy", []).append(float(m["balanced_accuracy"]))
            else:
                m["balanced_accuracy"] = None
                m["balanced_accuracy_valid"] = False
            if spec.task == "binary":
                pos = np.clip(probs[:, 1], 1e-9, 1 - 1e-9)
                m["brier"] = _safe_float(brier_score_loss(y, pos))
                m["roc_auc"] = _safe_float(roc_auc_score(y, pos)) if len(np.unique(y)) > 1 else None
            targets[spec.name] = m
        else:
            y = y.astype(float)
            yh = np.asarray(p, dtype=float).reshape(-1)
            rmse = float(np.sqrt(mean_squared_error(y, yh)))
            if regression_scale is not None:
                scale = float(regression_scale.get(spec.name, 1.0))
                scale_source = "train_std"
            else:
                scale = float(np.std(y))
                scale_source = "evaluation_target_std"
            nrmse = rmse / scale if scale > 1e-12 else None
            corr = None
            if len(y) > 1 and np.std(y) > 1e-12 and np.std(yh) > 1e-12:
                corr = _safe_float(np.corrcoef(y, yh)[0, 1])
            r2 = _safe_float(r2_score(y, yh)) if len(y) > 1 and np.std(y) > 1e-12 else None
            targets[spec.name] = {
                "mae": _safe_float(mean_absolute_error(y, yh)),
                "rmse": _safe_float(rmse),
                "nrmse": _safe_float(nrmse) if nrmse is not None else None,
                "normalization_scale": _safe_float(scale),
                "normalization_scale_source": scale_source,
                "r2": r2,
                "pearson_r": corr,
            }
            if nrmse is not None and math.isfinite(nrmse):
                regression_nrmse.append(nrmse)
                by_category.setdefault(spec.category, {}).setdefault("regression_nrmse", []).append(float(nrmse))
    category_summary = {
        category: {
            "mean_classification_accuracy": _safe_float(np.mean(vals.get("classification_accuracy", []))) if vals.get("classification_accuracy") else None,
            "mean_classification_balanced_accuracy": _safe_float(np.mean(vals.get("classification_balanced_accuracy", []))) if vals.get("classification_balanced_accuracy") else None,
            "mean_regression_nrmse": _safe_float(np.mean(vals.get("regression_nrmse", []))) if vals.get("regression_nrmse") else None,
        }
        for category, vals in by_category.items()
    }
    return {
        "n": len(samples),
        "targets": targets,
        "summary": {
            "mean_classification_accuracy": _safe_float(np.mean(cls_accuracy)) if cls_accuracy else None,
            "mean_classification_balanced_accuracy": _safe_float(np.mean(cls_balanced)) if cls_balanced else None,
            "mean_regression_nrmse": _safe_float(np.mean(regression_nrmse)) if regression_nrmse else None,
            "n_classification_targets": sum(1 for s in target_specs if s.task in {"binary", "multiclass"}),
            "n_balanced_accuracy_targets_valid": len(cls_balanced),
            "n_regression_targets": sum(1 for s in target_specs if s.task == "regression"),
            "n_regression_nrmse_targets_valid": len(regression_nrmse),
            "by_category": category_summary,
        },
    }
