"""Artifact checks for the small E00 pilot, independent of process execution."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from pfn_cmaes.ranking import objective_ranks

FUNCTIONS = (1, 8)
METRICS = ("kendall", "weighted_kendall", "ndcg")
PORTFOLIO = ("lq_linear", "lq_quadratic", "gp_matern", "rf", "svm_rank")
CONTROL = {"class": "EvaluateTopFraction", "kwargs": {"fraction": 0.5}}
HISTORY_CAP = 512


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_directory(root: Path, function: int) -> Path:
    return root / f"f{function}_i1_d5_s42"


def sorted_rows(y, x, skip: int) -> np.ndarray:
    rows = np.column_stack([np.asarray(y, dtype=float), np.asarray(x, dtype=float)])[skip:]
    return rows[np.lexsort(rows.T[::-1])]


def validate_dataset(
    path: Path,
    function: int,
    extractor: str | None = None,
    *,
    instance: int = 1,
    expected_records: int | None = 20,
) -> dict:
    rows = read_jsonl(path)
    require(bool(rows), f"Empty collection {path}")
    if expected_records is not None:
        require(
            len(rows) == expected_records,
            f"Expected {expected_records} fresh collection records in {path}, got {len(rows)}",
        )
    previous_x, previous_y = [], []
    feature_rows = 0
    trajectory = hashlib.sha256()
    protocol = rows[0]["metadata"].get("feature_protocol")
    for generation, row in enumerate(rows):
        require(row["generation_index"] == generation, "Appended, duplicated, or missing collection generations")
        require(
            (row["function_id"], row["instance_id"], row["dimension"]) == (function, instance, 5),
            "Wrong dataset identity",
        )
        require(row["prediction_target"] == "ranking", "Wrong collection target")
        require(row["metadata"]["common_evolution_control"] == CONTROL, "Dataset control mismatch")
        x, y = np.asarray(row["candidate_x"]), np.asarray(row["true_y"])
        require(x.shape == (10, 5) and np.isfinite(x).all(), "Malformed candidates")
        require(y.shape == (10,), "Truth must align with candidates")
        trajectory.update(x.astype(float).tobytes() + y.astype(float).tobytes())
        require(np.array_equal(row["true_ranks"], objective_ranks(y)), "True ranks are not candidate-aligned")
        require(tuple(row["surrogate_ranks"]) == PORTFOLIO, "Wrong surrogate order")
        require(tuple(row["surrogate_predictions"]) == PORTFOLIO, "Wrong prediction portfolio")
        for name in PORTFOLIO:
            predicted = np.asarray(row["surrogate_predictions"][name])
            require(predicted.shape == (10,), "Predictions must align with candidates")
            require(np.array_equal(row["surrogate_ranks"][name], objective_ranks(predicted)), "Surrogate rank mismatch")
        if generation:
            # The collector serializes at most the latest 512 history rows.
            expected_x = np.concatenate(previous_x)[-HISTORY_CAP:]
            expected_y = np.concatenate(previous_y)[-HISTORY_CAP:]
            require(np.array_equal(row["history_y"], expected_y), "History includes wrong truth")
            # np.argsort orders tied objective values differently on different CPUs,
            # so compare points as sets after the partial generation at the cap.
            skip = len(expected_y) % len(y)
            require(
                np.shape(row["history_x"]) == expected_x.shape
                and np.array_equal(
                    sorted_rows(row["history_y"], row["history_x"], skip), sorted_rows(expected_y, expected_x, skip)
                ),
                "History includes wrong points",
            )
        else:
            require(not row["history_x"] and not row["history_y"], "Initial history must be empty")
        if extractor:
            metadata = row["metadata"]
            require(metadata.get("feature_protocol") == protocol, "Feature protocol changed during collection")
            require(protocol["name"] == extractor and protocol["window"] == 100, "Wrong extractor protocol")
            require(protocol["history_order"] == "true_evaluation_call_order", "Wrong feature chronology protocol")
            require(metadata["feature_history_count"] == min(100, generation * 10), "Wrong feature history size")
            if generation < 10:
                require(row["landscape_features"] is None and not row["landscape_token_file"], "Premature features")
            elif extractor == "tabpfn_attention":
                token = (path.parent / row["landscape_token_file"]).resolve()
                require(token.is_relative_to(path.parent.resolve()), "Token path escapes its run")
                with np.load(token) as stored:
                    require(stored["tokens"].shape == (100, 512), "Wrong token shape")
                    require(np.isfinite(stored["tokens"]).all(), "Nonfinite tokens")
                feature_rows += 1
            else:
                features = row["landscape_features"]
                require(isinstance(features, dict) and bool(features), "Missing landscape features")
                require(all(value is None or np.isfinite(value) for value in features.values()), "Nonfinite features")
                feature_rows += 1
        order = np.argsort(y)
        previous_x.append(x[order])
        previous_y.append(y[order])
    size = path.stat().st_size
    return {
        "records": len(rows),
        "sha256": file_hash(path),
        "bytes": size,
        "bytes_per_record": size / len(rows),
        "feature_or_token_records": feature_rows,
        "trajectory_sha256": trajectory.hexdigest(),
        "feature_protocol": protocol,
    }


def validate_checkpoint(path: Path, function: int, metric: str) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "held_out_function_id": function,
        "training_seed": 42,
        "dimension": 5,
        "surrogate_names": list(PORTFOLIO),
        "prediction_target": "ranking",
        "ranking_metric": metric,
        "common_evolution_control": CONTROL,
        "training_mode": "ranking_mse",
    }
    for key, value in expected.items():
        require(checkpoint.get(key) == value, f"Checkpoint {key} mismatch")
    require(
        all(torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values()), "Nonfinite model weights"
    )
    return {"path": str(path), "sha256": file_hash(path), **expected}


def validate_training_log(path: Path) -> float:
    losses = [float(value) for value in re.findall(r"\bloss=([^\s]+)", path.read_text(encoding="utf-8"))]
    require(len(losses) == 1 and np.isfinite(losses).all(), "Expected one finite training loss")
    return losses[0]


def validate_evaluation(
    run: Path, function: int, metric: str, foundation: bool = False, warmup_true_evals: int = 0
) -> dict:
    logs = read_jsonl(run / "generation_logs.jsonl")
    summaries = read_jsonl(run / "run_summary.jsonl")
    require(len(summaries) == 1, "Expected one fresh run summary")
    summary = summaries[0]
    require(
        (summary["function_id"], summary["instance_id"], summary["dimension"]) == (function, 1, 5),
        "Wrong evaluation identity",
    )
    require(logs and summary["generations"] == len(logs) <= 40, "Summary/generation count mismatch")
    require(summary["logs"] == logs, "Embedded and separate generation logs disagree")
    require(np.isfinite(summary["best_y"]), "Nonfinite best objective")
    total, warmup, decisions, context_counts = 0, 0, 0, []
    required_warmup = max(warmup_true_evals, 100 if foundation else 0)
    for generation, log in enumerate(logs):
        require(log["generation_index"] == generation and log["mode"] == "decision", "Invalid evaluation sequence")
        metadata = log["metadata"]
        require(
            metadata["prediction_target"] == "ranking" and metadata["common_evolution_control"] == CONTROL,
            "Evaluation protocol mismatch",
        )
        decision = metadata["decision_metadata"]
        if total < required_warmup:
            require(decision.get("warmup") is True and log["num_true_evals"] == 10, "Incorrect shared warm-up")
            require(log["surrogate_name"] is None and not log["decision_goodness"], "Warm-up credited to a surrogate")
            require(log["num_surrogate_evals"] == 0, "Warm-up used surrogate predictions")
            warmup += 10
        else:
            require(not decision.get("warmup"), "Unexpected warm-up")
            predicted = decision["predicted_distances"]
            require(
                tuple(predicted) == PORTFOLIO and np.isfinite(list(predicted.values())).all(),
                "Invalid predicted losses",
            )
            require(decision["ranking_metric"] == metric, "Evaluation metric mismatch")
            require(log["surrogate_name"] == min(predicted, key=predicted.get), "Selection is not exact argmin")
            require(log["num_true_evals"] == 5, "Top-50% must consume five true evaluations")
            if foundation:
                ids = decision["context_records"]
                count = decision["context_count"]
                require(decision["excluded_function"] == function, "Wrong retrieval exclusion")
                require(ids and all(item["function_id"] != function for item in ids), "Held-out retrieval leakage")
                require(count == len(ids) == min(1000, decision["context_pool_size"]), "Wrong context count")
                context_counts.append(count)
            decisions += 1
        total += log["num_true_evals"]
    require(warmup == required_warmup, "Incomplete shared warm-up")
    require(decisions > 0, "No actual selector decisions were exercised")
    require(total == summary["true_evaluations"] <= 200, "Summary/true-budget mismatch")
    return {
        "function": function,
        "metric": metric,
        "generations": len(logs),
        "true_evaluations": total,
        "selector_decisions": decisions,
        "warmup_true_evaluations": warmup,
        "actual_context_counts": sorted(set(context_counts)),
    }


def validate_warmup_prefix(run: Path, pure_reference: Path, warmup_true_evals: int) -> dict:
    """Check every completed initialization update against the all-true trajectory.

    Exact objective-input equality across policies is also tested in the runtime
    contracts. These artifact checks independently verify states and incumbents.
    """
    logs = read_jsonl(run / "generation_logs.jsonl")
    reference = read_jsonl(pure_reference / "generation_logs.jsonl")
    count = warmup_true_evals // 10
    require(len(logs) >= count and len(reference) >= count, "Missing shared warm-up prefix")
    for generation in range(count):
        log, expected = logs[generation], reference[generation]
        require(log["num_true_evals"] == expected["num_true_evals"] == 10, "Warm-up population mismatch")
        require(log["surrogate_name"] is None, "Warm-up credited to a surrogate")
        require(log["incumbent_y_after"] == expected["incumbent_y_after"], "Warm-up incumbent prefix mismatch")
        require(
            log["metadata"]["optimizer_state_after"] == expected["metadata"]["optimizer_state_after"],
            "Warm-up optimizer-state prefix mismatch",
        )
    return {"generations_compared": count, "true_evaluations_compared": count * 10, "states_and_incumbents_equal": True}
