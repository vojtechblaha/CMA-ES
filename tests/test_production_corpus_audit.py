import json

import numpy as np
import pytest

from pfn_cmaes.ranking import MATCHED_UTILITY_PROTOCOL, objective_ranks
from scripts.local.audit_production_corpus import audit
from scripts.local.e00_validation import CONTROL, PORTFOLIO

GENERATIONS = 60  # 600 history rows, so the 512-row serialization cap applies


def rows_for(function, instance, variant):
    rows, history_x, history_y = [], [], []
    for generation in range(GENERATIONS):
        x = np.arange(50).reshape(10, 5) + generation + 1000 * instance
        y = np.arange(10, dtype=float) + generation
        predictions = {name: (y + i).tolist() for i, name in enumerate(PORTFOLIO)}
        metadata = {"common_evolution_control": CONTROL}
        row = {
            "generation_index": generation,
            "function_id": function,
            "instance_id": instance,
            "dimension": 5,
            "prediction_target": "ranking",
            "candidate_x": x.tolist(),
            "true_y": y.tolist(),
            "true_ranks": objective_ranks(y).tolist(),
            "surrogate_predictions": predictions,
            "surrogate_ranks": {name: objective_ranks(v).tolist() for name, v in predictions.items()},
            "history_x": history_x[-512:],
            "history_y": history_y[-512:],
            "metadata": metadata,
            "landscape_features": None,
            "landscape_token_file": None,
        }
        if variant == "matched":
            row["surrogate_scores"] = {name: 0.0 for name in PORTFOLIO}
            metadata["matched_improvement"] = {
                "protocol": MATCHED_UTILITY_PROTOCOL,
                "auxiliary_true_evaluations": 50 if generation else 0,
            }
        else:
            metadata["feature_protocol"] = {
                "name": variant,
                "window": 100,
                "history_order": "true_evaluation_call_order",
            }
            metadata["feature_history_count"] = min(100, generation * 10)
            if generation >= 10:
                row["landscape_features"] = {"a": 1.0, "b": None}
        rows.append(row)
        history_x = history_x + x.tolist()
        history_y = history_y + y.tolist()
    return rows


def write_corpus(root, variants=("matched", "ela"), functions=(1, 2), instances=(1, 2)):
    for variant in variants:
        for function in functions:
            attempt = root / variant / f"f{function}" / "attempt_1"
            for instance in instances:
                run = attempt / "artifacts" / "collect" / f"f{function}_i{instance}_d5_s42"
                run.mkdir(parents=True)
                rows = rows_for(function, instance, variant)
                (run / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                auxiliary = 50 * (GENERATIONS - 1) if variant == "matched" else 0
                summary = {"metadata": {"auxiliary_true_evaluations": auxiliary}}
                (run / "run_summary.jsonl").write_text(json.dumps(summary) + "\n")
            (attempt / "status.txt").write_text("exit_code=0\nstage=completed\n")
            (attempt / "source_commit.txt").write_text("abc\n")
            (attempt / "job.sh").write_text("#!/bin/bash\n")
            (attempt / "timings.tsv").write_text("instance\tseconds\n")


def run_audit(root, min_context=100):
    return audit(root, ("matched", "ela"), [1, 2], [1, 2], min_context)


def test_audit_accepts_consistent_corpus(tmp_path):
    write_corpus(tmp_path)
    manifest = run_audit(tmp_path)
    # 50 feature records per run, two instances from the one other function.
    assert manifest["folds"]["ela"] == {"1": 100, "2": 100}
    assert manifest["variants"]["matched"]["1"]["runs"]["1"]["auxiliary_true_evaluations"] == 2950


def test_audit_rejects_variant_trajectory_mismatch(tmp_path):
    write_corpus(tmp_path)
    path = tmp_path / "ela" / "f2" / "attempt_1" / "artifacts" / "collect" / "f2_i2_d5_s42" / "dataset.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["candidate_x"][0][0] += 1e-9
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="trajectory differs"):
        run_audit(tmp_path)


def test_audit_rejects_duplicate_attempt_and_small_folds(tmp_path):
    write_corpus(tmp_path)
    with pytest.raises(ValueError, match="folds below"):
        run_audit(tmp_path, min_context=101)
    (tmp_path / "ela" / "f1" / "attempt_2").mkdir()
    (tmp_path / "ela" / "f1" / "attempt_2" / "status.txt").write_text("exit_code=0\nstage=completed\n")
    with pytest.raises(ValueError, match="one completed attempt"):
        run_audit(tmp_path)
