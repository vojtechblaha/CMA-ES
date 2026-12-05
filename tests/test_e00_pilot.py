import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pfn_cmaes.ranking import objective_ranks
from scripts.local.e00_validation import (
    CONTROL,
    PORTFOLIO,
    validate_checkpoint,
    validate_dataset,
    validate_evaluation,
    validate_training_log,
)
from scripts.local.run_e00_pilot import Pilot, foundation_blockers


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def dataset_rows():
    rows, history_x, history_y = [], [], []
    for generation in range(20):
        x = np.arange(50).reshape(10, 5) + generation
        y = np.arange(10, dtype=float) + generation
        predictions = {name: (y + i).tolist() for i, name in enumerate(PORTFOLIO)}
        rows.append(
            {
                "generation_index": generation,
                "function_id": 1,
                "instance_id": 1,
                "dimension": 5,
                "prediction_target": "ranking",
                "metadata": {"common_evolution_control": CONTROL},
                "candidate_x": x.tolist(),
                "true_y": y.tolist(),
                "true_ranks": objective_ranks(y).tolist(),
                "surrogate_predictions": predictions,
                "surrogate_ranks": {name: objective_ranks(values).tolist() for name, values in predictions.items()},
                "history_x": list(history_x),
                "history_y": list(history_y),
                "incumbent_y": min(history_y) if history_y else float("inf"),
            }
        )
        history_x.extend(x.tolist())
        history_y.extend(y.tolist())
    return rows


def test_dataset_allows_initial_sentinel_and_checks_alignment(tmp_path):
    path = tmp_path / "dataset.jsonl"
    write_rows(path, dataset_rows())
    result = validate_dataset(path, 1)
    assert result["records"] == 20 and result["bytes_per_record"] > 0


@pytest.mark.parametrize("corruption", ["truth_rank", "prediction_rank", "history", "append"])
def test_corrupt_or_appended_datasets_are_rejected(tmp_path, corruption):
    rows = dataset_rows()
    if corruption == "truth_rank":
        rows[1]["true_ranks"].reverse()
    elif corruption == "prediction_rank":
        rows[1]["surrogate_ranks"][PORTFOLIO[0]].reverse()
    elif corruption == "history":
        rows[1]["history_y"][0] = 99999
    else:
        rows.append(rows[0])
    path = tmp_path / "dataset.jsonl"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        validate_dataset(path, 1)


def checkpoint():
    return {
        "held_out_function_id": 1,
        "training_seed": 42,
        "dimension": 5,
        "surrogate_names": list(PORTFOLIO),
        "prediction_target": "ranking",
        "ranking_metric": "kendall",
        "common_evolution_control": CONTROL,
        "training_mode": "ranking_mse",
        "model_state_dict": {"weight": torch.tensor([1.0])},
    }


@pytest.mark.parametrize(
    "key,value", [("held_out_function_id", 8), ("ranking_metric", "ndcg"), ("common_evolution_control", {})]
)
def test_incompatible_checkpoint_is_rejected(tmp_path, key, value):
    data = checkpoint()
    data[key] = value
    path = tmp_path / "model.pt"
    torch.save(data, path)
    with pytest.raises(ValueError, match=key):
        validate_checkpoint(path, 1, "kendall")


def test_nonfinite_checkpoint_is_rejected(tmp_path):
    data = checkpoint()
    data["model_state_dict"]["weight"][0] = float("nan")
    path = tmp_path / "model.pt"
    torch.save(data, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_checkpoint(path, 1, "kendall")


@pytest.mark.parametrize("loss", ["nan", "inf", "-inf"])
def test_nonfinite_training_loss_is_rejected(tmp_path, loss):
    path = tmp_path / "train.log"
    path.write_text(f"epoch=1/1 batches=1 loss={loss}\n")
    with pytest.raises(ValueError, match="finite training loss"):
        validate_training_log(path)


def evaluation_files(root, bad_choice=False, bad_summary=False):
    predictions = dict(zip(PORTFOLIO, [0.1, 0.2, 0.3, 0.4, 0.5], strict=True))
    logs = [
        {
            "generation_index": generation,
            "mode": "decision",
            "num_true_evals": 5,
            "surrogate_name": PORTFOLIO[1] if bad_choice else PORTFOLIO[0],
            "metadata": {
                "prediction_target": "ranking",
                "common_evolution_control": CONTROL,
                "decision_metadata": {"ranking_metric": "kendall", "predicted_distances": predictions},
            },
        }
        for generation in range(40)
    ]
    summary = {
        "function_id": 1,
        "instance_id": 1,
        "dimension": 5,
        "generations": 40,
        "true_evaluations": 201 if bad_summary else 200,
        "best_y": 1.0,
        "logs": logs,
    }
    write_rows(root / "generation_logs.jsonl", logs)
    write_rows(root / "run_summary.jsonl", [summary])


def test_evaluation_checks_exact_selection_and_budget(tmp_path):
    evaluation_files(tmp_path)
    assert validate_evaluation(tmp_path, 1, "kendall")["true_evaluations"] == 200
    evaluation_files(tmp_path, bad_choice=True)
    with pytest.raises(ValueError, match="argmin"):
        validate_evaluation(tmp_path, 1, "kendall")
    evaluation_files(tmp_path, bad_summary=True)
    with pytest.raises(ValueError, match="budget"):
        validate_evaluation(tmp_path, 1, "kendall")


def test_pilot_refuses_existing_outputs(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("original")
    with pytest.raises(FileExistsError):
        Pilot(tmp_path, "cpu", 10, tmp_path, False)
    assert marker.read_text() == "original"


def test_foundation_blockers_are_explicit(tmp_path):
    blockers = foundation_blockers(tmp_path, {}, (3, 10))
    assert any("Missing landscape project" in item for item in blockers)
    assert any("Python 3.11" in item for item in blockers)
    assert any("tabpfn" in item and "MISSING" in item for item in blockers)


def test_failed_subprocess_leaves_durable_report(tmp_path, monkeypatch):
    pilot = Pilot(tmp_path / "pilot", "cpu", 20, tmp_path, False)
    real_command = pilot.command

    def failing_command(*args):
        real_command("intentional_failure", [sys.executable, "-c", "raise SystemExit(7)"], "contracts")

    monkeypatch.setattr(pilot, "command", failing_command)
    assert pilot.run() == 1
    report = json.loads((pilot.output / "report.json").read_text())
    assert report["status"] == "failed" and report["full_study_ready"] is False
    assert report["commands"][0]["returncode"] == 7
    assert Path(report["commands"][0]["log"]).is_file()


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="Native memory probe supports Windows/Linux")
def test_memory_is_measured_in_executing_interpreter(tmp_path):
    pilot = Pilot(tmp_path / "pilot", "cpu", 60, tmp_path, False)
    pilot.command("memory_probe", [sys.executable, "-c", "buffer = bytearray(80 * 1024 * 1024)"], "contracts")
    record = pilot.report["commands"][0]
    # The Windows venv launcher is only a few MB; this must include the actual allocation.
    assert record["peak_rss_bytes"] > 80 * 1024 * 1024
    assert record["worker_pid"] is not None


def test_requested_foundation_blockers_cannot_report_success(tmp_path, monkeypatch):
    pilot = Pilot(tmp_path / "pilot", "cpu", 60, tmp_path, True)
    monkeypatch.setattr(pilot, "command", lambda *args: None)
    monkeypatch.setattr(pilot, "family", lambda *args: None)
    pilot.report["foundation"]["preflight_blockers"] = ["missing test prerequisite"]
    assert pilot.run() == 2
    assert pilot.report["requested_paths_status"] == "blocked"
    assert pilot.report["foundation"]["status"] == "blocked"
    assert pilot.report["full_study_ready"] is False


def test_timed_out_command_cannot_report_success(tmp_path):
    pilot = Pilot(tmp_path / "pilot", "cpu", 0.01, tmp_path, False)
    with pytest.raises(ValueError, match="timed out"):
        pilot.command("timeout", [sys.executable, "-c", "import time; time.sleep(60)"], "contracts")
    record = pilot.report["commands"][0]
    assert record["timed_out"] is True and record["status"] == "failed"
    assert record["returncode"] != 0
