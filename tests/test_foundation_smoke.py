"""Opt-in tests using actual TabPFNv3 and DeepELA weights, with no mocks."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pfn_cmaes.landscape_features import LandscapeFeatureExtractor
from pfn_cmaes.training.attention_trainer import AttentionPool


@pytest.mark.skipif(os.environ.get("RUN_FOUNDATION_SMOKE") != "1", reason="Requires pretrained model weights")
def test_readme_foundation_commands(tmp_path):
    root = Path(__file__).resolve().parents[1]
    section = (
        (root / "docs/pipelines.md")
        .read_text(encoding="utf-8")
        .split("<!-- foundation-smoke-commands:start -->", 1)[1]
        .split("<!-- foundation-smoke-commands:end -->", 1)[0]
    )
    commands = [shlex.split(line) for line in section.splitlines() if line.startswith("python examples/")]
    assert len(commands) == 9
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
        "TABPFN_NO_BROWSER": "1",
    }
    for i, command in enumerate(commands):
        command[:2] = [sys.executable, str(root / command[1])]
        command += ["--output_dir", str(tmp_path / "results")]
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240)
        (tmp_path / f"command_{i + 1:02}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
        if "--train_decision_model" in command:
            if "tabpfn_attention" in command:
                assert "saved encoder without auxiliary classifier" in result.stdout
                assert "loss=" in result.stdout
            else:
                assert "No offline training" in result.stdout
        if "--generate_dataset" not in command and "--train_decision_model" not in command:
            assert "context pool=3, excluded_function=2" in result.stdout

    for experiment, width in [("v3_ela_smoke", 55), ("v3_deepela_smoke", 24), ("v3_attention_smoke", 64)]:
        base = tmp_path / "results" / experiment
        if experiment == "v3_attention_smoke":
            checkpoint = torch.load(base / "models" / "attention_dim2_heldout_f2.pt", weights_only=True)
            assert checkpoint["training_function_ids"] == [1]
            assert checkpoint["training_samples"] == 2
            assert checkpoint["target"]["horizon_evaluations"] == 20
            assert checkpoint["target"]["classes"] == 4
            assert checkpoint["pool_config"]["out_dim"] == 64
            assert not any("classifier" in key for key in checkpoint["pool_state_dict"])
            torch.manual_seed(42)
            initial = AttentionPool(**checkpoint["pool_config"]).state_dict()
            assert not torch.equal(initial["query"], checkpoint["pool_state_dict"]["query"])
            encoder = LandscapeFeatureExtractor(
                "tabpfn_attention",
                project_dir=root / "landscape_analysis",
                attention_checkpoint=base / "models" / "attention_dim2_heldout_f2.pt",
            )
            bank_files = list((base / "attention_context").glob("*/f1_i1_d2_s42/dataset.jsonl"))
            assert len(bank_files) == 1
            encoded = [json.loads(line) for line in bank_files[0].read_text().splitlines()]
            assert len(encoded) == 3 and all(len(row["landscape_features"]) == 64 for row in encoded)
        else:
            assert not (base / "models").exists()
        records = [json.loads(line) for line in (base / "f1_i1_d2_s42" / "dataset.jsonl").read_text().splitlines()]
        assert len(records) == 13
        assert all(row["landscape_features"] is None for row in records[:10])
        for row in records[10:]:
            if experiment == "v3_attention_smoke":
                assert row["landscape_features"] is None
                with np.load(base / "f1_i1_d2_s42" / row["landscape_token_file"]) as stored:
                    assert stored["tokens"].shape == (100, 512)
                    actual = encoder.encode_tokens(stored["tokens"])
                saved = next(item for item in encoded if item["generation_index"] == row["generation_index"])
                np.testing.assert_allclose(actual, list(saved["landscape_features"].values()), rtol=1e-5, atol=1e-6)
            else:
                assert len(row["landscape_features"]) == width
            assert row["metadata"]["feature_history_count"] == 100
            assert row["metadata"]["feature_protocol"]["history_order"] == "true_evaluation_call_order"
            assert len(row["surrogate_ranks"]) == 5
        logs = [json.loads(line) for line in (base / "f2_i1_d2_s42" / "generation_logs.jsonl").read_text().splitlines()]
        assert len(logs) == 13
        assert all(row["metadata"]["decision_metadata"]["warmup"] for row in logs[:10])
        assert all(row["num_true_evals"] == 10 for row in logs[:10])
        for log in logs[10:]:
            decision = log["metadata"]["decision_metadata"]
            assert decision["model_type"] == "tabpfn_v3" and decision["context_count"] == 3
            assert {row["function_id"] for row in decision["context_records"]} == {1}
            predictions = decision["predicted_distances"]
            assert np.isfinite(list(predictions.values())).all()
            assert log["surrogate_name"] == min(predictions, key=predictions.get)
            assert log["num_true_evals"] == 5
    assert list((tmp_path / "exdata").rglob("*.info"))

    # Add real 3D data to the same attention experiment, then retrain for a 2D query.
    # This exercises cross-dimensional pooling, per-trajectory 10D horizons and
    # construction of the complete context bank through the actual CLI.
    additional = [list(command) for command in commands[-3:]]
    for option, value in [("--dimension", "3"), ("--max_generations", "15"), ("--max_true_evals", "150")]:
        additional[0][additional[0].index(option) + 1] = value
    for index, command in enumerate(additional, 10):
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240)
        (tmp_path / f"command_{index:02}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
    base = tmp_path / "results" / "v3_attention_smoke"
    checkpoint = torch.load(base / "models" / "attention_dim2_heldout_f2.pt", weights_only=True)
    assert checkpoint["training_dimensions"] == [2, 3]
    assert checkpoint["training_samples"] == 5
    assert checkpoint["target"]["horizon_evaluations_by_dimension"] == {"2": 20, "3": 30}
    logs = [json.loads(line) for line in (base / "f2_i1_d2_s42" / "generation_logs.jsonl").read_text().splitlines()]
    for log in logs[-3:]:
        decision = log["metadata"]["decision_metadata"]
        assert decision["context_count"] == 8
        assert {item["dimension"] for item in decision["context_records"]} == {2, 3}
        assert {item["function_id"] for item in decision["context_records"]} == {1}
