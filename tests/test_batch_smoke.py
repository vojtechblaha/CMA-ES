"""Run the Windows wrapper through real two-function LOFO experiments."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    os.name != "nt" or os.environ.get("RUN_FOUNDATION_SMOKE") != "1",
    reason="Windows wrapper integration requires pretrained model weights",
)
@pytest.mark.parametrize("feature", [None, "ela", "deepela_medium_50d_r10", "tabpfn_attention"])
def test_batch_all_stages(tmp_path, feature):
    root = Path(__file__).resolve().parents[1]
    experiment = f"batch_audit_{feature or 'custom'}"
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "PYTHONUTF8": "1",
        "OUTPUT_DIR": str(tmp_path / "results with spaces"),
        "FUNCTION_START": "1",
        "FUNCTION_END": "2",
        "DIMENSION": "2",
        "INSTANCES_END": "1",
        "MAX_GENERATIONS": "13",
        "MAX_TRUE_EVALS": "130",
        "POP_SIZE": "10",
        "TRAIN_EPOCHS": "1",
        "TRAIN_HIDDEN_DIM": "16",
        "DEVICE": "cpu",
        "EVAL_EXTRA_ARGS": "--no_coco_postprocessing",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    command = ["cmd.exe", "/d", "/c", "pipelines.bat", "ranking", "kendall", "top_fraction", experiment]
    if feature:
        command += ["tabpfn_v3", feature]
    completed = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=300)
    (tmp_path / "batch.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    base = Path(env["OUTPUT_DIR"]) / experiment
    for function in (1, 2):
        rows = [
            json.loads(line)
            for line in (base / f"f{function}_i1_d2_s42" / "generation_logs.jsonl").read_text().splitlines()
        ]
        online = [row for row in rows if row["mode"] == "decision"]
        assert len(online) == 13
        for row in online[10:] if feature else online:
            decision = row["metadata"]["decision_metadata"]
            predictions = decision["predicted_distances"]
            assert row["surrogate_name"] == min(predictions, key=predictions.get)
            if feature:
                assert decision["excluded_function"] == function
                assert decision["context_count"] == 3
                assert {item["function_id"] for item in decision["context_records"]} == {3 - function}
