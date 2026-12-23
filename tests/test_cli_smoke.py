"""Run the exact pipeline arguments from docs/pipelines.md at trivial scale in isolated outputs."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from pfn_cmaes.ranking import RANKING_METRICS, objective_ranks


def test_readme_pipeline_commands(tmp_path):
    root = Path(__file__).resolve().parents[1]
    section = (
        (root / "docs/pipelines.md")
        .read_text(encoding="utf-8")
        .split("<!-- pipeline-smoke-commands:start -->", 1)[1]
        .split("<!-- pipeline-smoke-commands:end -->", 1)[0]
    )
    commands = [shlex.split(line) for line in section.splitlines() if line.startswith("python examples/")]
    assert len(commands) == 10
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    for index, command in enumerate(commands):
        # Only relocate source and artifacts; preserve all documented algorithm arguments.
        command[:2] = [sys.executable, str(root / command[1])]
        command += ["--output_dir", str(tmp_path / "results")]
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        (tmp_path / f"command_{index + 1:02}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
        if "--train_decision_model" in command:
            assert "loss=" in result.stdout and "loss=nan" not in result.stdout.lower()
        elif "--generate_dataset" not in command:
            assert "loading trained checkpoint" in result.stdout

    base = tmp_path / "results" / "ranking_smoke"
    records = [json.loads(line) for line in (base / "f1_i1_d2_s42" / "dataset.jsonl").read_text().splitlines()]
    assert len(records) == 4
    for record in records:
        assert record["prediction_target"] == "ranking"
        assert len(record["surrogate_ranks"]) == 5
        np.testing.assert_array_equal(record["true_ranks"], objective_ranks(record["true_y"]))
        for name, ranks in record["surrogate_ranks"].items():
            np.testing.assert_array_equal(ranks, objective_ranks(record["surrogate_predictions"][name]))

    logs = [json.loads(line) for line in (base / "f2_i1_d2_s42" / "generation_logs.jsonl").read_text().splitlines()]
    assert len(logs) == 12
    assert {log["metadata"]["decision_metadata"]["ranking_metric"] for log in logs} == set(RANKING_METRICS)
    for log in logs:
        distances = log["metadata"]["decision_metadata"]["predicted_distances"]
        assert log["surrogate_name"] == min(distances, key=distances.get)
        assert log["num_true_evals"] == 3
        assert np.isfinite(list(distances.values())).all()
    assert len(list((base / "models").glob("*.pt"))) == 3
    assert (tmp_path / "exdata").is_dir()
    assert list((tmp_path / "exdata").rglob("*.info"))
    legacy = tmp_path / "results" / "improvement_smoke"
    assert (legacy / "models" / "decision_model_dim2_heldout_f2.pt").is_file()
