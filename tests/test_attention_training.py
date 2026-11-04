import json
from pathlib import Path

import numpy as np
import pytest

from pfn_cmaes.training.attention_trainer import (
    _target_helpers,
    collect_attention_training_samples,
    future_class,
)

PROJECT = Path(__file__).resolve().parents[1] / "landscape_analysis"


@pytest.mark.parametrize("relative,expected", [(1e-5, 0), (1e-3, 1), (0.05, 2), (0.2, 3)])
def test_four_classes_match_previous_project(relative, expected):
    robust_scale, thresholds = _target_helpers(PROJECT)
    from landscape_embeddings.data.future_improvement import future_improvement_targets

    observed = np.linspace(10.0, 20.0, 100)
    future = np.full(20, observed.min() - relative * robust_scale(observed))
    # Much better values after the 10D horizon must not affect this target.
    full = np.concatenate([observed, future, np.full(180, -1e6)])
    targets, _ = future_improvement_targets(full, prefix_evaluations=100, dimension=2)
    assert future_class(observed, future, robust_scale, thresholds) == expected
    assert targets["future_improvement_class_10d"] == expected


def test_censored_tails_run_boundaries_and_heldout_exclusion(tmp_path):
    robust_scale, thresholds = _target_helpers(PROJECT)
    protocol, control = {"name": "tabpfn_attention"}, {"class": "all"}
    folder = tmp_path / "f1_i1_d2_s42"
    folder.mkdir()
    records = []
    for _ in range(2):
        for generation in range(13):
            records.append(
                {
                    "dimension": 2,
                    "function_id": 1,
                    "generation_index": generation,
                    "prediction_target": "ranking",
                    "true_y": (np.arange(10) - generation).tolist(),
                    "metadata": {"feature_protocol": protocol, "common_evolution_control": control},
                    "landscape_token_file": f"tokens/{generation}.npz" if generation >= 10 else None,
                }
            )
    # This deliberately invalid held-out record must not be used even for targets/statistics.
    records.append({"dimension": 2, "function_id": 2, "true_y": None})
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(row) for row in records))
    samples = collect_attention_training_samples(tmp_path, 2, protocol, control, robust_scale, thresholds)
    assert len(samples) == 4
    assert [sample[3] for sample in samples] == [10, 11, 10, 11]
    assert all(sample[2] == 1 for sample in samples)

    # A missing generation cannot silently move the 10D future-evaluation horizon.
    broken = [row for row in records[:13] if row["generation_index"] != 11]
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(row) for row in broken))
    with pytest.raises(ValueError, match="missing generations"):
        collect_attention_training_samples(tmp_path, 2, protocol, control, robust_scale, thresholds)


def test_attention_uses_all_dimensions_with_each_trajectories_own_horizon(tmp_path):
    robust_scale, thresholds = _target_helpers(PROJECT)
    protocol, control = {"name": "tabpfn_attention"}, {"class": "all"}
    values = np.concatenate([np.linspace(10, 20, 100), np.full(40, 15.0)])
    values[124] = -100.0  # Outside the 2D horizon, inside the 3D horizon, at prefix=100.
    for dimension in (2, 3):
        folder = tmp_path / f"f1_i1_d{dimension}_s42"
        folder.mkdir()
        rows = [
            {
                "dimension": dimension,
                "function_id": 1,
                "generation_index": generation,
                "prediction_target": "ranking",
                "true_y": values[generation * 10 : (generation + 1) * 10].tolist(),
                "metadata": {"feature_protocol": protocol, "common_evolution_control": control},
                "landscape_token_file": f"tokens/{generation}.npz" if generation >= 10 else None,
            }
            for generation in range(14)
        ]
        (folder / "dataset.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    samples = collect_attention_training_samples(tmp_path, 2, protocol, control, robust_scale, thresholds)
    assert len(samples) == 5
    assert {s[4]: s[1] for s in samples if s[3] == 10} == {2: 0, 3: 3}
