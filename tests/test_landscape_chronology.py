"""Regressions for the actual last-100-evaluations contract across pipeline stages."""

import json
from dataclasses import replace

import numpy as np
import pytest

from examples.run_coco_experiment import build_experiment_config, parse_args
from pfn_cmaes.config import SurrogateSpec
from pfn_cmaes.experiment import PFNSurrogateExperiment
from pfn_cmaes.stubs.decision_models import UniformDecisionModel
from pfn_cmaes.stubs.evolution_controls import EvaluateTopFraction
from pfn_cmaes.types import SurrogatePopulation


@pytest.mark.parametrize("generate", [True, False])
def test_window_is_chronological_before_current_generation(tmp_path, generate):
    calls, windows, histories = [], [], []

    def objective(x):
        # Reverse objective order makes legacy per-generation sorting observable.
        value = -float(len(calls) + 1)
        calls.append((x.copy(), value))
        return value

    class Extractor:
        last_tokens = None
        protocol = {"name": "chronology_test"}

        def extract(self, x, y):
            expected = calls[-100:]
            assert len(y) == min(100, len(calls))
            if expected:
                np.testing.assert_array_equal(x, [item[0] for item in expected])
                np.testing.assert_array_equal(y, [item[1] for item in expected])
            windows.append((len(calls), y.copy()))
            return {"last": float(y[-1])} if len(y) == 100 else None

    class Surrogate:
        def predict(self, history_x, history_y, query_x):
            histories.append(history_y.copy())
            return SurrogatePopulation(query_x, np.arange(len(query_x), dtype=float))

    args = parse_args([
        "--experiment_name", "chronology", "--output_dir", str(tmp_path),
        "--prediction_target", "ranking", "--generate_dataset", "--dimension", "2",
        "--pop_size", "7", "--max_generations", "18", "--max_true_evals", "200",
    ])
    config = build_experiment_config(args)
    config = replace(
        config,
        feature_extractor=Extractor(),
        dataset=replace(config.dataset, generate_dataset=generate),
        surrogate_specs=[
            SurrogateSpec("test", Surrogate, EvaluateTopFraction, evolution_control_kwargs={"fraction": 0.5})
        ],
        decision_model=UniformDecisionModel(),
    )
    result = PFNSurrogateExperiment(config).run(objective)
    assert result.generations == 18
    # At 105 evaluations the window starts inside a population of seven points.
    assert windows[15][0] == 105
    np.testing.assert_array_equal(windows[15][1], -np.arange(6, 106))
    expected_counts = [0] + list(np.cumsum([log.num_true_evals for log in result.logs[:-1]]))
    assert [count for count, _ in windows] == expected_counts
    assert result.true_evaluations == (126 if generate else 117)
    if not generate:
        assert all(log.num_true_evals == 4 for log in result.logs[15:])
    # The separate feature window has not changed the old surrogate history ordering.
    first_nonempty = next(history for history in histories if len(history))
    np.testing.assert_array_equal(first_nonempty[:7], -np.arange(7, 0, -1))
    if generate:
        path = next(tmp_path.glob("chronology/*/dataset.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [row["metadata"]["feature_history_count"] for row in rows] == [min(100, n) for n in expected_counts]
        assert rows[15]["landscape_features"] == {"last": -105.0}
