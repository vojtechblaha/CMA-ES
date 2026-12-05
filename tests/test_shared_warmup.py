"""Shared initialization must be identical and consume the online true budget."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from examples.run_coco_experiment import FixedSurrogateDecisionModel, build_experiment_config, parse_args
from pfn_cmaes.config import DatasetConfig, ExperimentConfig, LoggingConfig, RunConfig, SurrogateSpec
from pfn_cmaes.controllers.decision_controller import DecisionController
from pfn_cmaes.decision.baseline_models import RoundRobinDecisionModel, UniformRandomDecisionModel
from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
from pfn_cmaes.experiment import PFNSurrogateExperiment
from pfn_cmaes.optimizers.cmaes import PyCMAOptimizerBackend
from pfn_cmaes.stubs.evolution_controls import EvaluateAll, EvaluateTopFraction
from pfn_cmaes.types import EvaluatedPopulation, SurrogatePopulation

NAMES = ["lq_linear", "lq_quadratic", "gp_matern", "rf", "svm_rank"]
OPTIMIZER = dict(x0=np.zeros(5), sigma0=2.0, population_size=10, seed=42, inopts={"verbose": -9})


def reference_prefix():
    optimizer = PyCMAOptimizerBackend(**OPTIMIZER)
    points = []
    for _ in range(10):
        x = optimizer.ask()
        points.extend(x.copy())
        population = EvaluatedPopulation(x, np.sum(x * x, axis=1)).sorted()
        optimizer.tell(population.x, population.y)
    return np.asarray(points)


def run_policy(tmp_path, model, *, budget=200, warmup=100, extractor=None, control=EvaluateTopFraction, population=10):
    points, decisions, predictions = [], [], []

    class DecisionSpy:
        def score(self, state, surrogate_names):
            assert len(points) >= max(warmup, 100 if extractor is not None else 0)
            decisions.append(state)
            return model.score(state, surrogate_names)

    class SurrogateSpy:
        def predict(self, history_x, history_y, x):
            assert len(points) >= warmup
            predictions.append(len(history_y))
            return SurrogatePopulation(x, np.sum(x * x, axis=1))

    config = ExperimentConfig(
        run=RunConfig("warmup", 42, 5, 1, 1, 40, budget, warmup_true_evals=warmup),
        optimizer_backend_cls=PyCMAOptimizerBackend,
        optimizer_kwargs=OPTIMIZER | {"population_size": population},
        surrogate_specs=[SurrogateSpec(name, SurrogateSpy, control) for name in NAMES],
        decision_model=DecisionSpy(),
        dataset=DatasetConfig(prediction_target="ranking"),
        logging=LoggingConfig(output_dir=tmp_path, save_jsonl_logs=False, save_dataset_jsonl=False),
        feature_extractor=extractor,
    )

    def objective(x):
        points.append(x.copy())
        return float(x @ x)

    summary = PFNSurrogateExperiment(config).run(objective)
    return summary, np.asarray(points), decisions, predictions


@pytest.mark.parametrize("policy", ["pfn", "random", "round_robin", "true_only", *NAMES])
def test_identical_prefix_then_budgeted_selection(tmp_path, monkeypatch, policy):
    expected = reference_prefix()
    updates = []
    original_update = DecisionController.update_statistics

    def update(controller, **kwargs):
        updates.append(kwargs["chosen_bundle_name"])
        original_update(controller, **kwargs)

    monkeypatch.setattr(DecisionController, "update_statistics", update)
    if policy == "pfn":

        def backbone(**kwargs):
            return torch.arange(5, dtype=torch.float32)[None, :]

        model = PFNDecisionModel(backbone, PFNDecisionConfig(prediction_target="ranking"))
    elif policy == "random":
        model = UniformRandomDecisionModel(1000)
    elif policy == "round_robin":
        model = RoundRobinDecisionModel()
    else:
        model = FixedSurrogateDecisionModel(NAMES[0] if policy == "true_only" else policy)
    summary, points, decisions, predictions = run_policy(
        tmp_path, model, control=EvaluateAll if policy == "true_only" else EvaluateTopFraction
    )
    np.testing.assert_array_equal(points[:100], expected)
    assert summary.true_evaluations == len(points) == 200
    assert all(log.surrogate_name is None and not log.decision_goodness for log in summary.logs[:10])
    assert all(log.num_true_evals == 10 and log.num_surrogate_evals == 0 for log in summary.logs[:10])
    assert all(log.metadata["decision_metadata"]["warmup"] for log in summary.logs[:10])
    assert len(updates) == len(decisions) == len(predictions) == (10 if policy == "true_only" else 20)
    assert len(decisions[0].evaluated_history_y) == predictions[0] == 100
    assert all(log.num_true_evals == (10 if policy == "true_only" else 5) for log in summary.logs[10:])
    assert summary.metadata["warmup"] == {
        "requested_true_evals": 100,
        "required_true_evals": 100,
        "actual_true_evals": 100,
    }


@pytest.mark.parametrize("budget,actual,choices", [(55, 50, 0), (100, 100, 0), (103, 100, 0), (105, 105, 1)])
def test_budget_ends_without_partial_population_or_overshoot(tmp_path, budget, actual, choices):
    summary, points, decisions, _ = run_policy(tmp_path, FixedSurrogateDecisionModel(NAMES[0]), budget=budget)
    assert summary.true_evaluations == len(points) == actual
    assert len(decisions) == choices
    assert summary.metadata["warmup"]["actual_true_evals"] == min(100, actual)


@pytest.mark.parametrize("budget,actual,choices", [(101, 98, 0), (102, 102, 1)])
def test_odd_population_reserves_rounded_up_top_fraction(tmp_path, budget, actual, choices):
    summary, points, decisions, _ = run_policy(
        tmp_path,
        FixedSurrogateDecisionModel(NAMES[0]),
        budget=budget,
        warmup=98,
        population=7,
    )
    assert summary.true_evaluations == len(points) == actual
    assert len(decisions) == choices
    if choices:
        assert summary.logs[-1].num_true_evals == 4


@pytest.mark.parametrize("warmup", [50, 100, 120])
def test_feature_path_waits_for_both_requirements(tmp_path, warmup):
    windows = []

    class Extractor:
        def extract(self, x, y):
            assert len(y) == 100
            windows.append((x.copy(), y.copy()))
            return {"mean": float(y.mean())}

    summary, points, decisions, _ = run_policy(
        tmp_path, FixedSurrogateDecisionModel(NAMES[0]), warmup=warmup, extractor=Extractor()
    )
    required = max(100, warmup)
    assert len(decisions[0].evaluated_history_y) == required
    np.testing.assert_array_equal(windows[0][0], points[required - 100 : required])
    np.testing.assert_array_equal(windows[0][1], [float(x @ x) for x in points[required - 100 : required]])
    assert decisions[0].metadata["landscape_features"] == {"mean": windows[0][1].mean()}
    assert summary.metadata["warmup"]["actual_true_evals"] == required


def test_invalid_warmup_fails_before_objective_calls(tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        run_policy(tmp_path, FixedSurrogateDecisionModel(NAMES[0]), warmup=-10)
    with pytest.raises(ValueError, match="multiple"):
        run_policy(tmp_path, FixedSurrogateDecisionModel(NAMES[0]), warmup=101)


def test_cli_default_and_explicit_warmup(tmp_path):
    argv = [
        "--experiment_name",
        "cli",
        "--output_dir",
        str(tmp_path),
        "--prediction_target",
        "ranking",
        "--generate_dataset",
    ]
    assert build_experiment_config(parse_args(argv)).run.warmup_true_evals == 0
    assert build_experiment_config(parse_args([*argv, "--warmup_true_evals", "100"])).run.warmup_true_evals == 100
    for value in ("-1", "101"):
        with pytest.raises(SystemExit):
            parse_args([*argv, "--warmup_true_evals", value])


def test_collection_is_unchanged_by_warmup(tmp_path):
    args = parse_args(
        [
            "--experiment_name",
            "collection",
            "--output_dir",
            str(tmp_path),
            "--prediction_target",
            "ranking",
            "--generate_dataset",
            "--dimension",
            "2",
            "--pop_size",
            "10",
            "--seed",
            "42",
            "--max_generations",
            "3",
            "--max_true_evals",
            "30",
        ]
    )
    config = build_experiment_config(args)
    old = PFNSurrogateExperiment(config).run(lambda x: float(x @ x))
    new = PFNSurrogateExperiment(replace(config, run=replace(config.run, warmup_true_evals=100))).run(
        lambda x: float(x @ x)
    )
    assert old.true_evaluations == new.true_evaluations == 30
    assert [log.dataset_scores for log in old.logs] == [log.dataset_scores for log in new.logs]
    for before, after in zip(old.logs, new.logs, strict=True):
        np.testing.assert_array_equal(
            before.metadata["optimizer_state_after"]["mean"], after.metadata["optimizer_state_after"]["mean"]
        )
