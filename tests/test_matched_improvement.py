import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from examples.run_coco_experiment import (
    build_bootstrap_state,
    build_experiment_config,
    build_surrogate_specs,
    build_trained_pfn_decision_model,
    parse_args,
)
from pfn_cmaes.config import SurrogateSpec
from pfn_cmaes.controllers.dataset_generator import DatasetGenerationController
from pfn_cmaes.controllers.surrogate_bundle import SurrogateBundle
from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
from pfn_cmaes.experiment import PFNSurrogateExperiment
from pfn_cmaes.optimizers.cmaes import PyCMAOptimizerBackend
from pfn_cmaes.ranking import MATCHED_CONTROL, MATCHED_UTILITY_PROTOCOL, checkpoint_filename, improvement_losses
from pfn_cmaes.storage.jsonl import JSONLWriter
from pfn_cmaes.stubs.evolution_controls import EvaluateTopFraction
from pfn_cmaes.training.decision_model_trainer import (
    DecisionTrainingConfig,
    _build_targets,
    _is_valid_record,
    load_training_records,
    train_decision_model,
)
from pfn_cmaes.types import SurrogatePopulation


def collect(root, joint, *, generations=12):
    class Surrogate:
        def predict(self, hx, hy, x):
            np.random.random()  # Deliberately consume the trajectory's ambient RNG.
            return SurrogatePopulation(x, np.sum(x * x, axis=1))

    class Extractor:
        protocol = {"name": "test"}
        last_tokens = None

        def __init__(self):
            self.windows = []

        def extract(self, x, y):
            self.windows.append((x.copy(), y.copy()))
            return {"mean": float(y.mean())} if len(y) == 100 else None

    argv = [
        "--experiment_name",
        "joint",
        "--output_dir",
        str(root),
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
        str(generations),
        "--max_true_evals",
        str(generations * 10),
    ]
    if joint:
        argv.append("--collect_improvement_labels")
    config = build_experiment_config(parse_args(argv))
    extractor = Extractor()
    specs = [
        SurrogateSpec(f"model_{i}", Surrogate, EvaluateTopFraction, evolution_control_kwargs={"fraction": 0.5})
        for i in range(5)
    ]
    config = replace(config, surrogate_specs=specs, feature_extractor=extractor)
    calls = []

    def objective(x):
        calls.append(x.copy())
        return float(x @ x)

    summary = PFNSurrogateExperiment(config).run(objective)
    path = root / "joint/f1_i1_d2_s42/dataset.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return rows, summary, calls, extractor.windows, np.random.get_state()


def test_joint_labels_preserve_trajectory_rng_and_feature_history(tmp_path):
    ordinary, base, _, old_windows, old_rng = collect(tmp_path / "ordinary", False)
    joint, summary, calls, windows, rng = collect(tmp_path / "matched", True)
    keys = [
        "candidate_x",
        "true_y",
        "true_ranks",
        "surrogate_ranks",
        "history_x",
        "history_y",
        "optimizer_state",
        "landscape_features",
    ]
    for before, after in zip(ordinary, joint, strict=True):
        assert {k: before[k] for k in keys} == {k: after[k] for k in keys}
    for old, new in zip(old_windows, windows, strict=True):
        np.testing.assert_array_equal(old[0], new[0])
        np.testing.assert_array_equal(old[1], new[1])
    np.testing.assert_array_equal(old_rng[1], rng[1])
    assert old_rng[2:] == rng[2:]
    assert base.true_evaluations == summary.true_evaluations == 120
    assert summary.metadata["auxiliary_true_evaluations"] == 550
    assert len(calls) == 120 + 550
    for action in range(1, 5):
        np.testing.assert_array_equal(calls[20:30], calls[20 + action * 10 : 30 + action * 10])
    assert not joint[0]["metadata"]["matched_improvement"]["eligible"]
    assert all(row["metadata"]["matched_improvement"]["auxiliary_true_evaluations"] == 50 for row in joint[1:])
    # Identical surrogates must have equal utilities under common random numbers.
    assert all(len(set(row["surrogate_scores"].values())) == 1 for row in joint)


@pytest.mark.parametrize("values,expected", [([0, 4, 2], [1, 0, 0.5]), ([0, 0], [0, 0]), ([5, 5], [0, 0])])
def test_state_relative_utility_losses(values, expected):
    np.testing.assert_array_equal(improvement_losses(values), expected)


@pytest.mark.parametrize("values", [[], [np.nan, 0], [np.inf, 0], [-1, 0]])
def test_invalid_utility_rejected(values):
    with pytest.raises(ValueError):
        improvement_losses(values)


@pytest.mark.parametrize("fail", [False, True])
def test_counterfactual_utility_formula_and_rng_restoration_on_error(fail):
    optimizer = PyCMAOptimizerBackend(np.zeros(2), 1.0, 10, 42, {"verbose": -9})
    candidates = optimizer.ask()
    truth = np.sum(candidates * candidates, axis=1)
    population = SurrogatePopulation(candidates, truth)
    state = np.random.get_state()
    control = EvaluateTopFraction()
    current = control.select_and_evaluate(population, lambda x: float(x @ x))
    manual = optimizer.clone()
    manual.tell(current.merged_ranking.x, current.merged_ranking.y)
    expected_points = manual.ask()
    expected = max(100.0 - min(float(x @ x) for x in expected_points), 0.0) / 5
    np.random.set_state(state)
    bundles = [SurrogateBundle(name, object(), EvaluateTopFraction()) for name in ("a", "b")]
    calls = []

    def objective(x):
        if fail:
            raise RuntimeError("intentional objective failure")
        calls.append(x.copy())
        return float(x @ x)

    def compute():
        return DatasetGenerationController._matched_utilities(
            bundles, optimizer, {"a": population, "b": population}, candidates, truth, 100.0, objective
        )

    if fail:
        with pytest.raises(RuntimeError, match="intentional"):
            compute()
    else:
        scores, metadata = compute()
        assert scores == {"a": expected, "b": expected}
        assert metadata["matched_improvement"]["auxiliary_true_evaluations"] == 20
        np.testing.assert_array_equal(calls[:10], expected_points)
        np.testing.assert_array_equal(calls[10:], expected_points)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


@pytest.mark.parametrize("target", ["improvement_bce", "improvement_mse"])
def test_joint_fold_training_checkpoint_and_online_selection(tmp_path, target):
    torch.set_num_threads(1)
    rows, _, _, _, _ = collect(tmp_path / "source", True, generations=3)
    names = list(rows[1]["surrogate_scores"])
    corpus = tmp_path / "corpus"
    for function in (1, 8):
        for row in rows:
            row = dict(row, function_id=function, run_id=f"f{function}_i1_d2_s42")
            JSONLWriter(corpus / f"f{function}_i1_d2_s42/dataset.jsonl").append(row)
    identity_sets = []
    for formulation in ("ranking", "improvement_bce", "improvement_mse"):
        eligible = load_training_records(
            corpus,
            target_dimension=2,
            held_out_function_id=8,
            surrogate_names=names,
            prediction_target=formulation,
            common_evolution_control=MATCHED_CONTROL,
        )
        identity_sets.append([(r["run_id"], r["generation_index"]) for r in eligible])
    assert identity_sets[0] == identity_sets[1] == identity_sets[2] == [("f1_i1_d2_s42", 1), ("f1_i1_d2_s42", 2)]
    path = train_decision_model(
        experiment_root=corpus,
        target_dimension=2,
        held_out_function_id=8,
        surrogate_names=names,
        pfn_config=PFNDecisionConfig(),
        training_config=DecisionTrainingConfig(
            prediction_target=target,
            common_evolution_control=MATCHED_CONTROL,
            epochs=1,
            batch_size=2,
            hidden_dim=16,
            steps_per_epoch=1,
            seed=42,
            print_class_stats=False,
        ),
    )
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["prediction_target"] == target
    assert checkpoint["target_construction"]["utility_protocol"] == MATCHED_UTILITY_PROTOCOL
    assert checkpoint["target_construction"]["all_equal_target"] == (0.0 if target == "improvement_mse" else 1.0)
    model = build_trained_pfn_decision_model(
        checkpoint_path=path, surrogate_names=names, prediction_target=target, common_evolution_control=MATCHED_CONTROL
    )
    decision = model.score(build_bootstrap_state(2, 10, 42), names)
    assert decision.chosen_surrogate_name in names
    if target == "improvement_mse":
        losses = decision.metadata["predicted_utility_losses"]
        assert decision.chosen_surrogate_name == min(losses, key=losses.get)
    checkpoint["common_evolution_control"] = {}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="control"):
        PFNDecisionModel(config=PFNDecisionConfig(checkpoint_path=str(path), prediction_target=target))


def test_missing_joint_metadata_and_bad_scores_rejected(tmp_path):
    rows, *_ = collect(tmp_path / "source", True, generations=2)
    row = rows[1]
    names = list(row["surrogate_scores"])
    assert _is_valid_record(row, names, "improvement_mse")
    corrupted = json.loads(json.dumps(row))
    corrupted["metadata"].pop("matched_improvement")
    assert not _is_valid_record(corrupted, names, "improvement_mse")
    corrupted = json.loads(json.dumps(row))
    corrupted["surrogate_scores"][names[0]] = float("nan")
    assert not _is_valid_record(corrupted, names, "improvement_bce")
    JSONLWriter(tmp_path / "bad/f1_i1_d2_s42/dataset.jsonl").append(corrupted)
    with pytest.raises(ValueError, match="matched utility"):
        load_training_records(
            tmp_path / "bad",
            target_dimension=2,
            held_out_function_id=8,
            surrogate_names=names,
            prediction_target="improvement_bce",
            common_evolution_control=MATCHED_CONTROL,
        )
    losses = _build_targets(row, names, DecisionTrainingConfig(prediction_target="improvement_mse"))
    np.testing.assert_array_equal(losses, np.zeros(5))


def test_distinct_modes_keep_legacy_defaults_and_require_real_checkpoints(tmp_path):
    assert len(build_surrogate_specs()) == 7
    paths = [
        checkpoint_filename(5, 1, target) for target in ("improvement", "ranking", "improvement_bce", "improvement_mse")
    ]
    assert len(set(paths)) == 4
    for target in ("improvement_bce", "improvement_mse"):
        assert len(build_surrogate_specs(target)) == 5
        with pytest.raises(ValueError, match="0.5"):
            build_surrogate_specs(target, "top_fraction", {"fraction": 0.3})
        with pytest.raises(FileNotFoundError):
            build_experiment_config(
                parse_args(
                    ["--experiment_name", "absent", "--output_dir", str(tmp_path), "--prediction_target", target]
                )
            )
    with pytest.raises(SystemExit):
        parse_args(["--experiment_name", "bad", "--collect_improvement_labels"])
