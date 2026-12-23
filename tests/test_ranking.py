from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from examples.run_coco_experiment import (
    COMMON_CONTROLS,
    build_bootstrap_state,
    build_experiment_config,
    build_surrogate_specs,
    build_trained_pfn_decision_model,
    common_control_metadata,
    parse_args,
)
from pfn_cmaes.controllers.dataset_generator import DatasetGenerationController
from pfn_cmaes.controllers.surrogate_bundle import SurrogateBundle
from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel, PFNStateFeaturizer
from pfn_cmaes.experiment import PFNSurrogateExperiment
from pfn_cmaes.history import EvaluationHistory
from pfn_cmaes.optimizers.cmaes import PyCMAOptimizerBackend
from pfn_cmaes.ranking import RANKING_METRICS, objective_ranks, ranking_distance
from pfn_cmaes.storage.jsonl import JSONLWriter
from pfn_cmaes.training.decision_model_trainer import (
    DecisionTrainingConfig,
    _is_valid_record,
    _record_to_training_sample,
    load_training_records,
    train_decision_model,
)
from pfn_cmaes.types import EvaluatedPopulation, SurrogatePopulation


@pytest.mark.parametrize("metric", RANKING_METRICS)
def test_ranking_metrics(metric):
    truth = np.arange(1, 7, dtype=float)
    assert ranking_distance(truth, truth, metric) == pytest.approx(0)
    reverse = ranking_distance(truth, truth[::-1], metric)
    assert 0 < reverse <= 1
    if metric != "ndcg":
        assert reverse == pytest.approx(1)
    assert ranking_distance([1], [1], metric) == 0
    assert ranking_distance([2, 2, 2], [1, 2, 3], metric) == 0
    tied = objective_ranks([8, 3, 3, 10])
    np.testing.assert_array_equal(tied, [3, 1.5, 1.5, 4])
    assert ranking_distance(tied, tied, metric) == pytest.approx(0)
    assert 0 < ranking_distance(truth, np.full(6, 3.5), metric) < 1
    pred = objective_ranks([2, 2, 0, 1, 5, 4])
    perm = [4, 2, 1, 5, 0, 3]
    assert ranking_distance(truth, pred, metric) == pytest.approx(ranking_distance(truth[perm], pred[perm], metric))
    for bad in [[1, 2], [1, 2, 3, 4, 5, np.nan], [0, 1, 2, 3, 4, 5]]:
        with pytest.raises(ValueError):
            ranking_distance(truth, bad, metric)


@pytest.mark.parametrize("metric", ["weighted_kendall", "ndcg"])
def test_top_errors_cost_more(metric):
    truth = np.arange(1, 7, dtype=float)
    top = truth.copy()
    top[:2] = top[:2][::-1]
    bottom = truth.copy()
    bottom[-2:] = bottom[-2:][::-1]
    assert ranking_distance(truth, top, metric) > ranking_distance(truth, bottom, metric)


@pytest.mark.parametrize("control", COMMON_CONTROLS)
def test_shared_control_and_unique_models(control):
    args = parse_args(
        [
            "--experiment_name",
            "test",
            "--prediction_target",
            "ranking",
            "--evolution_control",
            control,
            "--generate_dataset",
        ]
    )
    exp = PFNSurrogateExperiment(build_experiment_config(args))
    assert len(exp.bundles) == 5
    assert len({type(b.surrogate) for b in exp.bundles}) == 5
    assert len({id(b.evolution_control) for b in exp.bundles}) == 1
    assert len(build_surrogate_specs()) == 7
    bad = replace(exp.config.surrogate_specs[-1], evolution_control_kwargs={"unexpected": True})
    with pytest.raises((TypeError, ValueError)):
        PFNSurrogateExperiment(replace(exp.config, surrogate_specs=exp.config.surrogate_specs[:-1] + [bad]))


def make_record():
    specs = build_surrogate_specs("ranking")
    bundles = [SurrogateBundle.from_spec(s) for s in specs]
    history = EvaluationHistory()
    history.append(EvaluatedPopulation(x=np.array([[1.0, 2.0], [2.0, 1.0], [0.0, 0.0]]), y=np.array([5.0, 5.0, 0.0])))
    optimizer = PyCMAOptimizerBackend(np.zeros(2), 1.0, 6, 42, {"verbose": -9})
    candidates = optimizer.ask()
    calls = []

    def objective(x):
        calls.append(x.copy())
        return float(x @ x)

    def forbidden(*args, **kwargs):
        raise AssertionError("Ranking collection must not run evolution control or lookahead.")

    optimizer.clone = forbidden
    for bundle in bundles:
        bundle.evolution_control.select_and_evaluate = forbidden
    metadata = common_control_metadata(specs, "ranking")
    _, record, population = DatasetGenerationController("ranking", metadata).evaluate_all_bundles(
        bundles,
        optimizer,
        history,
        candidates,
        objective,
        {"run_id": "test", "function_id": 1, "instance_id": 1, "dimension": 2},
        1,
    )
    assert len(calls) == len(candidates)
    assert history.num_evaluations == 3
    np.testing.assert_array_equal(record.candidate_x, candidates)
    np.testing.assert_array_equal(record.true_ranks, objective_ranks(np.sum(candidates**2, axis=1)))
    np.testing.assert_array_equal(population.y, np.sort(record.true_y))
    assert record.surrogate_scores == {}
    for name, ranks in record.surrogate_ranks.items():
        np.testing.assert_array_equal(ranks, objective_ranks(record.surrogate_predictions[name]))
    return record, specs


def test_dataset_alignment_evaluations_and_no_target_leakage():
    record, specs = make_record()
    names = [s.name for s in specs]
    assert _is_valid_record(asdict(record), names, "ranking")
    assert not _is_valid_record(asdict(record), names, "improvement")
    config = DecisionTrainingConfig(prediction_target="ranking")
    featurizer = PFNStateFeaturizer(PFNDecisionConfig())
    first = _record_to_training_sample(
        asdict(record), surrogate_names=names, featurizer=featurizer, training_config=config
    )
    changed = asdict(record)
    changed["true_ranks"] = len(record.true_ranks) + 1 - record.true_ranks
    changed["true_y"] = -record.true_y
    changed["metadata"] = {"real_generation_best_y": -1e30}
    second = _record_to_training_sample(changed, surrogate_names=names, featurizer=featurizer, training_config=config)
    for a, b in zip(first[:-1], second[:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[-1], second[-1])


class ConstantBackbone(torch.nn.Module):
    def forward(self, **kwargs):
        return torch.tensor([[0.0005, 0.0, 1.0]])


def test_decision_selects_exact_minimum_and_legacy_maximum():
    state = build_bootstrap_state(2, 6, 42)
    names = ["a", "b", "c"]
    model = PFNDecisionModel(ConstantBackbone(), PFNDecisionConfig(prediction_target="ranking"))
    decision = model.score(state, names)
    assert decision.chosen_surrogate_name == "b"
    assert decision.metadata["predicted_distances"]["b"] == pytest.approx(0.5)
    assert decision.goodness["b"] == max(decision.goodness.values())
    legacy = PFNDecisionModel(ConstantBackbone(), PFNDecisionConfig()).score(state, names)
    assert legacy.chosen_surrogate_name == "c"


@pytest.mark.parametrize("metric", RANKING_METRICS)
def test_stream_train_reload_and_validation(tmp_path, metric):
    torch.set_num_threads(1)
    record, specs = make_record()
    names = [s.name for s in specs]
    ec = common_control_metadata(specs, "ranking")
    JSONLWriter(tmp_path / "f1_i1_d2_s42" / "dataset.jsonl").append(record)
    JSONLWriter(tmp_path / "f2_i1_d2_s42" / "dataset.jsonl").append(replace(record, function_id=2))
    selected = load_training_records(
        tmp_path, target_dimension=2, held_out_function_id=2, surrogate_names=names, prediction_target="ranking"
    )
    assert len(selected) == 1 and selected[0]["function_id"] == 1
    cfg = DecisionTrainingConfig(
        prediction_target="ranking",
        ranking_metric=metric,
        common_evolution_control=ec,
        epochs=1,
        batch_size=1,
        hidden_dim=16,
    )
    path = train_decision_model(
        experiment_root=tmp_path,
        target_dimension=2,
        held_out_function_id=2,
        surrogate_names=names,
        pfn_config=PFNDecisionConfig(),
        training_config=cfg,
    )
    assert path.name.endswith(f"_ranking_{metric}.pt")
    kwargs = dict(
        checkpoint_path=path,
        surrogate_names=names,
        prediction_target="ranking",
        ranking_metric=metric,
        common_evolution_control=ec,
    )
    model = build_trained_pfn_decision_model(**kwargs)
    decision = model.score(build_bootstrap_state(2, 6, 42), names)
    predicted = decision.metadata["predicted_distances"]
    assert decision.chosen_surrogate_name == min(predicted, key=predicted.get)
    assert all(0 <= d <= 1 for d in predicted.values())
    for overrides in [
        {"prediction_target": "improvement"},
        {"ranking_metric": "bad"},
        {"common_evolution_control": {}},
        {"surrogate_names": names[::-1]},
    ]:
        with pytest.raises(ValueError):
            build_trained_pfn_decision_model(**(kwargs | overrides))
    with pytest.raises(ValueError):
        PFNDecisionModel(config=PFNDecisionConfig(checkpoint_path=str(path)))
    direct = PFNDecisionModel(
        config=PFNDecisionConfig(checkpoint_path=str(path), prediction_target="ranking", ranking_metric=metric)
    )
    assert direct.score(build_bootstrap_state(2, 6, 42), names).chosen_surrogate_name in names
    with pytest.raises(ValueError, match="surrogate_names"):
        direct.score(build_bootstrap_state(2, 6, 42), names[::-1])
    with pytest.raises(ValueError, match="evolution control"):
        load_training_records(
            tmp_path,
            target_dimension=2,
            held_out_function_id=2,
            surrogate_names=names,
            prediction_target="ranking",
            common_evolution_control={},
        )


def test_reordered_surrogate_predictions_rejected():
    class Reordered:
        def predict(self, hx, hy, x):
            return SurrogatePopulation(x=x[::-1], y_pred=np.arange(len(x)))

    optimizer = PyCMAOptimizerBackend(np.zeros(2), 1.0, 6, 42, {"verbose": -9})
    with pytest.raises(ValueError, match="row order"):
        DatasetGenerationController("ranking").evaluate_all_bundles(
            [SurrogateBundle("bad", Reordered(), None)],
            optimizer,
            EvaluationHistory(),
            optimizer.ask(),
            lambda x: float(x @ x),
            {},
            0,
        )


def test_training_seed_controls_weights_independently_of_ambient_rng(tmp_path):
    torch.set_num_threads(1)
    record, specs = make_record()
    JSONLWriter(tmp_path / "f1_i1_d2_s42" / "dataset.jsonl").append(record)
    names = [spec.name for spec in specs]
    config = DecisionTrainingConfig(
        prediction_target="ranking",
        ranking_metric="kendall",
        common_evolution_control=common_control_metadata(specs, "ranking"),
        epochs=1,
        batch_size=1,
        hidden_dim=16,
        steps_per_epoch=1,
        seed=42,
        print_class_stats=False,
    )

    def train(seed, ambient_seed):
        torch.manual_seed(ambient_seed)
        path = train_decision_model(
            experiment_root=tmp_path,
            target_dimension=2,
            held_out_function_id=2,
            surrogate_names=names,
            pfn_config=PFNDecisionConfig(),
            training_config=replace(config, seed=seed),
        )
        return torch.load(path, weights_only=True)["model_state_dict"]

    first, repeated = train(42, 1000), train(42, 2000)
    assert all(torch.equal(first[key], repeated[key]) for key in first)
    changed = train(43, 1000)
    assert any(not torch.equal(first[key], changed[key]) for key in first)


def test_cached_samples_train_identical_weights(tmp_path):
    torch.set_num_threads(1)
    record, specs = make_record()
    writer = JSONLWriter(tmp_path / "f1_i1_d2_s42" / "dataset.jsonl")
    for generation in range(6):
        writer.append(replace(record, generation_index=generation + 1))
    names = [spec.name for spec in specs]
    config = DecisionTrainingConfig(
        prediction_target="ranking",
        ranking_metric="kendall",
        common_evolution_control=common_control_metadata(specs, "ranking"),
        epochs=3,
        batch_size=2,
        hidden_dim=16,
        shuffle_buffer_size=3,
        seed=42,
        print_class_stats=False,
    )

    def train(cache):
        path = train_decision_model(
            experiment_root=tmp_path,
            target_dimension=2,
            held_out_function_id=2,
            surrogate_names=names,
            pfn_config=PFNDecisionConfig(),
            training_config=replace(config, cache_samples=cache),
        )
        return torch.load(path, weights_only=True)["model_state_dict"]

    streamed, cached = train(False), train(True)
    assert all(torch.equal(streamed[key], cached[key]) for key in streamed)


def test_common_control_overrides_and_missing_checkpoint(tmp_path):
    args = parse_args(
        [
            "--experiment_name",
            "missing",
            "--output_dir",
            str(tmp_path),
            "--prediction_target",
            "ranking",
            "--evolution_control_kwargs",
            '{"fraction": 0.25}',
        ]
    )
    from examples.run_coco_experiment import specs_from_args

    specs = specs_from_args(args)
    assert all(s.evolution_control_kwargs == {"fraction": 0.25} for s in specs)
    with pytest.raises(FileNotFoundError, match="train_decision_model"):
        build_experiment_config(args)
    with pytest.raises(ValueError, match="fraction"):
        build_surrogate_specs("ranking", evolution_control_kwargs={"fraction": 0})


def test_legacy_records_without_target_metadata():
    record, specs = make_record()
    legacy = asdict(record)
    legacy.pop("prediction_target")
    names = [s.name for s in specs]
    legacy["surrogate_scores"] = {name: float(i) for i, name in enumerate(names)}
    assert _is_valid_record(legacy, names)
    assert not _is_valid_record(legacy, names, "ranking")
