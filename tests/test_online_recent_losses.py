"""Online recent-loss inputs must equal the ones the selector was trained on."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from examples.run_coco_experiment import FixedSurrogateDecisionModel, build_experiment_config, parse_args
from pfn_cmaes.decision.baseline_models import GreedyRecentDecisionModel
from pfn_cmaes.decision.pfn_model import PFNDecisionConfig, PFNDecisionModel
from pfn_cmaes.decision.recent_accuracy import RECENT_WINDOWS, RecentLosses
from pfn_cmaes.experiment import PFNSurrogateExperiment
from pfn_cmaes.ranking import objective_ranks, ranking_distance
from pfn_cmaes.training.decision_model_trainer import (
    DecisionTrainingConfig,
    _iter_valid_training_records,
    _record_to_training_sample,
)
from scripts.local.analyze_greedy_baseline import greedy_run

NAMES = ["lq_linear", "lq_quadratic", "gp_matern", "rf", "svm_rank"]


def objective(x):
    # The offset hides small differences in float32.
    return float(1000 + np.sum(np.arange(1, 6) * (x - 0.3) ** 2))


def make_config(tmp_path, *extra, budget):
    argv = ["--experiment_name", "run", "--output_dir", str(tmp_path), "--prediction_target", "ranking"]
    argv += ["--evolution_control", "top_fraction", "--function_id", "1", "--dimension", "5", "--seed", "42"]
    argv += ["--pop_size", "10", "--max_generations", "40", "--max_true_evals", str(budget)]
    return build_experiment_config(parse_args([*argv, *extra]))


class Selector:
    """Real featurizer, scripted choices."""

    def __init__(self, metric, choices):
        self.choices, self.inputs, self.states = choices, [], []
        config = PFNDecisionConfig(
            max_history=128,
            prediction_target="ranking",
            ranking_metric=metric,
            scale_inputs=True,
            recent_losses=True,
        )
        self.model = PFNDecisionModel(self.backbone, config)
        self.recent_loss_metric = self.model.recent_loss_metric

    def backbone(self, **inputs):
        self.inputs.append(
            {k: v[0].numpy() for k, v in inputs.items() if k in ("context_x", "context_y", "candidate_x")}
        )
        scores = torch.ones(1, 5)
        scores[0, self.choices[(len(self.inputs) - 1) % len(self.choices)]] = 0
        return scores

    def score(self, state, surrogate_names):
        self.states.append(state)
        return self.model.score(state, surrogate_names)


class KeepRandomState:
    """The collector lets SVR shift later samples; undo that so both runs reach the same state."""

    def __init__(self, surrogate):
        self.surrogate = surrogate

    def predict(self, *args):
        state = np.random.get_state()
        try:
            return self.surrogate.predict(*args)
        finally:
            np.random.set_state(state)


def run_online(tmp_path, selector, budget):
    config = make_config(tmp_path, "--fixed_surrogate", "rf", "--warmup_true_evals", "100", budget=budget)
    return PFNSurrogateExperiment(replace(config, decision_model=selector)).run(objective)


@pytest.mark.parametrize("metric", ["kendall", "ndcg"])
def test_first_decision_gets_exactly_the_training_inputs(tmp_path, metric):
    collection = make_config(tmp_path / "corpus", "--generate_dataset", budget=110)
    experiment = PFNSurrogateExperiment(collection)
    svm = next(b for b in experiment.bundles if b.name == "svm_rank")
    svm.surrogate = KeepRandomState(svm.surrogate)
    experiment.run(objective)
    selector = Selector(metric, choices=[2])
    run_online(tmp_path / "online", selector, budget=105)
    records = list(
        _iter_valid_training_records(
            experiment_root=tmp_path / "corpus" / "run",
            target_dimension=5,
            held_out_function_id=2,
            surrogate_names=NAMES,
            prediction_target="ranking",
            recent_loss_metric=metric,
        )
    )
    assert records[-1]["generation_index"] == 10 and len(selector.inputs) == 1
    sample = _record_to_training_sample(
        records[-1],
        surrogate_names=NAMES,
        featurizer=selector.model.featurizer,
        training_config=DecisionTrainingConfig(prediction_target="ranking", ranking_metric=metric),
    )
    for name, expected in zip(("context_x", "context_y", "candidate_x"), sample, strict=False):
        np.testing.assert_array_equal(selector.inputs[0][name], np.asarray(expected), err_msg=name)


def test_later_losses_use_only_points_the_run_evaluated(tmp_path):
    selector = Selector("kendall", choices=[2, 3, 0])
    summary = run_online(tmp_path, selector, budget=130)
    assert summary.true_evaluations == 130 and len(selector.states) == 6
    surrogates = [
        b.surrogate for b in PFNSurrogateExperiment(make_config(tmp_path, "--fixed_surrogate", "rf", budget=1)).bundles
    ]
    for before, after in zip(selector.states, selector.states[1:], strict=False):
        n = len(before.evaluated_history_y)
        x, y = after.evaluated_history_x[n:], after.evaluated_history_y[n:]
        assert len(y) == 5
        rows = [int(np.flatnonzero((before.candidate_x == point).all(axis=1))[0]) for point in x]
        losses = []
        for surrogate in surrogates:
            if hasattr(surrogate, "set_optimizer_state"):
                surrogate.set_optimizer_state(before.optimizer_state)
            predicted = surrogate.predict(before.evaluated_history_x, before.evaluated_history_y, before.candidate_x)
            losses.append(ranking_distance(objective_ranks(y), objective_ranks(predicted.y_pred[rows]), "kendall"))
        seen = after.metadata["recent_losses"].reshape(len(RECENT_WINDOWS), 5)
        np.testing.assert_allclose(seen[0], losses, atol=1e-12)


@pytest.mark.parametrize("index", [2, 4])  # svm_rank draws from the global generator when fitted
def test_tracking_does_not_change_the_search(tmp_path, index):
    tracked = run_online(tmp_path / "a", Selector("kendall", choices=[index]), budget=130)
    plain = run_online(tmp_path / "b", FixedSurrogateDecisionModel(NAMES[index]), budget=130)
    assert tracked.best_y == plain.best_y
    for a, b in zip(tracked.logs, plain.logs, strict=True):
        assert a.surrogate_name == b.surrogate_name
        np.testing.assert_array_equal(
            a.metadata["optimizer_state_after"]["mean"], b.metadata["optimizer_state_after"]["mean"]
        )


class Recorder:
    """Keeps what every surrogate predicted, in the format of a corpus record."""

    def __init__(self, name, surrogate, rows):
        self.name, self.surrogate, self.rows = name, surrogate, rows

    def predict(self, history_x, history_y, query_x):
        population = self.surrogate.predict(history_x, history_y, query_x)
        if self.name == NAMES[0]:
            truth = np.asarray([objective(x) for x in query_x])
            row = {"run_id": "r", "generation_index": len(self.rows), "true_y": truth}
            row |= {"true_ranks": objective_ranks(truth), "surrogate_predictions": {}, "surrogate_ranks": {}}
            self.rows.append(row)
        self.rows[-1]["surrogate_predictions"][self.name] = population.y_pred
        self.rows[-1]["surrogate_ranks"][self.name] = objective_ranks(population.y_pred)
        return population


@pytest.mark.parametrize("metric,window", [("kendall", 1), ("ndcg", 50)])
def test_online_greedy_chooses_like_the_offline_baseline(tmp_path, metric, window):
    options = ["--selection_policy", "greedy", "--greedy_window", str(window), "--ranking_metric", metric]
    experiment = PFNSurrogateExperiment(make_config(tmp_path, *options, "--warmup_true_evals", "100", budget=140))
    rows = []
    for bundle in experiment.bundles:
        bundle.surrogate = Recorder(bundle.name, bundle.surrogate, rows)
    logs = experiment.run(objective).logs[10:]
    assert len(logs) == 8 and len(rows) == 18
    expected = [chosen for chosen, _ in greedy_run(rows, metric, window, 10)]
    actual = [
        ranking_distance(row["true_ranks"], row["surrogate_ranks"][log.surrogate_name], metric)
        for row, log in zip(rows[10:], logs, strict=True)
    ]
    assert actual == expected
    assert logs[0].metadata["decision_metadata"]["window"] == window


def test_greedy_switches_after_the_window_turns():
    model = GreedyRecentDecisionModel("kendall", 3)
    recent = RecentLosses("r", NAMES, model.recent_loss_metric, windows=model.recent_loss_windows)
    y, chosen = np.arange(5.0), []
    for good in (0, 0, 0, 3, 3, 3):
        recent.observe(y, [y if i == good else y[::-1] for i in range(5)])
        state = type("State", (), {"metadata": {"recent_losses": recent.features()}})
        chosen.append(model.score(state, NAMES).metadata["selected_index"])
    assert chosen == [0, 0, 0, 0, 3, 3]


def test_greedy_options_are_checked(tmp_path):
    greedy = ["--selection_policy", "greedy"]
    for extra in (greedy, ["--greedy_window", "5"], [*greedy, "--greedy_window", "5"]):  # last one lacks a warm-up
        with pytest.raises(SystemExit):
            make_config(tmp_path, *extra, budget=200)
