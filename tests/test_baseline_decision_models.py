from __future__ import annotations

import numpy as np
import pytest

from pfn_cmaes.controllers.decision_controller import DecisionController
from pfn_cmaes.controllers.surrogate_bundle import SurrogateBundle
from pfn_cmaes.decision.baseline_models import (
    RoundRobinDecisionModel,
    UniformRandomDecisionModel,
)
from pfn_cmaes.history import EvaluationHistory
from pfn_cmaes.interfaces import DecisionModel
from pfn_cmaes.types import GenerationState, SurrogateDecision

SURROGATES = [f"policy_{index}" for index in range(7)]


def make_state(*, function_id: int = 1, instance_id: int = 1, generation: int = 0) -> GenerationState:
    return GenerationState(
        generation_index=generation,
        evaluated_history_x=np.empty((0, 5), dtype=np.float32),
        evaluated_history_y=np.empty((0,), dtype=np.float32),
        candidate_x=np.zeros((10, 5), dtype=np.float32),
        incumbent_x=np.zeros(5, dtype=np.float32),
        incumbent_y=0.0,
        optimizer_state={},
        metadata={"function_id": function_id, "instance_id": instance_id},
    )


def test_uniform_random_is_reproducible_and_keyed_by_run() -> None:
    model = UniformRandomDecisionModel(selector_seed=123)
    states = [make_state(function_id=2, instance_id=3, generation=g) for g in range(30)]

    first = [model.score(state, SURROGATES).chosen_surrogate_name for state in states]
    second = [model.score(state, SURROGATES).chosen_surrogate_name for state in reversed(states)]

    assert first == list(reversed(second))
    assert len(set(first)) > 1


def test_uniform_random_uses_equal_goodness_scores() -> None:
    decision = UniformRandomDecisionModel(selector_seed=9).score(make_state(), SURROGATES)
    assert all(value == pytest.approx(1.0 / 7.0) for value in decision.goodness.values())


def test_round_robin_visits_every_policy_once_per_cycle() -> None:
    model = RoundRobinDecisionModel(start_offset=0)
    chosen = [
        model.score(make_state(function_id=1, instance_id=1, generation=g), SURROGATES).chosen_surrogate_name
        for g in range(7)
    ]
    assert chosen == SURROGATES


def test_round_robin_balances_starting_action_across_instances() -> None:
    model = RoundRobinDecisionModel(start_offset=0)
    chosen = [
        model.score(make_state(function_id=1, instance_id=i, generation=0), SURROGATES).chosen_surrogate_name
        for i in range(1, 8)
    ]
    assert chosen == SURROGATES


class CapturingDecisionModel(DecisionModel):
    def __init__(self) -> None:
        self.metadata: dict = {}

    def score(self, state: GenerationState, surrogate_names: list[str]) -> SurrogateDecision:
        self.metadata = state.metadata
        return SurrogateDecision(
            goodness={surrogate_names[0]: 1.0},
            chosen_surrogate_name=surrogate_names[0],
        )


def test_controller_exposes_stable_run_coordinates() -> None:
    model = CapturingDecisionModel()
    controller = DecisionController(decision_model=model)
    bundles = [SurrogateBundle(name="policy_0", surrogate=object(), evolution_control=object())]

    controller.choose_bundle(
        bundles=bundles,
        history=EvaluationHistory(),
        candidate_x=np.zeros((10, 5), dtype=np.float32),
        optimizer_state={},
        generation_index=4,
        run_metadata={"function_id": 8, "instance_id": 12},
    )

    assert model.metadata == {"function_id": 8, "instance_id": 12}


def test_controller_preserves_run_coordinates_with_landscape_features() -> None:
    model = CapturingDecisionModel()
    controller = DecisionController(decision_model=model)
    bundles = [SurrogateBundle(name="policy_0", surrogate=object(), evolution_control=object())]

    controller.choose_bundle(
        bundles=bundles,
        history=EvaluationHistory(),
        candidate_x=np.zeros((10, 5), dtype=np.float32),
        optimizer_state={},
        generation_index=4,
        run_metadata={"function_id": 8, "instance_id": 12},
        state_metadata={"landscape_features": {"feature": 0.25}},
    )

    assert model.metadata == {
        "function_id": 8,
        "instance_id": 12,
        "landscape_features": {"feature": 0.25},
    }


@pytest.mark.parametrize(
    "model_type, argument",
    [(UniformRandomDecisionModel, -1), (RoundRobinDecisionModel, -1)],
)
def test_negative_seed_or_offset_is_rejected(model_type: type, argument: int) -> None:
    with pytest.raises(ValueError):
        model_type(argument)
