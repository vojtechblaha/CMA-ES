from __future__ import annotations

import numpy as np

from ..interfaces import DecisionModel
from ..types import GenerationState, SurrogateDecision


def _run_coordinates(state: GenerationState) -> tuple[int, int]:
    """Return stable run identifiers used only to key baseline decisions."""
    return (
        int(state.metadata.get("function_id", 0)),
        int(state.metadata.get("instance_id", 0)),
    )


class UniformRandomDecisionModel(DecisionModel):
    """Choose uniformly without using optimization-state information.

    Every decision is keyed by selector seed, function, instance, and generation.
    This keeps selector randomness independent of the optimizer RNG and makes the
    result invariant to the order in which COCO instances are evaluated.
    """

    def __init__(self, selector_seed: int):
        if selector_seed < 0:
            raise ValueError("selector_seed must be non-negative.")
        self.selector_seed = int(selector_seed)

    def score(
        self,
        state: GenerationState,
        surrogate_names: list[str],
    ) -> SurrogateDecision:
        if not surrogate_names:
            raise ValueError("surrogate_names must not be empty.")

        function_id, instance_id = _run_coordinates(state)
        seed_sequence = np.random.SeedSequence(
            [
                self.selector_seed,
                function_id,
                instance_id,
                int(state.generation_index),
            ]
        )
        rng = np.random.default_rng(seed_sequence)
        selected_index = int(rng.integers(0, len(surrogate_names)))
        chosen = surrogate_names[selected_index]
        uniform_score = 1.0 / len(surrogate_names)

        return SurrogateDecision(
            goodness={name: uniform_score for name in surrogate_names},
            chosen_surrogate_name=chosen,
            metadata={
                "model_type": "uniform_random_decision_model",
                "selector_seed": self.selector_seed,
                "selected_index": selected_index,
            },
        )


class RoundRobinDecisionModel(DecisionModel):
    """Cycle through all policies without observing the optimization state."""

    def __init__(self, start_offset: int = 0):
        if start_offset < 0:
            raise ValueError("start_offset must be non-negative.")
        self.start_offset = int(start_offset)

    def score(
        self,
        state: GenerationState,
        surrogate_names: list[str],
    ) -> SurrogateDecision:
        if not surrogate_names:
            raise ValueError("surrogate_names must not be empty.")

        function_id, instance_id = _run_coordinates(state)
        # Vary the initial action across runs so early stopping does not favor
        # the first bundle in the portfolio. The subsequent cycle is fixed.
        run_offset = self.start_offset + (function_id - 1) + (instance_id - 1)
        selected_index = (run_offset + int(state.generation_index)) % len(surrogate_names)
        chosen = surrogate_names[selected_index]

        return SurrogateDecision(
            goodness={name: 1.0 if name == chosen else 0.0 for name in surrogate_names},
            chosen_surrogate_name=chosen,
            metadata={
                "model_type": "round_robin_decision_model",
                "start_offset": self.start_offset,
                "run_offset": run_offset % len(surrogate_names),
                "selected_index": selected_index,
            },
        )


class GreedyRecentDecisionModel(DecisionModel):
    """Pick the surrogate with the lowest mean ranking loss over the last `window` generations.

    Online counterpart of scripts/local/analyze_greedy_baseline.py, which also selects the window
    per held-out function. The run supplies the losses, computed only on evaluated points.
    """

    def __init__(self, metric: str, window: int):
        if window < 1:
            raise ValueError("window must be positive.")
        self.recent_loss_metric = metric
        self.recent_loss_windows = (int(window),)

    def score(
        self,
        state: GenerationState,
        surrogate_names: list[str],
    ) -> SurrogateDecision:
        losses = np.asarray(state.metadata["recent_losses"], dtype=float)
        if losses.shape != (len(surrogate_names),):
            raise ValueError("GREEDY needs one recent loss per surrogate.")
        selected_index = int(np.argmin(losses))  # exact ties: portfolio order, as offline
        return SurrogateDecision(
            goodness={name: -float(loss) for name, loss in zip(surrogate_names, losses, strict=True)},
            chosen_surrogate_name=surrogate_names[selected_index],
            metadata={
                "model_type": "greedy_recent_decision_model",
                "ranking_metric": self.recent_loss_metric,
                "window": self.recent_loss_windows[0],
                "selected_index": selected_index,
            },
        )
