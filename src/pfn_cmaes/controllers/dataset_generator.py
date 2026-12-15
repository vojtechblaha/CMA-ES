from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..history import EvaluationHistory
from ..interfaces import ObjectiveFunction, OptimizerBackend
from ..ranking import MATCHED_CONTROL, MATCHED_UTILITY_PROTOCOL, PREDICTION_TARGETS, objective_ranks
from ..types import DatasetRecord, EvaluatedPopulation, EvolutionControlResult
from .surrogate_bundle import SurrogateBundle


@dataclass(slots=True)
class BundleGenerationArtifacts:
    result: EvolutionControlResult
    score: float
    lookahead_best_y: float
    lookahead_population: EvaluatedPopulation


class DatasetGenerationController:
    """Evaluate all surrogates from the same pre-generation history.

    In improvement mode, for each surrogate bundle, we:
    1. predict on the current population,
    2. apply evolution control,
    3. update a clone of the optimizer with the merged ranking,
    4. ask the next generation from the clone,
    5. truly evaluate that lookahead population,
    6. score the bundle by positive improvement per current true evaluation.

    Ranking mode instead records raw predicted and true ranks of the current
    candidates, before evolution control, without lookahead evaluations.
    The real optimizer trajectory remains purely true-evaluated.
    """

    def __init__(
        self,
        prediction_target: str = "improvement",
        common_evolution_control: dict | None = None,
        collect_improvement_labels: bool = False,
    ):
        if prediction_target not in PREDICTION_TARGETS:
            raise ValueError(f"Unknown prediction target: {prediction_target!r}")
        self.prediction_target = prediction_target
        self.common_evolution_control = common_evolution_control
        self.collect_improvement_labels = collect_improvement_labels
        if collect_improvement_labels and (
            prediction_target != "ranking" or common_evolution_control != MATCHED_CONTROL
        ):
            raise ValueError("Joint utility collection requires ranking with top_fraction 0.5.")

    def evaluate_all_bundles(
        self,
        bundles: list[SurrogateBundle],
        optimizer: OptimizerBackend,
        history: EvaluationHistory,
        candidate_x: np.ndarray,
        objective: ObjectiveFunction,
        run_metadata: Dict[str, int | str],
        generation_index: int,
        label_objective: ObjectiveFunction | None = None,
    ) -> tuple[dict[str, BundleGenerationArtifacts], DatasetRecord, EvaluatedPopulation]:
        history_x, history_y = history.x, history.y
        incumbent_y = history.incumbent_y
        incumbent_x = history.incumbent_x.tolist()

        artifacts: dict[str, BundleGenerationArtifacts] = {}
        scores: dict[str, float] = {}

        optimizer_state = optimizer.get_state()
        predictions: dict[str, np.ndarray] = {}
        populations = {}
        for bundle in bundles:
            if hasattr(bundle.surrogate, "set_optimizer_state"):
                bundle.surrogate.set_optimizer_state(optimizer_state)
            surrogate_population = bundle.surrogate.predict(history_x, history_y, candidate_x)
            if self.prediction_target == "ranking":
                if not np.array_equal(surrogate_population.x, candidate_x):
                    raise ValueError("Surrogate predictions must preserve candidate_x row order.")
                prediction = np.asarray(surrogate_population.y_pred, dtype=float).copy()
                objective_ranks(prediction)  # Fail early on malformed or nonfinite predictions.
                predictions[bundle.name] = prediction
                populations[bundle.name] = surrogate_population
                continue
            ec_result = bundle.evolution_control.select_and_evaluate(surrogate_population, objective)

            optimizer_clone = optimizer.clone()
            optimizer_clone.tell(ec_result.merged_ranking.x, ec_result.merged_ranking.y)
            lookahead_x = optimizer_clone.ask()
            lookahead_y = np.asarray([objective(x) for x in lookahead_x], dtype=float)
            lookahead_population = EvaluatedPopulation(x=lookahead_x, y=lookahead_y).sorted()

            lookahead_best_y = float(lookahead_population.best_y)

            # Number of expensive objective evaluations consumed by the bundle
            # in the current generation.
            num_true_evals = int(len(ec_result.true_evaluated.x))
            if num_true_evals <= 0:
                num_true_evals = 1

            improvement = max(incumbent_y - lookahead_best_y, 0.0)
            score = improvement / float(num_true_evals)

            artifacts[bundle.name] = BundleGenerationArtifacts(
                result=ec_result,
                score=score,
                lookahead_best_y=lookahead_population.best_y,
                lookahead_population=lookahead_population,
            )
            scores[bundle.name] = score

        true_y = np.asarray([objective(x) for x in candidate_x], dtype=float)
        real_population = EvaluatedPopulation(x=candidate_x, y=true_y).sorted()
        label_metadata = {}
        if self.collect_improvement_labels:
            scores, label_metadata = self._matched_utilities(
                bundles,
                optimizer,
                populations,
                candidate_x,
                true_y,
                incumbent_y,
                label_objective if label_objective is not None else objective,
            )

        max_history_for_record = 512  # nebo z configu

        if len(history_y) > max_history_for_record:
            record_history_x = history_x[-max_history_for_record:].copy()
            record_history_y = history_y[-max_history_for_record:].copy()
        else:
            record_history_x = history_x.copy()
            record_history_y = history_y.copy()

        record = DatasetRecord(
            run_id=str(run_metadata["run_id"]),
            function_id=int(run_metadata["function_id"]),
            instance_id=int(run_metadata["instance_id"]),
            dimension=int(run_metadata["dimension"]),
            generation_index=generation_index,
            history_x=record_history_x,
            history_y=record_history_y,
            candidate_x=candidate_x.copy(),
            incumbent_x=incumbent_x,
            incumbent_y=float(incumbent_y),
            surrogate_scores=scores,
            optimizer_state=optimizer_state,
            metadata={
                "lookahead_best_y": {name: art.lookahead_best_y for name, art in artifacts.items()},
                "real_generation_best_y": float(real_population.best_y),
                **label_metadata,
                **(
                    {
                        "common_evolution_control": self.common_evolution_control,
                        "ranking_encoding": "one_based_average_rank_per_candidate",
                    }
                    if self.prediction_target == "ranking"
                    else {}
                ),
            },
            prediction_target=self.prediction_target,
            true_ranks=objective_ranks(true_y) if self.prediction_target == "ranking" else None,
            surrogate_ranks={name: objective_ranks(y) for name, y in predictions.items()},
            true_y=true_y.copy() if self.prediction_target == "ranking" else None,
            surrogate_predictions=predictions,
        )
        return artifacts, record, real_population

    @staticmethod
    def _matched_utilities(bundles, optimizer, populations, candidate_x, true_y, incumbent_y, objective):
        scores = {bundle.name: 0.0 for bundle in bundles}
        calls = 0
        eligible = bool(np.isfinite(incumbent_y))

        def cached_truth(x):
            indices = np.flatnonzero(np.all(candidate_x == x, axis=1))
            if not len(indices):
                raise ValueError("Counterfactual control requested a point outside the current population.")
            return float(true_y[indices[0]])

        # clone() does not isolate pycma's global NumPy sampler. All actions use
        # the same random draws; auxiliary labeling cannot advance the trajectory RNG.
        rng_state = np.random.get_state()
        try:
            if eligible:
                for bundle in bundles:
                    np.random.set_state(rng_state)
                    control = deepcopy(bundle.evolution_control)
                    result = control.select_and_evaluate(populations[bundle.name], cached_truth)
                    clone = optimizer.clone()
                    clone.tell(result.merged_ranking.x, result.merged_ranking.y)
                    lookahead = clone.ask()
                    values = []
                    for x in lookahead:
                        values.append(float(objective(x)))
                        calls += 1
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite matched-improvement lookahead objective.")
                    scores[bundle.name] = max(incumbent_y - min(values), 0.0) / len(result.true_evaluated.y)
                    if not np.isfinite(scores[bundle.name]):
                        raise ValueError("Nonfinite matched-improvement utility.")
        finally:
            np.random.set_state(rng_state)
        return scores, {
            "matched_improvement": {
                "protocol": MATCHED_UTILITY_PROTOCOL,
                "eligible": eligible,
                "auxiliary_true_evaluations": calls,
                "current_truth_reused": True,
                "common_random_numbers": True,
            }
        }
