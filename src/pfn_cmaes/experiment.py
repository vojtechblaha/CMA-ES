from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from .config import ExperimentConfig
from .controllers.dataset_generator import DatasetGenerationController
from .controllers.decision_controller import DecisionController
from .controllers.surrogate_bundle import SurrogateBundle
from .decision.recent_accuracy import RECENT_WINDOWS, RecentLosses
from .history import EvaluationHistory
from .landscape_features import HISTORY_WINDOW
from .metrics import CounterfactualImprovementMetric
from .ranking import MATCHED_CONTROL, MATCHED_IMPROVEMENT_TARGETS, PREDICTION_TARGETS
from .storage.run_logger import RunLogger
from .stubs.evolution_controls import EvaluateAll, EvaluateTopFraction
from .types import GenerationLog, RunSummary, SurrogateDecision, SurrogatePopulation


class PFNSurrogateExperiment:
    """Top-level orchestration for PFN-driven surrogate-assisted CMA-ES."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        if config.dataset.prediction_target not in PREDICTION_TARGETS:
            raise ValueError(f"Unknown prediction target: {config.dataset.prediction_target!r}")
        if config.feature_extractor is not None and config.dataset.prediction_target != "ranking":
            raise ValueError("Landscape features are supported with ranking targets only.")
        self.bundles = [SurrogateBundle.from_spec(spec) for spec in config.surrogate_specs]
        self.common_evolution_control = None
        if config.dataset.prediction_target != "improvement":
            if not self.bundles:
                raise ValueError("Ranking mode requires at least one surrogate.")
            first = config.surrogate_specs[0]
            if any(
                spec.evolution_control_cls != first.evolution_control_cls
                or spec.evolution_control_kwargs != first.evolution_control_kwargs
                for spec in config.surrogate_specs
            ):
                raise ValueError("Ranking mode requires the same evolution control and parameters for all surrogates.")
            self.common_evolution_control = {
                "class": first.evolution_control_cls.__name__,
                "kwargs": dict(first.evolution_control_kwargs),
            }
            if (
                config.dataset.collect_improvement_labels
                or config.dataset.prediction_target in MATCHED_IMPROVEMENT_TARGETS
            ) and self.common_evolution_control != MATCHED_CONTROL:
                raise ValueError("Matched improvement requires top_fraction with fraction 0.5.")
            # Adaptive control state follows the run, even when the surrogate changes.
            for bundle in self.bundles[1:]:
                bundle.evolution_control = self.bundles[0].evolution_control
        self.decision_model = config.decision_model
        if config.dataset.collect_improvement_labels and (
            not config.dataset.generate_dataset or config.dataset.prediction_target != "ranking"
        ):
            raise ValueError("Joint improvement labels require ranking dataset collection.")
        if config.dataset.generate_dataset and config.dataset.prediction_target in MATCHED_IMPROVEMENT_TARGETS:
            raise ValueError("Collect ranking data with collect_improvement_labels for matched improvement training.")
        self.metric = CounterfactualImprovementMetric(
            eps=config.dataset.metric_eps,
            clip_value=config.dataset.metric_clip_value,
        )

    @staticmethod
    def _predict(
        bundle: SurrogateBundle, history: EvaluationHistory, candidate_x: np.ndarray, optimizer_state: dict
    ) -> SurrogatePopulation:
        if hasattr(bundle.surrogate, "set_optimizer_state"):
            bundle.surrogate.set_optimizer_state(optimizer_state)
        # scikit-learn's SVR advances NumPy's global generator, which pycma samples from. Restoring it
        # gives every selector the same random numbers, whichever surrogates it fits.
        rng_state = np.random.get_state()
        try:
            population = bundle.surrogate.predict(history.x, history.y, candidate_x)
        finally:
            np.random.set_state(rng_state)
        if not np.array_equal(population.x, candidate_x):
            raise ValueError("Surrogate predictions must preserve candidate_x row order.")
        return population

    def run(self, objective: Callable[[np.ndarray], float]) -> RunSummary:
        run_cfg = self.config.run
        run_id = f"f{run_cfg.function_id}_i{run_cfg.instance_id}_d{run_cfg.dimension}_s{run_cfg.seed}"
        logger = RunLogger(self.config.logging, run_cfg.experiment_name, run_id)
        optimizer = self.config.optimizer_backend_cls(**self.config.optimizer_kwargs)
        if run_cfg.warmup_true_evals % optimizer.population_size:
            raise ValueError("warmup_true_evals must be a multiple of the optimizer population size.")
        history = EvaluationHistory()
        generation_logs: list[GenerationLog] = []
        extractor = self.config.feature_extractor
        collecting = self.config.dataset.generate_dataset
        required_warmup = 0 if collecting else max(run_cfg.warmup_true_evals, HISTORY_WINDOW if extractor else 0)
        warmup_evaluations = 0
        # Legacy optimizer/surrogate history sorts each evaluated population by y.
        # A separate bounded window preserves actual objective-call order, including
        # when the 100-point boundary cuts through a generation or a selected subset.
        recent_true: deque[tuple[np.ndarray, float]] = deque(maxlen=HISTORY_WINDOW)
        label_objective = objective
        if extractor is not None:
            true_objective = objective

            def recorded_objective(x):
                point = np.asarray(x, dtype=float).copy()
                value = true_objective(x)
                recent_true.append((point, float(value)))
                return value

            objective = recorded_objective

        dataset_controller = DatasetGenerationController(
            self.config.dataset.prediction_target,
            self.common_evolution_control,
            self.config.dataset.collect_improvement_labels,
        )
        decision_controller = DecisionController(decision_model=self.decision_model)
        # Selectors with recent-loss inputs need every surrogate's predictions in every generation.
        recent_metric = None if collecting else getattr(self.decision_model, "recent_loss_metric", None)
        recent = (
            RecentLosses(
                run_id,
                [bundle.name for bundle in self.bundles],
                recent_metric,
                windows=getattr(self.decision_model, "recent_loss_windows", RECENT_WINDOWS),
            )
            if recent_metric is not None
            else None
        )

        generation_index = 0
        while generation_index < run_cfg.max_generations and history.num_evaluations < run_cfg.max_true_evals:
            if optimizer.should_stop():
                break

            candidate_x = optimizer.ask()
            warming_up = not collecting and history.num_evaluations < required_warmup
            if run_cfg.warmup_true_evals and not collecting:
                # Reserve a complete update. Never truncate a population or change
                # its control fraction to spend the final few budget evaluations.
                needed = (
                    len(candidate_x)
                    if warming_up
                    else max(
                        max(1, int(np.ceil(bundle.evolution_control.fraction * len(candidate_x))))
                        if type(bundle.evolution_control) is EvaluateTopFraction
                        else len(candidate_x)
                        for bundle in self.bundles
                    )
                )
                # Other controls may be stateful: reserving the full population
                # is conservative and cannot overrun the remaining true budget.
                if needed > run_cfg.max_true_evals - history.num_evaluations:
                    break
            incumbent_before = history.incumbent_y
            feature_history_count = len(recent_true)
            features = (
                extractor.extract(
                    np.asarray([point for point, _ in recent_true], dtype=float),
                    np.asarray([value for _, value in recent_true], dtype=float),
                )
                if extractor is not None and (not run_cfg.warmup_true_evals or not warming_up or collecting)
                else None
            )
            run_meta = {
                "run_id": run_id,
                "function_id": run_cfg.function_id,
                "instance_id": run_cfg.instance_id,
                "dimension": run_cfg.dimension,
            }

            if self.config.dataset.generate_dataset:
                artifacts, dataset_record, real_population = dataset_controller.evaluate_all_bundles(
                    bundles=self.bundles,
                    optimizer=optimizer,
                    history=history,
                    candidate_x=candidate_x,
                    objective=objective,
                    run_metadata=run_meta,
                    generation_index=generation_index,
                    label_objective=label_objective,
                )
                if extractor is not None:
                    dataset_record.landscape_features = features
                    dataset_record.metadata["feature_protocol"] = dict(extractor.protocol)
                    dataset_record.metadata["feature_history_count"] = feature_history_count
                    if extractor.last_tokens is not None:
                        dataset_record.landscape_token_file = logger.log_landscape_tokens(extractor.last_tokens)
                logger.log_dataset_record(dataset_record)
                optimizer.tell(real_population.x, real_population.y)
                history.append(real_population)
                log = GenerationLog(
                    generation_index=generation_index,
                    mode="generate_dataset",
                    surrogate_name=None,
                    incumbent_y_before=incumbent_before,
                    incumbent_y_after=history.incumbent_y,
                    num_true_evals=len(real_population.y),
                    num_surrogate_evals=len(candidate_x) * len(self.bundles),
                    dataset_scores={name: art.score for name, art in artifacts.items()},
                    metadata={
                        "prediction_target": self.config.dataset.prediction_target,
                        "common_evolution_control": self.common_evolution_control,
                        "matched_improvement": dataset_record.metadata.get("matched_improvement"),
                        "optimizer_state_after": optimizer.get_state(),
                        "optimizer_state_before": optimizer.get_state(),
                        "counterfactual_lookahead_best_y": {
                            name: art.lookahead_best_y for name, art in artifacts.items()
                        },
                    },
                )
            else:
                optimizer_state_before = optimizer.get_state()
                predictions = (
                    {
                        bundle.name: self._predict(bundle, history, candidate_x, optimizer_state_before)
                        for bundle in self.bundles
                    }
                    if recent is not None
                    else {}
                )
                if warming_up or (extractor is not None and features is None):
                    # No artificial padding, oracle features or random-model fallback.
                    if (
                        run_cfg.warmup_true_evals
                        and len(candidate_x) > run_cfg.max_true_evals - history.num_evaluations
                    ):
                        break
                    chosen_bundle = None
                    decision = SurrogateDecision(
                        {},
                        "",
                        {
                            "warmup": True,
                            "history_size": history.num_evaluations,
                            "required_history": required_warmup,
                        },
                    )
                    ec_result = EvaluateAll().select_and_evaluate(
                        SurrogatePopulation(candidate_x, np.zeros(len(candidate_x))),
                        objective,
                    )
                    warmup_evaluations += len(ec_result.true_evaluated.y)
                else:
                    chosen_bundle, decision = decision_controller.choose_bundle(
                        bundles=self.bundles,
                        history=history,
                        candidate_x=candidate_x,
                        optimizer_state=optimizer_state_before,
                        generation_index=generation_index,
                        run_metadata=run_meta,
                        state_metadata={
                            **({"landscape_features": features} if extractor is not None else {}),
                            **({"recent_losses": recent.features()} if recent is not None else {}),
                        },
                    )
                    surrogate_population = predictions.get(chosen_bundle.name)
                    if surrogate_population is None:
                        surrogate_population = self._predict(
                            chosen_bundle, history, candidate_x, optimizer_state_before
                        )
                    ec_result = chosen_bundle.evolution_control.select_and_evaluate(surrogate_population, objective)
                if recent is not None:
                    # Controls return points sorted by value: map them back to candidate rows.
                    rows = [
                        int(np.flatnonzero(np.all(candidate_x == x, axis=1))[0]) for x in ec_result.true_evaluated.x
                    ]
                    recent.observe(ec_result.true_evaluated.y, [p.y_pred[rows] for p in predictions.values()])
                optimizer.tell(ec_result.merged_ranking.x, ec_result.merged_ranking.y)
                history.append(ec_result.true_evaluated)
                true_ratio = len(ec_result.true_evaluated.y) / max(len(candidate_x), 1)
                improvement = self.metric(
                    previous_best=incumbent_before,
                    next_best=history.incumbent_y,
                )
                if chosen_bundle is not None:
                    decision_controller.update_statistics(
                        chosen_bundle_name=chosen_bundle.name,
                        decision=decision,
                        true_ratio=true_ratio,
                        improvement=improvement,
                    )
                log = GenerationLog(
                    generation_index=generation_index,
                    mode="decision",
                    surrogate_name=chosen_bundle.name if chosen_bundle is not None else None,
                    incumbent_y_before=incumbent_before,
                    incumbent_y_after=history.incumbent_y,
                    num_true_evals=len(ec_result.true_evaluated.y),
                    num_surrogate_evals=len(ec_result.surrogate_evaluated.y_pred),
                    decision_goodness=decision.goodness,
                    metadata={
                        "prediction_target": self.config.dataset.prediction_target,
                        "common_evolution_control": self.common_evolution_control,
                        "decision_metadata": decision.metadata,
                        "ec_metadata": ec_result.metadata,
                        "optimizer_state_after": optimizer.get_state(),
                        "optimizer_state_before": optimizer_state_before,
                    },
                )

            generation_logs.append(log)
            logger.log_generation(log)

            if run_cfg.target_f is not None and history.incumbent_y <= run_cfg.target_f:
                break

            generation_index += 1

        summary = RunSummary(
            run_id=run_id,
            function_id=run_cfg.function_id,
            instance_id=run_cfg.instance_id,
            dimension=run_cfg.dimension,
            generations=len(generation_logs),
            true_evaluations=history.num_evaluations,
            best_y=history.incumbent_y,
            solved=run_cfg.target_f is not None and history.incumbent_y <= run_cfg.target_f,
            logs=generation_logs,
            metadata={
                "experiment_name": run_cfg.experiment_name,
                "optimizer_state_final": optimizer.get_state(),
                "warmup": {
                    "requested_true_evals": run_cfg.warmup_true_evals,
                    "required_true_evals": required_warmup,
                    "actual_true_evals": warmup_evaluations,
                },
                "auxiliary_true_evaluations": sum(
                    (log.metadata.get("matched_improvement") or {}).get("auxiliary_true_evaluations", 0)
                    for log in generation_logs
                ),
            },
        )
        logger.log_summary(summary)
        return summary
