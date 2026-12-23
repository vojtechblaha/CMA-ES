from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from pfn_cmaes.coco.runner import CocoExperimentRunner
from pfn_cmaes.config import (
    DatasetConfig,
    ExperimentConfig,
    LoggingConfig,
    RunConfig,
    SurrogateSpec,
)
from pfn_cmaes.decision.baseline_models import (
    GreedyRecentDecisionModel,
    RoundRobinDecisionModel,
    UniformRandomDecisionModel,
)
from pfn_cmaes.decision.pfn_model import (
    PFNDecisionConfig,
    PFNDecisionModel,
    PFNStateFeaturizer,
)
from pfn_cmaes.interfaces import DecisionModel
from pfn_cmaes.landscape_features import FEATURE_EXTRACTORS, LandscapeFeatureExtractor
from pfn_cmaes.optimizers.cmaes import PyCMAOptimizerBackend
from pfn_cmaes.ranking import (
    MATCHED_CONTROL,
    MATCHED_IMPROVEMENT_TARGETS,
    PREDICTION_TARGETS,
    RANKING_METRICS,
    checkpoint_filename,
)
from pfn_cmaes.stubs.decision_models import (
    PFNBackboneConfig,
    SetConditionedPFNBackbone,
    UniformDecisionModel,
)
from pfn_cmaes.stubs.evolution_controls import (
    AdaptiveModelLifelengthControl,
    DoublyTrainedControl,
    EvaluateAll,
    EvaluateTopFraction,
    TopFractionPlusUncertaintyControl,
)
from pfn_cmaes.stubs.surrogates import (
    GaussianProcessMaternSurrogate,
    LocalLinearSurrogate,
    LocalQuadraticSurrogate,
    RandomForestSurrogate,
    RankSVMSurrogate,
)
from pfn_cmaes.training.decision_model_trainer import (
    DecisionTrainingConfig,
    train_decision_model,
)
from pfn_cmaes.types import GenerationState, SurrogateDecision


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PFN-driven surrogate-assisted CMA-ES on COCO.")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--function_id", type=int, default=1)
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--instances_start", type=int, default=1)
    parser.add_argument("--instances_end", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_generations", type=int, default=50)
    parser.add_argument("--max_true_evals", type=int, default=500)
    parser.add_argument("--sigma0", type=float, default=2.0)
    parser.add_argument("--pop_size", type=int, default=10)
    parser.add_argument(
        "--warmup_true_evals",
        type=int,
        default=0,
        help="Budgeted all-true initialization; a multiple of pop_size. Zero preserves legacy behavior.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate_dataset", action="store_true")
    mode.add_argument("--train_decision_model", action="store_true")
    parser.add_argument(
        "--collect_improvement_labels",
        action="store_true",
        help="Add matched utility labels to ranking collection on identical states.",
    )
    parser.add_argument("--prediction_target", choices=PREDICTION_TARGETS, default="improvement")
    parser.add_argument("--model_type", choices=("custom_pfn", "tabpfn_v3"), default="custom_pfn")
    parser.add_argument("--feature_extractor", choices=FEATURE_EXTRACTORS, default="ela")
    parser.add_argument(
        "--feature_seed", type=int, default=42, help="Fixed extractor seed, independent of the CMA-ES run seed."
    )
    parser.add_argument(
        "--landscape_project_dir", type=Path, default=Path(__file__).resolve().parents[1] / "landscape_analysis"
    )
    parser.add_argument(
        "--context_experiment",
        default=None,
        help="Experiment containing the feature/ranking bank; defaults to experiment_name.",
    )
    parser.add_argument(
        "--precomputed_context_root",
        type=Path,
        help="Directory holding a built context bank, including attention_context/ for attention folds.",
    )
    parser.add_argument("--context_size", type=int, default=1000)
    parser.add_argument("--tabpfn_estimators", type=int, default=2)
    parser.add_argument(
        "--attention_features",
        type=int,
        default=64,
        help="Output width of the learned attention encoder (auxiliary MLP is discarded).",
    )
    parser.add_argument(
        "--ranking_metric",
        choices=RANKING_METRICS,
        default="kendall",
        help="Ranking distance computed at training time; use the same metric at testing.",
    )
    parser.add_argument(
        "--evolution_control",
        choices=tuple(COMMON_CONTROLS),
        default=None,
        help="Common control in ranking mode (default: top_fraction).",
    )
    parser.add_argument(
        "--evolution_control_kwargs",
        type=json.loads,
        default={},
        help='JSON constructor overrides, e.g. {"fraction": 0.3}.',
    )
    parser.add_argument(
        "--no_coco_postprocessing",
        action="store_true",
        help="Skip HTML reports; retain the COCO observer and optimization logs.",
    )
    parser.add_argument(
        "--fixed_surrogate",
        type=str,
        default=None,
        help="Bypass PFN and always choose this surrogate bundle in decision mode.",
    )
    parser.add_argument(
        "--selection_policy",
        choices=("pfn", "uniform_random", "round_robin", "greedy"),
        default="pfn",
        help="Decision policy used when --fixed_surrogate is not set.",
    )
    parser.add_argument(
        "--selector_seed",
        type=int,
        default=0,
        help="RNG seed for uniform_random; independent of --seed used by CMA-ES.",
    )
    parser.add_argument(
        "--greedy_window",
        type=int,
        help="Generations averaged by the greedy policy; use the chosen_k of the held-out function.",
    )
    parser.add_argument(
        "--round_robin_offset",
        type=int,
        default=0,
        help="Starting offset for the deterministic round-robin policy.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--skip_coco_postprocessing",
        action="store_true",
        help="Keep raw COCO data but skip per-job HTML report generation.",
    )

    parser.add_argument("--train_epochs", type=int, default=25)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--train_lr", type=float, default=1e-3)
    parser.add_argument("--train_weight_decay", type=float, default=1e-5)
    parser.add_argument("--train_hidden_dim", type=int, default=128)
    parser.add_argument("--train_max_records", type=int, default=0)
    parser.add_argument("--train_shuffle_buffer", type=int, default=4096)
    parser.add_argument("--train_steps_per_epoch", type=int, default=0)
    parser.add_argument("--train_cache_samples", action="store_true", help="featurize once and keep samples in RAM")
    parser.add_argument("--pfn_scale_inputs", action="store_true", help="shift- and scale-invariant PFN inputs")
    parser.add_argument(
        "--pfn_recent_losses",
        action="store_true",
        help="add lagged surrogate losses; online, all surrogates are fitted every generation",
    )
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args(argv)
    if args.warmup_true_evals < 0 or (
        args.warmup_true_evals and (args.pop_size <= 0 or args.warmup_true_evals % args.pop_size)
    ):
        parser.error("--warmup_true_evals must be non-negative and a multiple of --pop_size")
    if args.model_type == "tabpfn_v3" and args.prediction_target != "ranking":
        parser.error("--model_type tabpfn_v3 requires --prediction_target ranking")
    if (args.selection_policy == "greedy") != (args.greedy_window is not None):
        parser.error("--selection_policy greedy and --greedy_window go together")
    if args.selection_policy == "greedy" and (
        args.greedy_window < 1 or args.prediction_target != "ranking" or args.warmup_true_evals < 1
    ):
        parser.error("greedy needs --greedy_window >= 1, --prediction_target ranking and --warmup_true_evals > 0")
    if args.context_size < 1 or args.tabpfn_estimators < 1:
        parser.error("context_size and tabpfn_estimators must be positive")
    if args.precomputed_context_root is not None and (
        args.model_type != "tabpfn_v3" or args.generate_dataset or args.train_decision_model
    ):
        parser.error("--precomputed_context_root is only used for TabPFN V3 evaluation")
    if not isinstance(args.evolution_control_kwargs, dict):
        parser.error("--evolution_control_kwargs must be a JSON object")
    if args.collect_improvement_labels and (not args.generate_dataset or args.prediction_target != "ranking"):
        parser.error("--collect_improvement_labels requires --generate_dataset --prediction_target ranking")
    if args.generate_dataset and args.prediction_target in MATCHED_IMPROVEMENT_TARGETS:
        parser.error("Collect --prediction_target ranking --collect_improvement_labels, then train a matched target")
    if args.prediction_target == "improvement" and (args.evolution_control or args.evolution_control_kwargs):
        parser.error("Common evolution control options require --prediction_target ranking")
    if args.prediction_target != "ranking" and args.ranking_metric != "kendall":
        parser.error("--ranking_metric requires --prediction_target ranking")
    return args


# Defaults match the corresponding controls in the original seven-policy portfolio.
COMMON_CONTROLS = {
    "top_fraction": (EvaluateTopFraction, {"fraction": 0.5}),
    "uncertainty": (TopFractionPlusUncertaintyControl, {"top_fraction": 0.3, "uncertainty_fraction": 0.2}),
    "lifelength": (
        AdaptiveModelLifelengthControl,
        {
            "initial_lifelength": 1,
            "max_lifelength": 5,
            "min_lifelength": 1,
            "top_fraction": 0.5,
            "good_agreement_threshold": 0.7,
            "bad_agreement_threshold": 0.3,
        },
    ),
    "dts": (
        DoublyTrainedControl,
        {
            "refresh_interval": 5,
            "partial_fraction": 0.3,
            "exploit_multiplier_if_good": 1.2,
            "exploit_multiplier_if_bad": 0.8,
            "agreement_threshold": 0.65,
        },
    ),
    "all": (EvaluateAll, {}),
}


def common_control_metadata(specs: Sequence[SurrogateSpec], prediction_target: str) -> dict | None:
    if prediction_target == "improvement":
        return None
    return {"class": specs[0].evolution_control_cls.__name__, "kwargs": dict(specs[0].evolution_control_kwargs)}


class FixedSurrogateDecisionModel(DecisionModel):
    def __init__(self, surrogate_name: str):
        self.surrogate_name = surrogate_name

    def score(self, state: GenerationState, surrogate_names: list[str]) -> SurrogateDecision:
        if self.surrogate_name not in surrogate_names:
            raise ValueError(
                f"Unknown fixed surrogate {self.surrogate_name!r}. Available surrogate bundles: {surrogate_names!r}"
            )

        return SurrogateDecision(
            goodness={name: 1.0 if name == self.surrogate_name else 0.0 for name in surrogate_names},
            chosen_surrogate_name=self.surrogate_name,
            metadata={
                "model_type": "fixed_surrogate_decision_model",
                "fixed_surrogate": self.surrogate_name,
            },
        )


def build_surrogate_specs(
    prediction_target: str = "improvement",
    evolution_control: str = "top_fraction",
    evolution_control_kwargs: dict | None = None,
) -> list[SurrogateSpec]:
    """
    Build the experimental set of surrogate + evolution-control bundles.
    """
    specs = [
        SurrogateSpec(
            name="lq_linear_top50",
            surrogate_cls=LocalLinearSurrogate,
            surrogate_kwargs={
                "ridge": 1e-6,
                "lengthscale": 1.0,
                "max_train_size": 200,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=EvaluateTopFraction,
            evolution_control_kwargs={
                "fraction": 0.5,
            },
        ),
        SurrogateSpec(
            name="lq_quadratic_top30",
            surrogate_cls=LocalQuadraticSurrogate,
            surrogate_kwargs={
                "ridge": 1e-5,
                "lengthscale": 1.0,
                "max_train_size": 200,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=EvaluateTopFraction,
            evolution_control_kwargs={
                "fraction": 0.3,
            },
        ),
        SurrogateSpec(
            name="gp_matern_dts",
            surrogate_cls=GaussianProcessMaternSurrogate,
            surrogate_kwargs={
                "nu": 2.5,
                "alpha": 1e-6,
                "normalize_y": True,
                "return_std": True,
                "max_train_size": 200,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=DoublyTrainedControl,
            evolution_control_kwargs={
                "refresh_interval": 5,
                "partial_fraction": 0.3,
                "exploit_multiplier_if_good": 1.2,
                "exploit_multiplier_if_bad": 0.8,
                "agreement_threshold": 0.65,
            },
        ),
        SurrogateSpec(
            name="gp_matern_unc",
            surrogate_cls=GaussianProcessMaternSurrogate,
            surrogate_kwargs={
                "nu": 2.5,
                "alpha": 1e-6,
                "normalize_y": True,
                "return_std": True,
                "max_train_size": 200,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=TopFractionPlusUncertaintyControl,
            evolution_control_kwargs={
                "top_fraction": 0.3,
                "uncertainty_fraction": 0.2,
            },
        ),
        SurrogateSpec(
            name="rf_lifelength",
            surrogate_cls=RandomForestSurrogate,
            surrogate_kwargs={
                "n_estimators": 200,
                "min_samples_leaf": 2,
                "random_state": 0,
                "return_std": True,
                "max_train_size": 400,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=AdaptiveModelLifelengthControl,
            evolution_control_kwargs={
                "initial_lifelength": 1,
                "max_lifelength": 5,
                "min_lifelength": 1,
                "top_fraction": 0.5,
                "good_agreement_threshold": 0.7,
                "bad_agreement_threshold": 0.3,
            },
        ),
        SurrogateSpec(
            name="svm_rank_top50",
            surrogate_cls=RankSVMSurrogate,
            surrogate_kwargs={
                "C": 10.0,
                "epsilon": 0.01,
                "gamma": "scale",
                "max_train_size": 400,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=EvaluateTopFraction,
            evolution_control_kwargs={
                "fraction": 0.5,
            },
        ),
        SurrogateSpec(
            name="real_only",
            surrogate_cls=LocalLinearSurrogate,
            surrogate_kwargs={
                "ridge": 1e-6,
                "lengthscale": 1.0,
                "max_train_size": 200,
                "selection_mode": "hybrid",
                "recent_fraction": 0.25,
            },
            evolution_control_cls=EvaluateAll,
            evolution_control_kwargs={},
        ),
    ]

    if prediction_target == "improvement":
        return specs
    if prediction_target not in PREDICTION_TARGETS:
        raise ValueError(f"Unknown prediction target: {prediction_target!r}")
    control_cls, defaults = COMMON_CONTROLS[evolution_control]
    kwargs = {**defaults, **(evolution_control_kwargs or {})}
    if prediction_target in MATCHED_IMPROVEMENT_TARGETS and (
        control_cls.__name__ != MATCHED_CONTROL["class"] or kwargs != MATCHED_CONTROL["kwargs"]
    ):
        raise ValueError("Matched improvement requires top_fraction with fraction 0.5.")
    control_cls(**kwargs)  # Validate constructor parameters before any expensive work.
    # GP appears twice and real_only reuses LocalLinear in the original portfolio.
    model_names = {
        "lq_linear_top50": "lq_linear",
        "lq_quadratic_top30": "lq_quadratic",
        "gp_matern_dts": "gp_matern",
        "rf_lifelength": "rf",
        "svm_rank_top50": "svm_rank",
    }
    return [
        replace(
            spec, name=model_names[spec.name], evolution_control_cls=control_cls, evolution_control_kwargs=dict(kwargs)
        )
        for spec in specs
        if spec.name in model_names
    ]


def specs_from_args(args: argparse.Namespace) -> list[SurrogateSpec]:
    return build_surrogate_specs(
        args.prediction_target, args.evolution_control or "top_fraction", args.evolution_control_kwargs
    )


def build_bootstrap_state(
    dimension: int,
    population_size: int,
    seed: int,
) -> GenerationState:
    rng = np.random.default_rng(seed)
    history_size = max(8, 2 * population_size)

    evaluated_history_x = rng.normal(size=(history_size, dimension)).astype(np.float32)
    evaluated_history_y = rng.normal(size=(history_size,)).astype(np.float32)
    candidate_x = rng.normal(size=(population_size, dimension)).astype(np.float32)

    incumbent_idx = int(np.argmin(evaluated_history_y))

    return GenerationState(
        generation_index=0,
        evaluated_history_x=evaluated_history_x,
        evaluated_history_y=evaluated_history_y,
        candidate_x=candidate_x,
        incumbent_x=evaluated_history_x[incumbent_idx],
        incumbent_y=float(evaluated_history_y[incumbent_idx]),
        optimizer_state={
            "dimension": dimension,
            "population_size": population_size,
            "sigma": 1.0,
            "num_true_evals": history_size,
        },
        metadata={},
    )


def build_dummy_pfn_decision_model(
    *,
    dimension: int,
    population_size: int,
    surrogate_names: Sequence[str],
    seed: int,
    device: str = "cpu",
) -> PFNDecisionModel:
    pfn_config = PFNDecisionConfig(
        checkpoint_path=None,
        device=device,
        max_history=128,
        temperature=1.0,
        tie_margin=1e-3,
    )

    bootstrap_state = build_bootstrap_state(
        dimension=dimension,
        population_size=population_size,
        seed=seed,
    )

    featurizer = PFNStateFeaturizer(pfn_config)
    context_x, _, candidate_x, action_ids, _ = featurizer.build(
        state=bootstrap_state,
        surrogate_names=list(surrogate_names),
    )

    backbone = SetConditionedPFNBackbone(
        context_dim=int(context_x.shape[1]),
        candidate_dim=int(candidate_x.shape[1]),
        config=PFNBackboneConfig(
            hidden_dim=256,
            num_heads=8,
            num_context_layers=4,
            num_candidate_layers=2,
            num_action_layers=2,
            ff_multiplier=4,
            dropout=0.1,
            activation="gelu",
            use_type_embeddings=True,
            max_action_tokens=max(64, len(action_ids)),
        ),
    )

    return PFNDecisionModel(
        backbone=backbone,
        config=pfn_config,
    )


def build_checkpoint_path(
    *,
    output_dir: Path,
    experiment_name: str,
    dimension: int,
    function_id: int,
    prediction_target: str = "improvement",
    ranking_metric: str = "kendall",
) -> Path:
    return (
        output_dir
        / experiment_name
        / "models"
        / checkpoint_filename(
            dimension,
            function_id,
            prediction_target,
            ranking_metric,
        )
    )


def build_trained_pfn_decision_model(
    *,
    checkpoint_path: Path,
    surrogate_names: Sequence[str],
    device: str = "cpu",
    prediction_target: str = "improvement",
    ranking_metric: str = "kendall",
    common_evolution_control: dict | None = None,
) -> PFNDecisionModel:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("prediction_target", "improvement") != prediction_target:
        raise ValueError("Checkpoint prediction target does not match --prediction_target.")
    if prediction_target in MATCHED_IMPROVEMENT_TARGETS:
        if (
            checkpoint.get("common_evolution_control") != common_evolution_control
            or common_evolution_control != MATCHED_CONTROL
        ):
            raise ValueError("Checkpoint evolution control does not match the matched protocol.")
        expected_mode = "improvement_mse" if prediction_target == "improvement_mse" else "multilabel_bce"
        if checkpoint.get("training_mode") != expected_mode:
            raise ValueError("Checkpoint training formulation does not match prediction target.")
    if prediction_target == "ranking":
        if checkpoint.get("ranking_metric") != ranking_metric:
            raise ValueError("Checkpoint metric does not match --ranking_metric.")
        if checkpoint.get("common_evolution_control") != common_evolution_control:
            raise ValueError("Checkpoint evolution control does not match runtime configuration.")

    trained_names = list(checkpoint.get("surrogate_names", []))
    if trained_names and list(surrogate_names) != trained_names:
        raise ValueError(
            "Runtime surrogate_names do not match checkpoint surrogate_names.\n"
            f"runtime={list(surrogate_names)!r}\n"
            f"checkpoint={trained_names!r}"
        )

    cfg = checkpoint["backbone_config"]

    backbone = SetConditionedPFNBackbone(
        context_dim=int(checkpoint["context_dim"]),
        candidate_dim=int(checkpoint["candidate_dim"]),
        config=PFNBackboneConfig(**cfg),
    )

    if len(surrogate_names) > backbone.config.max_action_tokens:
        raise ValueError(
            f"Checkpoint supports at most {backbone.config.max_action_tokens} action tokens, "
            f"but runtime has {len(surrogate_names)} surrogate bundles."
        )

    backbone.load_state_dict(checkpoint["model_state_dict"])
    backbone.eval()

    pfn_config_dict = checkpoint.get("pfn_config", {})
    pfn_config = PFNDecisionConfig(
        checkpoint_path=str(checkpoint_path),
        device=device,
        dtype=str(pfn_config_dict.get("dtype", "float32")),
        max_history=int(pfn_config_dict.get("max_history", 128)),
        normalize_targets=bool(pfn_config_dict.get("normalize_targets", True)),
        include_ranks=bool(pfn_config_dict.get("include_ranks", True)),
        include_recency=bool(pfn_config_dict.get("include_recency", True)),
        include_optimizer_features_in_context=bool(pfn_config_dict.get("include_optimizer_features_in_context", True)),
        temperature=float(pfn_config_dict.get("temperature", 1.0)),
        tie_margin=float(pfn_config_dict.get("tie_margin", 1e-3)),
        scale_inputs=bool(pfn_config_dict.get("scale_inputs", False)),
        recent_losses=bool(pfn_config_dict.get("recent_losses", False)),
        prediction_target=prediction_target,
        ranking_metric=ranking_metric,
    )

    return PFNDecisionModel(backbone=backbone, config=pfn_config)


def build_or_load_decision_model(
    *,
    args: argparse.Namespace,
    surrogate_names: Sequence[str],
    feature_extractor: LandscapeFeatureExtractor | None = None,
) -> DecisionModel:
    if args.fixed_surrogate is not None and args.selection_policy != "pfn":
        raise ValueError("--fixed_surrogate cannot be combined with a non-PFN --selection_policy.")

    if args.generate_dataset:
        # Dataset generation never queries the selector.
        return UniformDecisionModel()
    if args.fixed_surrogate is not None:
        if args.fixed_surrogate not in surrogate_names:
            raise ValueError(
                f"Unknown --fixed_surrogate {args.fixed_surrogate!r}. "
                f"Available surrogate bundles: {list(surrogate_names)!r}"
            )
        print(f"[decision_model] using fixed surrogate: {args.fixed_surrogate}")
        return FixedSurrogateDecisionModel(args.fixed_surrogate)

    if args.selection_policy == "uniform_random":
        print(f"[decision_model] using uniform random selector with seed={args.selector_seed}")
        return UniformRandomDecisionModel(selector_seed=args.selector_seed)

    if args.selection_policy == "greedy":
        print(f"[decision_model] using greedy selector: {args.ranking_metric}, window={args.greedy_window}")
        return GreedyRecentDecisionModel(args.ranking_metric, args.greedy_window)

    if args.selection_policy == "round_robin":
        print(f"[decision_model] using round robin selector with offset={args.round_robin_offset}")
        return RoundRobinDecisionModel(start_offset=args.round_robin_offset)

    if args.model_type == "tabpfn_v3":
        from pfn_cmaes.decision.precomputed_context import BANK_FILENAME
        from pfn_cmaes.decision.tabpfn_model import LandscapeContextBank, TabPFNV3DecisionModel

        if feature_extractor is None:
            raise ValueError("TabPFNv3 requires a landscape feature extractor.")
        context_root = args.output_dir / (args.context_experiment or args.experiment_name)
        precomputed_root = args.precomputed_context_root
        if args.feature_extractor == "tabpfn_attention":
            from pfn_cmaes.training.attention_trainer import attention_bank_root

            context_root = attention_bank_root(context_root, feature_extractor.protocol)
            if precomputed_root is not None:
                precomputed_root = attention_bank_root(precomputed_root, feature_extractor.protocol)
        bank_path = precomputed_root / BANK_FILENAME if precomputed_root is not None else None
        bank = LandscapeContextBank(
            context_root,
            dimension=args.dimension,
            excluded_function=args.function_id,
            surrogate_names=list(surrogate_names),
            feature_protocol=feature_extractor.protocol,
            common_evolution_control=common_control_metadata(specs_from_args(args), args.prediction_target),
            ranking_metric=args.ranking_metric,
            context_size=args.context_size,
            precomputed=bank_path,
        )
        if bank_path is not None:
            print(f"[tabpfn_v3] precomputed context: {bank_path}")
        print(f"[tabpfn_v3] context pool={len(bank.x)}, excluded_function={args.function_id}, k={args.context_size}")
        return TabPFNV3DecisionModel(bank, device=args.device, seed=args.seed, n_estimators=args.tabpfn_estimators)

    checkpoint_path = build_checkpoint_path(
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        dimension=args.dimension,
        function_id=args.function_id,
        prediction_target=args.prediction_target,
        ranking_metric=args.ranking_metric,
    )

    if checkpoint_path.exists():
        print(f"[decision_model] loading trained checkpoint: {checkpoint_path}")
        return build_trained_pfn_decision_model(
            checkpoint_path=checkpoint_path,
            surrogate_names=surrogate_names,
            device=args.device,
            prediction_target=args.prediction_target,
            ranking_metric=args.ranking_metric,
            common_evolution_control=common_control_metadata(specs_from_args(args), args.prediction_target),
        )

    if args.prediction_target != "improvement":
        raise FileNotFoundError(
            f"{args.prediction_target} checkpoint not found: {checkpoint_path}. Run --train_decision_model first."
        )
    print("[decision_model] checkpoint not found, falling back to dummy backbone")
    return build_dummy_pfn_decision_model(
        dimension=args.dimension,
        population_size=args.pop_size,
        surrogate_names=surrogate_names,
        seed=args.seed,
        device=args.device,
    )


def build_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    surrogate_specs = specs_from_args(args)
    surrogate_names = [spec.name for spec in surrogate_specs]
    attention_checkpoint = None
    if args.model_type == "tabpfn_v3" and args.feature_extractor == "tabpfn_attention" and not args.generate_dataset:
        from pfn_cmaes.training.attention_trainer import attention_checkpoint_path

        attention_checkpoint = attention_checkpoint_path(
            args.output_dir / (args.context_experiment or args.experiment_name),
            args.dimension,
            args.function_id,
        )
        if not attention_checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing attention encoder {attention_checkpoint}; run --train_decision_model first."
            )
    extractor = (
        LandscapeFeatureExtractor(
            args.feature_extractor,
            project_dir=args.landscape_project_dir,
            device=args.device,
            seed=args.feature_seed,
            attention_checkpoint=attention_checkpoint,
        )
        if args.model_type == "tabpfn_v3"
        else None
    )

    decision_model = build_or_load_decision_model(
        args=args,
        surrogate_names=surrogate_names,
        feature_extractor=extractor,
    )
    if attention_checkpoint is not None and (
        extractor.attention_dimension != args.dimension or extractor.attention_held_out_function != args.function_id
    ):
        raise ValueError("Attention encoder dimension/held-out function mismatch.")

    run_cfg = RunConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        dimension=args.dimension,
        function_id=args.function_id,
        instance_id=args.instances_start,
        max_generations=args.max_generations,
        max_true_evals=args.max_true_evals,
        target_f=None,
        warmup_true_evals=args.warmup_true_evals,
    )

    x0 = np.zeros(args.dimension, dtype=float)
    selection_description = (
        f"fixed-{args.fixed_surrogate}"
        if args.fixed_surrogate is not None
        else f"policy-greedy_{args.ranking_metric}_window-{args.greedy_window}"
        if args.selection_policy == "greedy"
        else f"policy-{args.selection_policy}_selectorseed-{args.selector_seed}"
    )

    return ExperimentConfig(
        run=run_cfg,
        optimizer_backend_cls=PyCMAOptimizerBackend,
        optimizer_kwargs={
            "x0": x0,
            "sigma0": args.sigma0,
            "population_size": args.pop_size,
            "seed": args.seed,
            "inopts": {},
        },
        surrogate_specs=surrogate_specs,
        decision_model=decision_model,
        dataset=DatasetConfig(
            generate_dataset=args.generate_dataset,
            prediction_target=args.prediction_target,
            collect_improvement_labels=args.collect_improvement_labels,
        ),
        logging=LoggingConfig(
            output_dir=args.output_dir,
            enable_coco_postprocessing=not (args.skip_coco_postprocessing or args.no_coco_postprocessing),
            coco_algorithm_info=(
                f"{selection_description}_f-{args.function_id}_d-{args.dimension}_optseed-{args.seed}"
            ),
        ),
        feature_extractor=extractor,
    )


def maybe_train_decision_model(args: argparse.Namespace) -> None:
    if args.model_type == "tabpfn_v3":
        if args.feature_extractor == "tabpfn_attention":
            from pfn_cmaes.training.attention_trainer import train_attention_head

            train_attention_head(
                root=args.output_dir / (args.context_experiment or args.experiment_name),
                dimension=args.dimension,
                held_out_function=args.function_id,
                project_dir=args.landscape_project_dir,
                common_control=common_control_metadata(specs_from_args(args), args.prediction_target),
                device=args.device,
                feature_seed=args.feature_seed,
                seed=args.seed,
                epochs=args.train_epochs,
                batch_size=args.train_batch_size,
                learning_rate=args.train_lr,
                out_dim=args.attention_features,
                hidden_dim=args.train_hidden_dim,
                steps_per_epoch=args.train_steps_per_epoch if args.train_steps_per_epoch > 0 else None,
            )
            return
        print("[tabpfn_v3] No offline training: pretrained weights stay frozen; context is constructed at inference.")
        return
    surrogate_specs = specs_from_args(args)
    surrogate_names = [spec.name for spec in surrogate_specs]

    experiment_root = args.output_dir / args.experiment_name
    pfn_config = PFNDecisionConfig(
        checkpoint_path=None,
        device=args.device,
        max_history=128,
        normalize_targets=True,
        include_ranks=True,
        include_recency=True,
        include_optimizer_features_in_context=True,
        temperature=1.0,
        tie_margin=1e-3,
        scale_inputs=args.pfn_scale_inputs,
        recent_losses=args.pfn_recent_losses,
    )

    training_config = DecisionTrainingConfig(
        prediction_target=args.prediction_target,
        ranking_metric=args.ranking_metric,
        common_evolution_control=common_control_metadata(surrogate_specs, args.prediction_target),
        batch_size=args.train_batch_size,
        epochs=args.train_epochs,
        learning_rate=args.train_lr,
        weight_decay=args.train_weight_decay,
        hidden_dim=args.train_hidden_dim,
        device=args.device,
        max_records=None if args.train_max_records <= 0 else args.train_max_records,
        shuffle_buffer_size=args.train_shuffle_buffer,
        steps_per_epoch=None if args.train_steps_per_epoch <= 0 else args.train_steps_per_epoch,
        seed=args.seed,
        cache_samples=args.train_cache_samples,
    )

    train_decision_model(
        experiment_root=experiment_root,
        target_dimension=args.dimension,
        held_out_function_id=args.function_id,
        surrogate_names=surrogate_names,
        pfn_config=pfn_config,
        training_config=training_config,
    )


def maybe_run_coco_postprocessing(
    *,
    config: ExperimentConfig,
    runner: CocoExperimentRunner,
) -> None:
    if config.dataset.generate_dataset:
        return
    if not config.logging.enable_coco_observer:
        return
    if not config.logging.enable_coco_postprocessing:
        return

    result_folder = runner.get_coco_result_folder_path()
    if result_folder is None:
        return

    try:
        import cocopp
    except ImportError as exc:
        raise ImportError(
            "cocopp is required for COCO HTML postprocessing. Install it with: python -m pip install cocopp"
        ) from exc

    output_dir = (
        Path(config.logging.output_dir) / config.run.experiment_name / config.logging.coco_postprocess_output_dirname
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # cocopp.main supports command-line style invocation and generates HTML output
    import webbrowser

    original_open = webbrowser.open
    original_open_new = getattr(webbrowser, "open_new", None)
    original_open_new_tab = getattr(webbrowser, "open_new_tab", None)

    try:
        webbrowser.open = lambda *args, **kwargs: False
        if original_open_new is not None:
            webbrowser.open_new = lambda *args, **kwargs: False
        if original_open_new_tab is not None:
            webbrowser.open_new_tab = lambda *args, **kwargs: False

        cocopp.main(
            [
                "-o",
                str(output_dir),
                str(result_folder),
            ]
        )
    finally:
        webbrowser.open = original_open
        if original_open_new is not None:
            webbrowser.open_new = original_open_new
        if original_open_new_tab is not None:
            webbrowser.open_new_tab = original_open_new_tab

    print(f"[cocopp] HTML report written to: {output_dir}")


def main() -> None:
    args = parse_args()

    if args.train_decision_model:
        maybe_train_decision_model(args)
        return

    config = build_experiment_config(args)
    runner = CocoExperimentRunner(config)
    summaries = runner.run_instances(range(args.instances_start, args.instances_end + 1))

    maybe_run_coco_postprocessing(
        config=config,
        runner=runner,
    )

    for summary in summaries:
        print(
            f"run={summary.run_id} "
            f"generations={summary.generations} "
            f"true_evals={summary.true_evaluations} "
            f"best_y={summary.best_y:.6e}"
        )


if __name__ == "__main__":
    main()
