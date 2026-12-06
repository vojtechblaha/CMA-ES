from __future__ import annotations

from dataclasses import dataclass


DATASET_KEYS = ("coco-noiseless", "coco-noisy", "synthetic")

# Forecast horizons are measured in objective evaluations per problem dimension.
FUTURE_IMPROVEMENT_HORIZONS_D = (5, 10, 20, 50, 100)
# Fixed, dimensionless thresholds on improvement / robust scale of the observed prefix.
# Classes: negligible, small, medium, large.
FUTURE_IMPROVEMENT_CLASS_THRESHOLDS = (1e-4, 1e-2, 1e-1)
FUTURE_IMPROVEMENT_CLASS_NAMES = (
    "negligible_<1e-4",
    "small_1e-4_to_1e-2",
    "medium_1e-2_to_1e-1",
    "large_>=1e-1",
)
FUTURE_IMPROVEMENT_TARGET_VERSION = 1


@dataclass(frozen=True)
class TargetSpec:
    name: str
    task: str  # "binary", "multiclass", or "regression"
    n_classes: int | None = None
    description: str | None = None
    class_names: tuple[str, ...] | None = None
    category: str = "landscape_property"

    def __post_init__(self) -> None:
        if self.task not in {"binary", "multiclass", "regression"}:
            raise ValueError(f"Unsupported target task {self.task!r}")
        if self.task == "binary" and self.n_classes is None:
            object.__setattr__(self, "n_classes", 2)
        if self.task == "multiclass" and (self.n_classes is None or self.n_classes < 2):
            raise ValueError("multiclass targets require n_classes >= 2")
        if self.class_names is not None and self.n_classes is not None and len(self.class_names) != self.n_classes:
            raise ValueError("class_names length must equal n_classes")


def future_improvement_regression_name(horizon_d: int) -> str:
    return f"future_improvement_log10_{int(horizon_d)}d"


def future_improvement_class_name(horizon_d: int) -> str:
    return f"future_improvement_class_{int(horizon_d)}d"


_COCO_BASE_TARGET_SPECS = (
    TargetSpec("group", "multiclass", 5, "BBOB landscape-function group."),
    TargetSpec("is_separable_group", "binary", 2, "Whether the function belongs to the separable BBOB group."),
    TargetSpec("is_multimodal_group", "binary", 2, "Whether the function belongs to a multimodal BBOB group."),
    TargetSpec("has_weak_global_structure", "binary", 2, "Whether the BBOB group has weak global structure."),
    TargetSpec(
        "is_high_conditioning_unimodal_group", "binary", 2,
        "Whether the function belongs to the high-conditioning unimodal BBOB group.",
    ),
)

_COCO_FUTURE_TARGET_SPECS = tuple(
    spec
    for horizon in FUTURE_IMPROVEMENT_HORIZONS_D
    for spec in (
        TargetSpec(
            future_improvement_regression_name(horizon),
            "regression",
            description=(
                f"log10(1 + normalized best-objective improvement) over the next {horizon}*d evaluations; "
                "normalized by a robust scale computed only from the observed prefix."
            ),
            category="future_optimization",
        ),
        TargetSpec(
            future_improvement_class_name(horizon),
            "multiclass",
            4,
            description=(
                f"Four-level class of normalized best-objective improvement over the next {horizon}*d evaluations."
            ),
            class_names=FUTURE_IMPROVEMENT_CLASS_NAMES,
            category="future_optimization",
        ),
    )
)

COCO_TARGET_SPECS = _COCO_BASE_TARGET_SPECS + _COCO_FUTURE_TARGET_SPECS

SYNTHETIC_TARGET_SPECS = (
    TargetSpec("is_separable", "binary", 2),
    TargetSpec("has_multimodal_component", "binary", 2),
    TargetSpec("has_rugged_component", "binary", 2),
    TargetSpec("has_noise", "binary", 2),
    TargetSpec("log10_quadratic_conditioning", "regression"),
    TargetSpec("interaction_strength", "regression"),
    TargetSpec("multimodality_strength", "regression"),
    TargetSpec("multimodality_frequency", "regression"),
    TargetSpec("ruggedness", "regression"),
    TargetSpec("noise_std", "regression"),
    TargetSpec("effective_dimensionality_fraction", "regression"),
    TargetSpec("global_structure_strength", "regression"),
    TargetSpec("funnel_bias_strength", "regression"),
)


def target_specs_for_dataset(dataset: str) -> tuple[TargetSpec, ...]:
    if dataset in {"coco-noiseless", "coco-noisy"}:
        return COCO_TARGET_SPECS
    if dataset == "synthetic":
        return SYNTHETIC_TARGET_SPECS
    raise ValueError(f"Unknown dataset {dataset!r}. Choices: {', '.join(DATASET_KEYS)}")
