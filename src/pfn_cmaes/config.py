from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Type

from .interfaces import DecisionModel, EvolutionControl, OptimizerBackend, SurrogateModel

if TYPE_CHECKING:
    from .landscape_features import LandscapeFeatureExtractor


@dataclass(slots=True)
class SurrogateSpec:
    """Factory configuration for one surrogate + evolution control pair."""

    name: str
    surrogate_cls: Type[SurrogateModel]
    evolution_control_cls: Type[EvolutionControl]
    surrogate_kwargs: Dict[str, Any] = field(default_factory=dict)
    evolution_control_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DatasetConfig:
    generate_dataset: bool = False
    flush_every: int = 10
    metric_eps: float = 1e-12
    metric_clip_value: float = 5.0
    keep_full_history_in_records: bool = True
    prediction_target: str = "improvement"
    collect_improvement_labels: bool = False


@dataclass(slots=True)
class LoggingConfig:
    output_dir: Path = Path("results")
    save_jsonl_logs: bool = True
    save_dataset_jsonl: bool = True
    save_numpy_snapshots: bool = False

    # COCO logging / postprocessing
    enable_coco_observer: bool = True
    enable_coco_postprocessing: bool = True
    coco_result_folder: str | None = None
    coco_algorithm_name: str | None = None
    coco_algorithm_info: str | None = None
    coco_postprocess_output_dirname: str = "cocopp"


@dataclass(slots=True)
class RunConfig:
    experiment_name: str
    seed: int
    dimension: int
    function_id: int
    instance_id: int
    max_generations: int
    max_true_evals: int
    target_f: Optional[float] = None
    warmup_true_evals: int = 0

    def __post_init__(self) -> None:
        if self.warmup_true_evals < 0:
            raise ValueError("warmup_true_evals must be non-negative.")


@dataclass(slots=True)
class ExperimentConfig:
    run: RunConfig
    optimizer_backend_cls: Type[OptimizerBackend]
    optimizer_kwargs: Dict[str, Any]
    surrogate_specs: list[SurrogateSpec]
    decision_model: DecisionModel
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    feature_extractor: LandscapeFeatureExtractor | None = None
