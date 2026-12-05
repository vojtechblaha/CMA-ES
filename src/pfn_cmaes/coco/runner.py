from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable

import cocoex

from ..config import ExperimentConfig
from ..experiment import PFNSurrogateExperiment
from ..types import RunSummary
from .objectives import CocoProblemWrapper


def coco_safe_token(value: str, max_length: int) -> str:
    """Return a short, whitespace-free value for COCO observer options."""
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in str(value))
    if not safe:
        raise ValueError("COCO observer option values must not be empty.")
    return safe[:max_length]


class CocoExperimentRunner:
    """Runs the PFN-surrogate experiment over selected COCO instances."""

    def __init__(self, base_config: ExperimentConfig):
        self.base_config = base_config

    def _build_observer(self) -> cocoex.Observer | None:
        logging_cfg = self.base_config.logging
        run_cfg = self.base_config.run
        dataset_mode = self.base_config.dataset.generate_dataset

        # Only benchmark with COCO observer in testing mode
        if dataset_mode:
            return None
        if not logging_cfg.enable_coco_observer:
            return None

        result_folder = coco_safe_token(
            logging_cfg.coco_result_folder
            or f"{run_cfg.experiment_name}_bbob_dim{run_cfg.dimension}_f{run_cfg.function_id}",
            max_length=80,
        )
        algorithm_name = coco_safe_token(
            logging_cfg.coco_algorithm_name or f"pfn_cmaes_{run_cfg.experiment_name}",
            max_length=40,
        )
        algorithm_info = coco_safe_token(
            logging_cfg.coco_algorithm_info
            or f"surrogate_cmaes_f-{run_cfg.function_id}_d-{run_cfg.dimension}_seed-{run_cfg.seed}",
            max_length=80,
        )

        observer_options = (
            f"result_folder: {result_folder} algorithm_name: {algorithm_name} algorithm_info: {algorithm_info}"
        )

        return cocoex.Observer("bbob", observer_options)

    def run_instances(self, instance_ids: Iterable[int]) -> list[RunSummary]:
        run_cfg = self.base_config.run
        summaries: list[RunSummary] = []
        observer = self._build_observer()

        instances_list = list(instance_ids)
        if len(instances_list) == 1:
            instances_str = str(instances_list[0])
        else:
            instances_str = f"{min(instances_list)}-{max(instances_list)}"

        suite = cocoex.Suite(
            "bbob",
            f"instances: {instances_str}",
            f"dimensions: {run_cfg.dimension} function_indices: {run_cfg.function_id}",
        )

        for problem in suite:
            current_instance_id = problem.id_instance

            wrapped_problem = CocoProblemWrapper(problem)
            if observer is not None:
                wrapped_problem = wrapped_problem.observe_with(observer)

            cfg = replace(
                self.base_config,
                run=replace(self.base_config.run, instance_id=current_instance_id),
            )
            experiment = PFNSurrogateExperiment(cfg)
            summary = experiment.run(wrapped_problem)
            summaries.append(summary)

        return summaries

    def get_coco_result_folder_path(self) -> Path | None:
        logging_cfg = self.base_config.logging
        if self.base_config.dataset.generate_dataset:
            return None
        if not logging_cfg.enable_coco_observer:
            return None

        run = self.base_config.run
        result_folder = coco_safe_token(
            logging_cfg.coco_result_folder or f"{run.experiment_name}_bbob_dim{run.dimension}_f{run.function_id}",
            max_length=80,
        )

        # cocoex writes results under exdata/
        exdata_dir = Path("exdata")
        if not exdata_dir.exists():
            return None

        # Observer may append suffixes like -0001, -0002 if folder already exists.
        candidates = sorted(exdata_dir.glob(f"{result_folder}*"))
        if not candidates:
            return exdata_dir / result_folder

        # Pick the most recently modified matching result directory.
        candidates = [p for p in candidates if p.is_dir()]
        if not candidates:
            return exdata_dir / result_folder

        return max(candidates, key=lambda p: p.stat().st_mtime)
