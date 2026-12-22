from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from ..decision.pfn_model import PFNDecisionConfig, PFNStateFeaturizer
from ..decision.recent_accuracy import RecentLosses
from ..ranking import (
    MATCHED_CONTROL,
    MATCHED_IMPROVEMENT_TARGETS,
    MATCHED_UTILITY_PROTOCOL,
    PREDICTION_TARGETS,
    RANKING_METRICS,
    REGRESSION_TARGETS,
    checkpoint_filename,
    improvement_losses,
    ranking_distance,
    validate_ranks,
)
from ..stubs.decision_models import PFNBackboneConfig, SetConditionedPFNBackbone
from ..types import GenerationState


def _is_finite_scalar(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        value = float(x)
    except Exception:
        return default
    return value if np.isfinite(value) else default


def _is_valid_record(
    record: dict[str, Any],
    surrogate_names: Sequence[str],
    prediction_target: str = "improvement",
) -> bool:
    if prediction_target in MATCHED_IMPROVEMENT_TARGETS:
        metadata = record.get("metadata", {})
        labels = metadata.get("matched_improvement", {})
        if (
            not _is_valid_record(record, surrogate_names, "ranking")
            or labels.get("protocol") != MATCHED_UTILITY_PROTOCOL
            or labels.get("eligible") is not True
            or metadata.get("common_evolution_control") != MATCHED_CONTROL
            or tuple(record.get("surrogate_scores", {})) != tuple(surrogate_names)
        ):
            return False
    elif record.get("prediction_target", "improvement") != prediction_target:
        return False
    history_x = np.asarray(record.get("history_x", []), dtype=np.float32)
    history_y = np.asarray(record.get("history_y", []), dtype=np.float32)
    candidate_x = np.asarray(record.get("candidate_x", []), dtype=np.float32)
    incumbent_x = np.asarray(record.get("incumbent_x", []), dtype=np.float32)
    dimension = int(record.get("dimension", 0))
    surrogate_scores = record.get("surrogate_scores", {})

    if history_x.ndim != 2:
        return False
    if history_y.ndim != 1:
        return False
    if candidate_x.ndim != 2:
        return False
    if len(history_x) != len(history_y):
        return False
    if len(history_y) == 0:
        return False
    if history_x.shape[1] != dimension:
        return False
    if candidate_x.shape[1] != dimension:
        return False
    if incumbent_x.ndim != 1 or len(incumbent_x) != dimension:
        return False
    if not _is_finite_scalar(record.get("incumbent_y", np.nan)):
        return False
    if prediction_target == "ranking":
        try:
            validate_ranks(record["true_ranks"], len(candidate_x))
            if set(record["surrogate_ranks"]) != set(surrogate_names):
                return False
            for name in surrogate_names:
                validate_ranks(record["surrogate_ranks"][name], len(candidate_x))
        except (KeyError, TypeError, ValueError):
            return False
        return True
    if not isinstance(surrogate_scores, dict):
        return False

    for name in surrogate_names:
        if name not in surrogate_scores:
            return False
        if not _is_finite_scalar(surrogate_scores[name]):
            return False
        if prediction_target in MATCHED_IMPROVEMENT_TARGETS and float(surrogate_scores[name]) < 0:
            return False

    return True


def _build_multilabel_targets(
    surrogate_scores: dict[str, float],
    surrogate_names: Sequence[str],
    *,
    comparable_margin: float = 0.10,
    min_positive: int = 1,
) -> np.ndarray:
    scores = np.asarray(
        [_safe_float(surrogate_scores[name]) for name in surrogate_names],
        dtype=np.float32,
    )

    best = float(np.max(scores))
    worst = float(np.min(scores))
    spread = best - worst

    if spread < 1e-12:
        labels = np.ones_like(scores, dtype=np.float32)
    else:
        threshold = comparable_margin * spread
        labels = ((best - scores) <= threshold).astype(np.float32)

    if int(labels.sum()) < min_positive:
        labels[int(np.argmax(scores))] = 1.0

    return labels.astype(np.float32)


@dataclass(slots=True)
class DecisionTrainingConfig:
    batch_size: int = 32
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    hidden_dim: int = 128
    device: str = "cpu"
    checkpoint_dirname: str = "models"
    max_records: int | None = None
    shuffle_buffer_size: int = 4096
    steps_per_epoch: int | None = None
    seed: int = 0
    # Featurize once and keep samples in RAM; the shuffle and batches stay identical to streaming.
    cache_samples: bool = False

    comparable_margin: float = 0.10
    min_positive_labels: int = 1
    positive_class_weight: float = 1.0
    print_class_stats: bool = True
    prediction_target: str = "improvement"
    ranking_metric: str = "kendall"
    common_evolution_control: dict | None = None

    def __post_init__(self) -> None:
        if self.prediction_target not in PREDICTION_TARGETS:
            raise ValueError(f"Unknown prediction target: {self.prediction_target!r}")
        if self.ranking_metric not in RANKING_METRICS:
            raise ValueError(f"Unknown ranking metric: {self.ranking_metric!r}")


def _build_targets(
    record: dict[str, Any], surrogate_names: Sequence[str], config: DecisionTrainingConfig
) -> np.ndarray:
    if config.prediction_target == "ranking":
        return np.asarray(
            [
                ranking_distance(record["true_ranks"], record["surrogate_ranks"][name], config.ranking_metric)
                for name in surrogate_names
            ],
            dtype=np.float32,
        )
    if config.prediction_target == "improvement_mse":
        return improvement_losses([record["surrogate_scores"][name] for name in surrogate_names]).astype(np.float32)
    return _build_multilabel_targets(
        surrogate_scores=record["surrogate_scores"],
        surrogate_names=surrogate_names,
        comparable_margin=config.comparable_margin,
        min_positive=config.min_positive_labels,
    )


TrainingSample = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _record_to_training_sample(
    record: dict[str, Any],
    *,
    surrogate_names: Sequence[str],
    featurizer: PFNStateFeaturizer,
    training_config: DecisionTrainingConfig,
) -> TrainingSample:
    state = GenerationState(
        generation_index=int(record["generation_index"]),
        evaluated_history_x=np.asarray(record["history_x"], dtype=np.float64),
        evaluated_history_y=np.asarray(record["history_y"], dtype=np.float64),
        candidate_x=np.asarray(record["candidate_x"], dtype=np.float64),
        incumbent_x=np.asarray(record["incumbent_x"], dtype=np.float64),
        incumbent_y=float(record["incumbent_y"]),
        optimizer_state=dict(record["optimizer_state"]),
        metadata=dict(record.get("metadata", {})),
    )

    context_x, context_y, candidate_x, action_ids, _ = featurizer.build(
        state=state,
        surrogate_names=list(surrogate_names),
    )

    target_labels = _build_targets(record, surrogate_names, training_config)

    return context_x, context_y, candidate_x, action_ids, target_labels


def _iter_valid_training_records(
    *,
    experiment_root: Path,
    target_dimension: int,
    held_out_function_id: int,
    surrogate_names: Sequence[str],
    max_records: int | None = None,
    prediction_target: str = "improvement",
    common_evolution_control: dict | None = None,
    recent_loss_metric: str | None = None,
) -> Iterator[dict[str, Any]]:
    yielded = 0
    skipped_invalid = 0

    for dataset_file in find_dataset_files(experiment_root):
        recent = None
        if recent_loss_metric is not None:
            recent = RecentLosses(dataset_file.parent.name, surrogate_names, recent_loss_metric)
        with dataset_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                rec = json.loads(line)

                if int(rec["dimension"]) != target_dimension:
                    continue
                if int(rec["function_id"]) == held_out_function_id:
                    continue
                if recent is not None:  # before any skip: later generations need every earlier one
                    rec.setdefault("metadata", {})["recent_losses"] = recent.features()
                    recent.update(rec)

                if not _is_valid_record(rec, surrogate_names, prediction_target):
                    if prediction_target in MATCHED_IMPROVEMENT_TARGETS and rec.get("history_y"):
                        raise ValueError(f"Invalid or missing matched utility labels: {dataset_file}")
                    skipped_invalid += 1
                    continue
                if prediction_target != "improvement" and common_evolution_control is not None:
                    if rec.get("metadata", {}).get("common_evolution_control") != common_evolution_control:
                        raise ValueError(
                            f"Dataset evolution control does not match training configuration: {dataset_file}"
                        )

                yield rec
                yielded += 1

                if max_records is not None and yielded >= max_records:
                    print(
                        f"[train_decision_model] streamed {yielded} valid records (skipped_invalid={skipped_invalid})"
                    )
                    return

    print(f"[train_decision_model] streamed {yielded} valid records (skipped_invalid={skipped_invalid})")


def _shuffle_buffered(
    samples: Iterator[TrainingSample],
    *,
    buffer_size: int,
    seed: int,
) -> Iterator[TrainingSample]:
    if buffer_size <= 1:
        yield from samples
        return

    rng = random.Random(seed)
    buffer: list[TrainingSample] = []

    for sample in samples:
        if len(buffer) < buffer_size:
            buffer.append(sample)
            continue

        idx = rng.randrange(len(buffer))
        yield buffer[idx]
        buffer[idx] = sample

    rng.shuffle(buffer)
    yield from buffer


class StreamingDecisionTrainingDataset(IterableDataset):
    """
    Streams JSONL records and featurizes them on demand.

    Each yielded sample contains:
    - context_x
    - context_y
    - candidate_x
    - action_ids
    - multilabel improvement targets or continuous ranking distances
    """

    def __init__(
        self,
        *,
        experiment_root: Path,
        target_dimension: int,
        held_out_function_id: int,
        surrogate_names: Sequence[str],
        pfn_config: PFNDecisionConfig,
        training_config: DecisionTrainingConfig,
        epoch: int,
        cached_samples: list[TrainingSample] | None = None,
    ) -> None:
        self.cached_samples = cached_samples
        self.experiment_root = experiment_root
        self.target_dimension = int(target_dimension)
        self.held_out_function_id = int(held_out_function_id)
        self.surrogate_names = list(surrogate_names)
        self.featurizer = PFNStateFeaturizer(pfn_config)
        self.recent_loss_metric = training_config.ranking_metric if pfn_config.recent_losses else None
        self.training_config = training_config
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[TrainingSample]:
        samples = iter(self.cached_samples) if self.cached_samples is not None else self.unshuffled_samples()
        yield from _shuffle_buffered(
            samples,
            buffer_size=self.training_config.shuffle_buffer_size,
            seed=self.training_config.seed + self.epoch,
        )

    def unshuffled_samples(self) -> Iterator[TrainingSample]:
        records = _iter_valid_training_records(
            experiment_root=self.experiment_root,
            target_dimension=self.target_dimension,
            held_out_function_id=self.held_out_function_id,
            surrogate_names=self.surrogate_names,
            max_records=self.training_config.max_records,
            prediction_target=self.training_config.prediction_target,
            common_evolution_control=self.training_config.common_evolution_control,
            recent_loss_metric=self.recent_loss_metric,
        )
        for record in records:
            yield _record_to_training_sample(
                record,
                surrogate_names=self.surrogate_names,
                featurizer=self.featurizer,
                training_config=self.training_config,
            )


def collate_variable_set_batch(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    context_x_list, context_y_list, candidate_x_list, action_ids_list, target_list = zip(*batch)

    batch_size = len(batch)
    max_ctx_len = max(cx.shape[0] for cx in context_x_list)
    max_cand_len = max(kx.shape[0] for kx in candidate_x_list)
    context_dim = context_x_list[0].shape[1]
    candidate_dim = candidate_x_list[0].shape[1]
    num_actions = action_ids_list[0].shape[0]

    context_x = np.zeros((batch_size, max_ctx_len, context_dim), dtype=np.float32)
    context_y = np.zeros((batch_size, max_ctx_len, 1), dtype=np.float32)
    context_mask = np.zeros((batch_size, max_ctx_len), dtype=np.float32)

    candidate_x = np.zeros((batch_size, max_cand_len, candidate_dim), dtype=np.float32)
    candidate_mask = np.zeros((batch_size, max_cand_len), dtype=np.float32)

    action_ids = np.zeros((batch_size, num_actions), dtype=np.int64)
    targets = np.zeros((batch_size, num_actions), dtype=np.float32)

    for i, (cx, cy, kx, aids, tgt) in enumerate(batch):
        n_ctx = cx.shape[0]
        n_cand = kx.shape[0]

        if n_ctx > 0:
            context_x[i, :n_ctx] = cx
            context_y[i, :n_ctx] = cy
            context_mask[i, :n_ctx] = 1.0

        if n_cand > 0:
            candidate_x[i, :n_cand] = kx
            candidate_mask[i, :n_cand] = 1.0

        action_ids[i] = aids
        targets[i] = tgt

    return (
        torch.from_numpy(context_x),
        torch.from_numpy(context_y),
        torch.from_numpy(context_mask),
        torch.from_numpy(candidate_x),
        torch.from_numpy(candidate_mask),
        torch.from_numpy(action_ids),
        torch.from_numpy(targets),
    )


def find_dataset_files(experiment_root: Path) -> list[Path]:
    return sorted(experiment_root.glob("f*_i*_d*_s*/dataset.jsonl"))


def load_training_records(
    experiment_root: Path,
    *,
    target_dimension: int,
    held_out_function_id: int,
    surrogate_names: Sequence[str],
    max_records: int | None = None,
    prediction_target: str = "improvement",
    common_evolution_control: dict | None = None,
) -> list[dict[str, Any]]:
    return list(
        _iter_valid_training_records(
            experiment_root=experiment_root,
            target_dimension=target_dimension,
            held_out_function_id=held_out_function_id,
            surrogate_names=surrogate_names,
            max_records=max_records,
            prediction_target=prediction_target,
            common_evolution_control=common_evolution_control,
        )
    )


def infer_model_dims_from_records(
    records: list[dict[str, Any]],
    surrogate_names: Sequence[str],
    pfn_config: PFNDecisionConfig,
) -> tuple[int, int]:
    if not records:
        raise ValueError("Cannot infer PFN dimensions from an empty record list.")

    sample = records[0]
    state = GenerationState(
        generation_index=int(sample["generation_index"]),
        evaluated_history_x=np.asarray(sample["history_x"], dtype=np.float32),
        evaluated_history_y=np.asarray(sample["history_y"], dtype=np.float32),
        candidate_x=np.asarray(sample["candidate_x"], dtype=np.float32),
        incumbent_x=np.asarray(sample["incumbent_x"], dtype=np.float32),
        incumbent_y=float(sample["incumbent_y"]),
        optimizer_state=dict(sample["optimizer_state"]),
        metadata=dict(sample.get("metadata", {})),
    )

    featurizer = PFNStateFeaturizer(pfn_config)
    context_x, _, candidate_x, _, _ = featurizer.build(
        state=state,
        surrogate_names=list(surrogate_names),
    )
    return int(context_x.shape[1]), int(candidate_x.shape[1])


def build_checkpoint_path(
    experiment_root: Path,
    *,
    dimension: int,
    held_out_function_id: int,
    dirname: str,
    prediction_target: str = "improvement",
    ranking_metric: str = "kendall",
) -> Path:
    model_dir = experiment_root / dirname
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / checkpoint_filename(dimension, held_out_function_id, prediction_target, ranking_metric)


def _print_target_statistics(
    records: Sequence[dict[str, Any]],
    surrogate_names: Sequence[str],
    training_config: DecisionTrainingConfig,
) -> None:
    positive_counts = {name: 0 for name in surrogate_names}
    oracle_counts = {name: 0 for name in surrogate_names}

    for rec in records:
        scores = rec["surrogate_scores"]
        labels = _build_multilabel_targets(
            surrogate_scores=scores,
            surrogate_names=surrogate_names,
            comparable_margin=training_config.comparable_margin,
            min_positive=training_config.min_positive_labels,
        )

        best_idx = int(np.argmax(np.asarray([float(scores[name]) for name in surrogate_names], dtype=np.float32)))
        oracle_counts[surrogate_names[best_idx]] += 1

        for name, label in zip(surrogate_names, labels, strict=True):
            positive_counts[name] += int(label > 0.5)

    print("[train_decision_model] oracle best counts:")
    for name in surrogate_names:
        print(f"  - {name}: {oracle_counts[name]}")

    print("[train_decision_model] multi-label positive counts:")
    for name in surrogate_names:
        print(f"  - {name}: {positive_counts[name]}")


def _print_streaming_target_statistics(
    *,
    experiment_root: Path,
    target_dimension: int,
    held_out_function_id: int,
    surrogate_names: Sequence[str],
    training_config: DecisionTrainingConfig,
) -> None:
    positive_counts = {name: 0 for name in surrogate_names}
    oracle_counts = {name: 0 for name in surrogate_names}
    total = 0

    for rec in _iter_valid_training_records(
        experiment_root=experiment_root,
        target_dimension=target_dimension,
        held_out_function_id=held_out_function_id,
        surrogate_names=surrogate_names,
        max_records=training_config.max_records,
        prediction_target=training_config.prediction_target,
        common_evolution_control=training_config.common_evolution_control,
    ):
        if training_config.prediction_target in REGRESSION_TARGETS:
            distances = _build_targets(rec, surrogate_names, training_config)
            oracle_counts[surrogate_names[int(np.argmin(distances))]] += 1
            total += 1
            continue
        scores = rec["surrogate_scores"]
        labels = _build_multilabel_targets(
            surrogate_scores=scores,
            surrogate_names=surrogate_names,
            comparable_margin=training_config.comparable_margin,
            min_positive=training_config.min_positive_labels,
        )

        best_idx = int(np.argmax(np.asarray([float(scores[name]) for name in surrogate_names], dtype=np.float32)))
        oracle_counts[surrogate_names[best_idx]] += 1

        for name, label in zip(surrogate_names, labels, strict=True):
            positive_counts[name] += int(label > 0.5)

        total += 1

    print(f"[train_decision_model] target statistics from {total} streamed records:")
    print("[train_decision_model] oracle best counts:")
    for name in surrogate_names:
        print(f"  - {name}: {oracle_counts[name]}")

    if training_config.prediction_target in REGRESSION_TARGETS:
        print(f"[train_decision_model] regression target: {training_config.prediction_target} (lower is better)")
        return
    print("[train_decision_model] multi-label positive counts:")
    for name in surrogate_names:
        print(f"  - {name}: {positive_counts[name]}")


def _first_valid_training_record(
    *,
    experiment_root: Path,
    target_dimension: int,
    held_out_function_id: int,
    surrogate_names: Sequence[str],
    prediction_target: str = "improvement",
    common_evolution_control: dict | None = None,
    recent_loss_metric: str | None = None,
) -> dict[str, Any]:
    for record in _iter_valid_training_records(
        experiment_root=experiment_root,
        target_dimension=target_dimension,
        held_out_function_id=held_out_function_id,
        surrogate_names=surrogate_names,
        max_records=1,
        prediction_target=prediction_target,
        common_evolution_control=common_evolution_control,
        recent_loss_metric=recent_loss_metric,
    ):
        return record

    raise ValueError(
        f"No training records found for dimension={target_dimension} "
        f"excluding function_id={held_out_function_id} in {experiment_root}."
    )


def train_decision_model(
    *,
    experiment_root: Path,
    target_dimension: int,
    held_out_function_id: int,
    surrogate_names: Sequence[str],
    pfn_config: PFNDecisionConfig,
    training_config: DecisionTrainingConfig,
) -> Path:
    # Seed initialization, dropout, and DataLoader RNG, not only streaming shuffle.
    torch.manual_seed(training_config.seed)
    first_record = _first_valid_training_record(
        experiment_root=experiment_root,
        target_dimension=target_dimension,
        held_out_function_id=held_out_function_id,
        surrogate_names=surrogate_names,
        prediction_target=training_config.prediction_target,
        common_evolution_control=training_config.common_evolution_control,
        recent_loss_metric=training_config.ranking_metric if pfn_config.recent_losses else None,
    )

    if training_config.print_class_stats:
        _print_streaming_target_statistics(
            experiment_root=experiment_root,
            target_dimension=target_dimension,
            held_out_function_id=held_out_function_id,
            surrogate_names=surrogate_names,
            training_config=training_config,
        )

    context_dim, candidate_dim = infer_model_dims_from_records(
        records=[first_record],
        surrogate_names=surrogate_names,
        pfn_config=pfn_config,
    )

    device = torch.device(training_config.device)
    backbone = SetConditionedPFNBackbone(
        context_dim=context_dim,
        candidate_dim=candidate_dim,
        config=PFNBackboneConfig(
            hidden_dim=training_config.hidden_dim,
            num_heads=8,
            num_context_layers=4,
            num_candidate_layers=2,
            num_action_layers=2,
            ff_multiplier=4,
            dropout=0.1,
            activation="gelu",
            use_type_embeddings=True,
            max_action_tokens=max(64, len(surrogate_names)),
        ),
    ).to(device)

    optimizer = torch.optim.Adam(
        backbone.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    pos_weight = torch.full(
        (len(surrogate_names),),
        fill_value=float(training_config.positive_class_weight),
        dtype=torch.float32,
        device=device,
    )
    criterion = (
        nn.MSELoss()
        if training_config.prediction_target in REGRESSION_TARGETS
        else nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    )

    dataset_kwargs = dict(
        experiment_root=experiment_root,
        target_dimension=target_dimension,
        held_out_function_id=held_out_function_id,
        surrogate_names=surrogate_names,
        pfn_config=pfn_config,
        training_config=training_config,
    )
    cached = None
    if training_config.cache_samples:
        cached = list(StreamingDecisionTrainingDataset(**dataset_kwargs, epoch=0).unshuffled_samples())
        print(f"[train_decision_model] cached {len(cached)} featurized samples in memory")

    backbone.train()
    for epoch in range(training_config.epochs):
        dataset = StreamingDecisionTrainingDataset(**dataset_kwargs, epoch=epoch, cached_samples=cached)
        loader = DataLoader(
            dataset,
            batch_size=training_config.batch_size,
            collate_fn=collate_variable_set_batch,
        )

        epoch_loss = 0.0
        num_batches = 0

        for (
            context_x,
            context_y,
            context_mask,
            candidate_x,
            candidate_mask,
            action_ids,
            targets,
        ) in loader:
            context_x = context_x.to(device)
            context_y = context_y.to(device)
            context_mask = context_mask.to(device)
            candidate_x = candidate_x.to(device)
            candidate_mask = candidate_mask.to(device)
            action_ids = action_ids.to(device)
            targets = targets.to(device)

            logits = backbone(
                context_x=context_x,
                context_y=context_y,
                candidate_x=candidate_x,
                action_ids=action_ids,
                context_mask=context_mask,
                candidate_mask=candidate_mask,
            )

            outputs = torch.sigmoid(logits) if training_config.prediction_target in REGRESSION_TARGETS else logits
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            num_batches += 1

            if training_config.steps_per_epoch is not None and num_batches >= training_config.steps_per_epoch:
                break

        if num_batches == 0:
            raise ValueError(
                f"No training batches produced for dimension={target_dimension} "
                f"excluding function_id={held_out_function_id} in {experiment_root}."
            )

        mean_loss = epoch_loss / max(num_batches, 1)
        print(
            f"[train_decision_model] epoch={epoch + 1}/{training_config.epochs} "
            f"batches={num_batches} loss={mean_loss:.6f}"
        )

    checkpoint_path = build_checkpoint_path(
        experiment_root=experiment_root,
        dimension=target_dimension,
        held_out_function_id=held_out_function_id,
        dirname=training_config.checkpoint_dirname,
        prediction_target=training_config.prediction_target,
        ranking_metric=training_config.ranking_metric,
    )

    torch.save(
        {
            "model_state_dict": backbone.state_dict(),
            "context_dim": context_dim,
            "candidate_dim": candidate_dim,
            "surrogate_names": list(surrogate_names),
            "dimension": target_dimension,
            "held_out_function_id": held_out_function_id,
            "training_seed": training_config.seed,
            "prediction_target": training_config.prediction_target,
            "ranking_metric": training_config.ranking_metric
            if training_config.prediction_target == "ranking"
            else None,
            "common_evolution_control": training_config.common_evolution_control,
            "training_mode": (
                "improvement_mse"
                if training_config.prediction_target == "improvement_mse"
                else "ranking_mse"
                if training_config.prediction_target == "ranking"
                else "multilabel_bce"
            ),
            "target_construction": {
                "ranking_metric": training_config.ranking_metric,
                "ranking_encoding": "one_based_average_rank_per_candidate",
                "output_transform": "sigmoid",
                "loss": "mse",
            }
            if training_config.prediction_target == "ranking"
            else {
                "comparable_margin": training_config.comparable_margin,
                "min_positive_labels": training_config.min_positive_labels,
                **(
                    {
                        "utility_protocol": MATCHED_UTILITY_PROTOCOL,
                        "normalization": "one_minus_state_minmax"
                        if training_config.prediction_target == "improvement_mse"
                        else "best_spread_margin",
                        "all_equal_target": 0.0 if training_config.prediction_target == "improvement_mse" else 1.0,
                        "output_transform": "sigmoid"
                        if training_config.prediction_target == "improvement_mse"
                        else "identity_logits",
                        "loss": "mse" if training_config.prediction_target == "improvement_mse" else "bce_with_logits",
                    }
                    if training_config.prediction_target in MATCHED_IMPROVEMENT_TARGETS
                    else {}
                ),
            },
            "pfn_config": {
                "prediction_target": training_config.prediction_target,
                "ranking_metric": training_config.ranking_metric,
                "device": pfn_config.device,
                "dtype": pfn_config.dtype,
                "max_history": pfn_config.max_history,
                "normalize_targets": pfn_config.normalize_targets,
                "include_ranks": pfn_config.include_ranks,
                "include_recency": pfn_config.include_recency,
                "include_optimizer_features_in_context": pfn_config.include_optimizer_features_in_context,
                "temperature": pfn_config.temperature,
                "tie_margin": pfn_config.tie_margin,
                "scale_inputs": pfn_config.scale_inputs,
                "recent_losses": pfn_config.recent_losses,
            },
            "backbone_type": "set_conditioned_pfn",
            "backbone_config": {
                "hidden_dim": backbone.config.hidden_dim,
                "num_heads": backbone.config.num_heads,
                "num_context_layers": backbone.config.num_context_layers,
                "num_candidate_layers": backbone.config.num_candidate_layers,
                "num_action_layers": backbone.config.num_action_layers,
                "ff_multiplier": backbone.config.ff_multiplier,
                "dropout": backbone.config.dropout,
                "activation": backbone.config.activation,
                "use_type_embeddings": backbone.config.use_type_embeddings,
                "max_action_tokens": backbone.config.max_action_tokens,
            },
        },
        checkpoint_path,
    )

    print(f"[train_decision_model] saved checkpoint to {checkpoint_path}")
    return checkpoint_path
