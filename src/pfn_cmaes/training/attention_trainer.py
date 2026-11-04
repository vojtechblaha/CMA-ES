"""LOFO attention pooling trained with the prior project's four-class 10D target."""

from __future__ import annotations

import importlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..landscape_features import HISTORY_WINDOW, LandscapeFeatureExtractor
from ..storage.jsonl import JSONLWriter


class AttentionPool(nn.Module):
    """Same learned-query MHA + LayerNorm/Linear pool as landscape_analysis."""

    def __init__(self, token_dim: int = 512, out_dim: int = 64):
        super().__init__()
        heads = 8
        while token_dim % heads and heads > 1:
            heads //= 2
        self.query = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.attn = nn.MultiheadAttention(token_dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, out_dim))

    def forward(self, tokens):
        query = self.query.expand(tokens.shape[0], -1, -1)
        z, _ = self.attn(query, tokens, tokens, need_weights=False)
        return self.out(z[:, 0])


def attention_checkpoint_path(root: Path, dimension: int, held_out_function: int) -> Path:
    return root / "models" / f"attention_dim{dimension}_heldout_f{held_out_function}.pt"


def attention_bank_root(root: Path, protocol: dict) -> Path:
    return root / "attention_context" / protocol["attention_checkpoint_sha256"]


def _target_helpers(project_dir: Path):
    source = (project_dir / "src").resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    module = importlib.import_module("landscape_embeddings.data.future_improvement")
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise ValueError("A different landscape project is already imported.")
    return module.robust_objective_scale, tuple(module.FUTURE_IMPROVEMENT_CLASS_THRESHOLDS)


def future_class(observed, future, robust_scale, thresholds) -> int:
    """Exact old target formula, restricted to the requested 10D horizon."""
    improvement = max(0.0, float(np.min(observed) - np.min(future)))
    return int(np.digitize(improvement / robust_scale(np.asarray(observed)), thresholds, right=False))


def token_path(dataset_path: Path, record: dict) -> Path:
    path = (dataset_path.parent / record["landscape_token_file"]).resolve()
    if not path.is_relative_to(dataset_path.parent.resolve()):
        raise ValueError("Token file must remain within its dataset run directory.")
    return path


def _check_record(record: dict, protocol: dict, common_control: dict) -> None:
    if record["metadata"].get("feature_protocol") != protocol:
        raise ValueError("Attention dataset token protocol mismatch; regenerate the attention dataset.")
    if record["metadata"].get("common_evolution_control") != common_control:
        raise ValueError("Attention dataset evolution control mismatch.")


def collect_attention_training_samples(
    root, held_out_function, protocol, common_control, robust_scale, thresholds
):
    """Use full observed trajectories for target scaling, last 100 tokens for inputs.

    A tail without all 10*D future evaluations never receives a fabricated label.
    Appended runs restart at generation zero and are handled as separate trajectories.
    """
    samples = []
    for path in sorted(root.glob("f*_i*_d*_s*/dataset.jsonl")):
        observed, pending, previous_generation = [], deque(), -1
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["function_id"] == held_out_function:
                    continue
                if record.get("prediction_target") != "ranking":
                    continue
                _check_record(record, protocol, common_control)
                generation = record["generation_index"]
                if generation <= previous_generation:
                    observed, pending = [], deque()
                    previous_generation = -1
                if generation != previous_generation + 1:
                    raise ValueError(f"Incomplete attention trajectory: missing generations in {path}")
                previous_generation = generation
                values = np.asarray(record["true_y"], dtype=float)
                if values.ndim != 1 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid true evaluations in {path}")
                prefix = len(observed)
                dimension = int(record["dimension"])
                if dimension < 1:
                    raise ValueError(f"Invalid trajectory dimension in {path}")
                if record.get("landscape_token_file"):
                    if prefix < HISTORY_WINDOW:
                        raise ValueError("Incomplete attention trajectory before its 100-point prefix.")
                    pending.append((prefix, token_path(path, record), record["function_id"], generation))
                observed.extend(values.tolist())
                while pending and pending[0][0] + 10 * dimension <= len(observed):
                    prefix, tokens, function_id, generation = pending.popleft()
                    label = future_class(
                        observed[:prefix], observed[prefix : prefix + 10 * dimension], robust_scale, thresholds
                    )
                    samples.append((tokens, label, function_id, generation, dimension))
    return samples


class TokenDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, _, _, _ = self.samples[index]
        with np.load(path, allow_pickle=False) as stored:
            tokens = stored["tokens"].astype(np.float32)
        if tokens.shape != (HISTORY_WINDOW, 512) or not np.isfinite(tokens).all():
            raise ValueError(f"Invalid V3 context tokens: {path}")
        return torch.from_numpy(tokens), label


def build_attention_context(
    root: Path,
    *,
    extractor: LandscapeFeatureExtractor,
    held_out_function: int,
    token_protocol: dict,
    common_control: dict,
) -> Path:
    """Materialize a separate feature bank for this trained LOFO encoder."""
    destination = attention_bank_root(root, extractor.protocol)
    count = 0
    for source in sorted(root.glob("f*_i*_d*_s*/dataset.jsonl")):
        output = destination / source.parent.name / "dataset.jsonl"
        writer = None
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["function_id"] == held_out_function:
                    continue
                if not record.get("landscape_token_file"):
                    continue
                _check_record(record, token_protocol, common_control)
                with np.load(token_path(source, record), allow_pickle=False) as stored:
                    vector = extractor.encode_tokens(stored["tokens"])
                if writer is None:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text("", encoding="utf-8")
                    writer = JSONLWriter(output)
                compact = {
                    key: record[key]
                    for key in (
                        "run_id",
                        "function_id",
                        "dimension",
                        "generation_index",
                        "prediction_target",
                        "true_ranks",
                        "surrogate_ranks",
                    )
                }
                compact["landscape_features"] = {f"x{i:04d}": float(v) for i, v in enumerate(vector)}
                compact["metadata"] = {
                    "feature_protocol": dict(extractor.protocol),
                    "common_evolution_control": common_control,
                }
                writer.append(compact)
                count += 1
    print(f"[attention] encoded {count} context records into {destination}")
    return destination


def train_attention_head(
    *,
    root: Path,
    dimension: int,
    held_out_function: int,
    project_dir: Path,
    common_control: dict,
    device="cpu",
    feature_seed=42,
    seed=42,
    epochs=25,
    batch_size=32,
    learning_rate=1e-3,
    out_dim=64,
    hidden_dim=128,
    steps_per_epoch: int | None = None,
) -> Path:
    if epochs < 1 or batch_size < 1 or out_dim < 1 or hidden_dim < 1:
        raise ValueError("Attention training sizes and epochs must be positive.")
    collector = LandscapeFeatureExtractor("tabpfn_attention", project_dir=project_dir, device=device, seed=feature_seed)
    robust_scale, thresholds = _target_helpers(project_dir)
    samples = collect_attention_training_samples(
        root, held_out_function, collector.protocol, common_control, robust_scale, thresholds
    )
    if not samples:
        raise ValueError(
            "No attention training samples: collect >=100 past points plus a complete 10*D future horizon."
        )
    torch.manual_seed(seed)
    config = {"token_dim": 512, "out_dim": out_dim}
    pool = AttentionPool(**config).to(device)
    # This MLP is auxiliary. It is discarded, never used as the landscape embedding.
    classifier = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim, 4)).to(
        device
    )
    optimizer = torch.optim.AdamW(list(pool.parameters()) + list(classifier.parameters()), lr=learning_rate)
    loader = DataLoader(TokenDataset(samples), batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        pool.train()
        classifier.train()
        total, batches = 0.0, 0
        for tokens, labels in loader:
            loss = nn.functional.cross_entropy(classifier(pool(tokens.to(device))), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(pool.parameters()) + list(classifier.parameters()), 5.0)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
            if steps_per_epoch is not None and batches >= steps_per_epoch:
                break
        print(f"[attention] epoch={epoch + 1}/{epochs} loss={total / batches:.6f}")
    path = attention_checkpoint_path(root, dimension, held_out_function)
    path.parent.mkdir(parents=True, exist_ok=True)
    training_dimensions = sorted({sample[4] for sample in samples})
    torch.save(
        {
            "pool_state_dict": pool.cpu().state_dict(),
            "pool_config": config,
            "token_protocol": collector.protocol,
            "dimension": dimension,
            "held_out_function": held_out_function,
            "training_function_ids": sorted({sample[2] for sample in samples}),
            "training_dimensions": training_dimensions,
            "training_samples": len(samples),
            "class_counts": np.bincount([s[1] for s in samples], minlength=4).tolist(),
            "target": {
                "horizon_multiplier": 10,
                "horizon_evaluations": 10 * training_dimensions[0] if len(training_dimensions) == 1 else None,
                "horizon_evaluations_by_dimension": {str(d): 10 * d for d in training_dimensions},
                "relative_thresholds": list(thresholds),
                "scale": "landscape_analysis.robust_objective_scale(full_observed_prefix)",
                "classes": 4,
            },
        },
        path,
    )
    print(f"[attention] saved encoder without auxiliary classifier: {path}")
    extractor = LandscapeFeatureExtractor(
        "tabpfn_attention", project_dir=project_dir, device=device, seed=feature_seed, attention_checkpoint=path
    )
    build_attention_context(
        root,
        extractor=extractor,
        held_out_function=held_out_function,
        token_protocol=collector.protocol,
        common_control=common_control,
    )
    return path
