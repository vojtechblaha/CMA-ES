from __future__ import annotations

import copy
import random
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..data.dataset import LandscapeSample
from ..data.targets import TargetSpec
from ..embedders.base import robust_normalize_sample


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def samples_to_xy_tensor(samples: Sequence[LandscapeSample]) -> torch.Tensor:
    rows = []
    for s in samples:
        Xn, yn = robust_normalize_sample(s)
        rows.append(np.concatenate([Xn, yn[:, None]], axis=1))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def _target_tensors(samples: Sequence[LandscapeSample], specs: Sequence[TargetSpec]):
    out: dict[str, torch.Tensor] = {}
    regression_stats: dict[str, tuple[float, float]] = {}
    for spec in specs:
        vals = np.asarray([s.targets[spec.name] for s in samples])
        if spec.task in {"binary", "multiclass"}:
            out[spec.name] = torch.tensor(vals, dtype=torch.long)
        else:
            vals = vals.astype(np.float32)
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            if std < 1e-8:
                std = 1.0
            regression_stats[spec.name] = (mean, std)
            out[spec.name] = torch.tensor((vals - mean) / std, dtype=torch.float32)
    return out, regression_stats


class AuxiliaryPropertyHead(nn.Module):
    """Shared auxiliary head used only to train representation-learning baselines."""

    def __init__(self, embedding_dim: int, specs: Sequence[TargetSpec]):
        super().__init__()
        h = max(64, min(256, embedding_dim * 2))
        self.shared = nn.Sequential(nn.Linear(embedding_dim, h), nn.GELU(), nn.Dropout(0.1))
        self.heads = nn.ModuleDict()
        self.specs = tuple(specs)
        for spec in self.specs:
            out_dim = int(spec.n_classes or 2) if spec.task in {"binary", "multiclass"} else 1
            self.heads[spec.name] = nn.Linear(h, out_dim)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(z)
        return {spec.name: self.heads[spec.name](h) for spec in self.specs}


def multitask_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    specs: Sequence[TargetSpec],
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for spec in specs:
        target = targets[spec.name]
        if indices is not None:
            target = target[indices]
        pred = logits[spec.name]
        if spec.task in {"binary", "multiclass"}:
            losses.append(nn.functional.cross_entropy(pred, target.long()))
        else:
            losses.append(nn.functional.mse_loss(pred[:, 0], target.float()))
    return torch.stack(losses).mean()


def fit_supervised_encoder(
    encoder: nn.Module,
    train_samples: Sequence[LandscapeSample],
    val_samples: Sequence[LandscapeSample] | None,
    embedding_dim: int,
    device: str,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    tensorizer: Callable[[Sequence[LandscapeSample]], torch.Tensor] = samples_to_xy_tensor,
    min_delta: float = 1e-5,
    optimizer_name: str = "adamw",
    weight_decay: float = 0.0,
    early_stopping: bool = True,
    gradient_clip_norm: float = 5.0,
    scheduler_name: str = "constant",
    cosine_t_max: int | None = None,
) -> nn.Module:
    """Train an encoder through a common multi-task landscape-property objective.

    This is intentionally a *benchmark adaptation* for architectures whose original
    papers used another training signal (e.g. TransOptAS performance prediction or
    NeurELA meta-optimization). Architecture/preprocessing fidelity is handled in the
    individual embedder; this routine makes the downstream representation experiment
    comparable across datasets.
    """
    if not train_samples:
        raise ValueError("No training samples")
    seed_everything(seed)
    dev = torch.device(device)
    encoder.to(dev)
    specs = train_samples[0].target_specs
    head = AuxiliaryPropertyHead(embedding_dim, specs).to(dev)

    Xtr = tensorizer(train_samples)
    ttr, reg_stats = _target_tensors(train_samples, specs)
    ttr = {k: v.to(dev) for k, v in ttr.items()}
    idx = torch.arange(len(train_samples), dtype=torch.long)
    loader = DataLoader(TensorDataset(Xtr, idx), batch_size=min(batch_size, len(train_samples)), shuffle=True)

    if val_samples:
        Xv = tensorizer(val_samples).to(dev)
        tv: dict[str, torch.Tensor] = {}
        for spec in specs:
            vals = np.asarray([s.targets[spec.name] for s in val_samples])
            if spec.task in {"binary", "multiclass"}:
                tv[spec.name] = torch.tensor(vals, dtype=torch.long, device=dev)
            else:
                mean, std = reg_stats[spec.name]
                tv[spec.name] = torch.tensor((vals.astype(np.float32) - mean) / std, dtype=torch.float32, device=dev)
    else:
        Xv = None
        tv = {}

    params = list(encoder.parameters()) + list(head.parameters())
    opt_name = optimizer_name.lower()
    if opt_name == "adam":
        opt = torch.optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}")
    schedule = scheduler_name.lower()
    if schedule == "constant":
        scheduler = None
    elif schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=int(cosine_t_max or epochs), eta_min=0.0
        )
    else:
        raise ValueError(f"Unsupported scheduler {scheduler_name!r}")
    best = float("inf")
    best_state = copy.deepcopy(encoder.state_dict())
    stale = 0
    for _ in range(epochs):
        encoder.train(); head.train()
        last_loss = None
        for xb, ib in loader:
            xb, ib = xb.to(dev), ib.to(dev)
            z = encoder(xb)
            logits = head(z)
            loss = multitask_loss(logits, ttr, specs, ib)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(head.parameters()), float(gradient_clip_norm)
            )
            opt.step()
            last_loss = loss
        if scheduler is not None:
            scheduler.step()
        encoder.eval(); head.eval()
        with torch.no_grad():
            if Xv is not None:
                logits = head(encoder(Xv))
                score = float(multitask_loss(logits, tv, specs).cpu())
            else:
                score = float(last_loss.detach().cpu()) if last_loss is not None else float("inf")
        if score < best - float(min_delta):
            best = score
            best_state = copy.deepcopy(encoder.state_dict())
            stale = 0
        else:
            stale += 1
            if early_stopping and stale >= patience:
                break
    encoder.load_state_dict(best_state)
    encoder.eval()
    return encoder


def encode_in_batches(
    encoder: nn.Module,
    samples: Sequence[LandscapeSample],
    device: str,
    batch_size: int = 32,
    tensorizer: Callable[[Sequence[LandscapeSample]], torch.Tensor] = samples_to_xy_tensor,
) -> np.ndarray:
    if not samples:
        return np.empty((0, 0), dtype=np.float32)
    X = tensorizer(samples)
    loader = DataLoader(TensorDataset(X), batch_size=min(batch_size, len(samples)), shuffle=False)
    dev = torch.device(device)
    encoder.to(dev).eval()
    out = []
    with torch.no_grad():
        for (xb,) in loader:
            out.append(encoder(xb.to(dev)).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)
