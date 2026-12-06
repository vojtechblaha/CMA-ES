from __future__ import annotations

import hashlib
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .base import EmbedderConfig, LandscapeEmbedder
from ..data.dataset import LandscapeSample
from ..models.torch_training import encode_in_batches, fit_supervised_encoder


class _TabPFNTokenExtractor:
    """Frozen TabPFN 2.2.1 token extractor shared by mean/attention baselines."""

    def __init__(self, device: str = "cpu", cache_dir: str | Path = ".cache/tabpfn_embeddings"):
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None

    def _key(self, sample: LandscapeSample) -> Path:
        h = hashlib.sha1()
        h.update(b"tabpfn_2.2.1_generic_v1")
        h.update(sample.dataset.encode())
        h.update(sample.trajectory_id.encode())
        h.update(str(sample.n_points).encode())
        h.update(str(sample.dimension).encode())
        return self.cache_dir / f"{h.hexdigest()}.npy"

    def _new_model(self):
        try:
            installed = package_version("tabpfn")
            from tabpfn import TabPFNRegressor
        except Exception as exc:
            raise RuntimeError("TabPFN methods require tabpfn==2.2.1") from exc
        if installed != "2.2.1":
            raise RuntimeError(
                f"All project TabPFN approaches use tabpfn==2.2.1; found {installed}. "
                "Run the unified TabPFN/CUDA installer."
            )
        return TabPFNRegressor(
            n_estimators=1,
            random_state=0,
            fit_mode="low_memory",
            ignore_pretraining_limits=True,
            device=self.device,
        )

    def one(self, sample: LandscapeSample) -> np.ndarray:
        path = self._key(sample)
        if path.exists():
            arr = np.load(path)
            if arr.ndim == 2 and arr.shape[0] == sample.n_points and np.isfinite(arr).all():
                return arr.astype(np.float32, copy=False)

        X = np.asarray(sample.X, dtype=np.float64)
        y = np.asarray(sample.y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 4:
            raise ValueError("TabPFN needs at least four evaluated points")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("TabPFN input history must be finite")

        # A fresh estimator per landscape avoids fitted-state coupling between samples.
        model = self._new_model()
        with torch.inference_mode():
            model.fit(X, y)
            emb = np.asarray(model.get_embeddings(X, data_source="train"))
        if emb.ndim == 3 and emb.shape[0] == 1:
            emb = emb[0]
        if emb.ndim != 2 or emb.shape[0] != sample.n_points or not np.isfinite(emb).all():
            raise RuntimeError(f"Unexpected TabPFN 2.2.1 embedding shape/content: {emb.shape}")
        emb = emb.astype(np.float32)
        np.save(path, emb)
        return emb

    def many(self, samples: Sequence[LandscapeSample]) -> list[np.ndarray]:
        return [self.one(s) for s in samples]


class TabPFNMeanEmbedder(LandscapeEmbedder):
    name = "tabpfn_mean"
    # Official pretrained model/API, but mean-pooling its context tokens as a
    # landscape representation is our benchmark construction, not a TabPFN paper method.
    paper_faithful = False
    fidelity_class = "official_upstream_model_custom_pooling"
    implementation_fidelity = "official TabPFN contextual-token API + mean pooling"
    training_objective = "published TabPFN pretraining; no benchmark training"

    def __init__(self, device: str = "cpu", cache_dir: str | Path = ".cache/tabpfn_embeddings"):
        self.extractor = _TabPFNTokenExtractor(device, cache_dir)

    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        return np.stack([h.mean(axis=0) for h in self.extractor.many(samples)]).astype(np.float32)


class _AttentionPool(nn.Module):
    def __init__(self, token_dim: int, out_dim: int):
        super().__init__()
        heads = 8
        while token_dim % heads != 0 and heads > 1:
            heads //= 2
        self.query = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.attn = nn.MultiheadAttention(token_dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(h.shape[0], -1, -1)
        z, _ = self.attn(q, h, h, need_weights=False)
        return self.out(z[:, 0])


class TabPFNAttentionEmbedder(LandscapeEmbedder):
    """Frozen official TabPFN contextual tokens + our supervised attention pooling."""
    name = "tabpfn_attention"
    paper_faithful = False
    requires_training = True
    fidelity_class = "official_upstream_model_custom_trained_pooling"
    implementation_fidelity = "official frozen TabPFN tokens + custom attention pooling"
    training_objective = "common landscape-property objective for pooling head only"

    def __init__(self, config: EmbedderConfig, cache_dir: str | Path = ".cache/tabpfn_embeddings"):
        self.config = config
        self.extractor = _TabPFNTokenExtractor(config.device, cache_dir)
        self.pool: _AttentionPool | None = None

    def _tensor(self, samples: Sequence[LandscapeSample]) -> torch.Tensor:
        hs = self.extractor.many(samples)
        shapes = {x.shape for x in hs}
        if len(shapes) != 1:
            raise RuntimeError(f"TabPFN token embeddings have inconsistent shapes: {shapes}")
        return torch.tensor(np.stack(hs), dtype=torch.float32)

    def fit(self, train_samples, val_samples=None):
        if not train_samples:
            raise ValueError("No training samples")
        token_dim = self.extractor.one(train_samples[0]).shape[-1]
        self.pool = _AttentionPool(token_dim, self.config.latent_dim)
        self.pool = fit_supervised_encoder(
            self.pool, train_samples, val_samples, self.config.latent_dim,
            self.config.device, self.config.seed, self.config.epochs,
            self.config.batch_size, self.config.learning_rate, self.config.patience,
            tensorizer=self._tensor,
        )
        return self

    def transform(self, samples):
        if self.pool is None:
            raise RuntimeError("Call fit first")
        return encode_in_batches(self.pool, samples, self.config.device, self.config.batch_size, tensorizer=self._tensor)
