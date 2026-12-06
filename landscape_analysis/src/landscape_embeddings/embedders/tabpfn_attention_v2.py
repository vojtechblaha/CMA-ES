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


# Fixed universal architecture derived from the 78 searched LOFO winners in the
# supplied tabpfn_attention export.  Candidate 0 (the original hand-written
# baseline) is intentionally excluded from the architecture vote.  The marginal
# modes among searched winners are: width=64, heads=8, latents=8, depth=3,
# ff_multiplier=2, dropout=0, latent layout, pre_norm=True.  The strongest
# cross-target searched candidates 4 and 21 also agree on depth=3, latents=8,
# ff_multiplier=2, pre_norm=True, lr=.003, weight_decay=.01 and cosine scheduling.
TABPFN_ATTENTION_V2_SPEC = {
    "input_width": 192,
    "width": 64,
    "heads": 8,
    "latents": 8,
    "depth": 3,
    "ff_multiplier": 2,
    "dropout": 0.0,
    "layout": "latent",
    "pre_norm": True,
    "history_factor": 20,
    "learning_rate": 0.003,
    "weight_decay": 0.01,
    "batch_size": 64,
    "max_epochs": 36,
    "patience": 10,
    "gradient_clip_norm": 1.0,
    "cosine_t_max": 36,
    "root_seed": 20260927,
}


class _UniversalAttentionPoolV2(nn.Module):
    """One fixed attention-pooling backbone for every target and LOFO fold.

    This is the representation part of the exported ``SearchAttentionHead``:
    projection -> learned latent queries -> cross-attention -> three pre-norm
    latent Transformer blocks -> final LayerNorm -> mean over latent tokens.
    It deliberately has no target-specific output layer; the common benchmark
    auxiliary objective trains this 64-d representation on the training fold only.
    """

    def __init__(self, input_width: int = 192):
        super().__init__()
        s = TABPFN_ATTENTION_V2_SPEC
        width = int(s["width"])
        heads = int(s["heads"])
        latents = int(s["latents"])
        depth = int(s["depth"])
        ff_multiplier = int(s["ff_multiplier"])
        dropout = float(s["dropout"])
        pre_norm = bool(s["pre_norm"])
        if width % heads:
            raise ValueError("attention width must be divisible by head count")

        self.projection = nn.Linear(input_width, width)
        self.queries = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(width, eps=1e-5)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    dim_feedforward=width * ff_multiplier,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=pre_norm,
                    layer_norm_eps=1e-5,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(width, eps=1e-5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # Every benchmark sample contains a fixed non-empty observed prefix, so no
        # padding mask is required here. Keeping this path mask-free also avoids a
        # version-dependent nested-tensor code path in PyTorch TransformerEncoderLayer.
        x = self.projection(tokens)
        q = self.queries[None].expand(len(x), -1, -1)
        attended, _ = self.cross(q, x, x, need_weights=False)
        z = self.cross_norm(q + self.dropout(attended))
        for block in self.blocks:
            z = block(z)
        return self.final_norm(z).mean(1)


class _TabPFNV2TokenExtractor:
    """Frozen TabPFN v2 regressor token extractor matching the supplied export."""

    def __init__(
        self,
        device: str = "cpu",
        cache_dir: str | Path = ".cache/tabpfn_attention_v2_embeddings",
        history_factor: int = 20,
    ):
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.history_factor = int(history_factor)
        self._model = None

    def _key(self, sample: LandscapeSample) -> Path:
        h = hashlib.sha1()
        h.update(b"tabpfn_attention_v2_protocol_v1")
        h.update(sample.dataset.encode())
        h.update(sample.trajectory_id.encode())
        h.update(str(sample.n_points).encode())
        h.update(str(sample.dimension).encode())
        h.update(str(self.history_factor).encode())
        return self.cache_dir / f"{h.hexdigest()}.npy"

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            installed = package_version("tabpfn")
            from tabpfn import TabPFNRegressor
        except Exception as exc:
            raise RuntimeError(
                "tabpfn_attention_v2 requires the dedicated TabPFN v2 environment; "
                "install requirements-tabpfn-attention-v2.txt"
            ) from exc
        if installed != "2.2.1":
            raise RuntimeError(
                f"tabpfn_attention_v2 is derived from embeddings produced by tabpfn==2.2.1; "
                f"found tabpfn=={installed}. Use the dedicated requirements file."
            )
        self._model = TabPFNRegressor(
            n_estimators=1,
            random_state=int(TABPFN_ATTENTION_V2_SPEC["root_seed"]),
            fit_mode="low_memory",
            ignore_pretraining_limits=True,
            device=self.device,
        )
        return self._model

    def one(self, sample: LandscapeSample) -> np.ndarray:
        path = self._key(sample)
        if path.exists():
            arr = np.load(path)
            if arr.ndim == 2 and arr.shape[1] == 192 and np.isfinite(arr).all():
                return arr.astype(np.float32, copy=False)

        X = np.asarray(sample.X, dtype=np.float64)
        y = np.asarray(sample.y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 4:
            raise ValueError("TabPFN attention v2 needs at least four evaluated points")
        n = min(len(X), self.history_factor * X.shape[1])
        X = X[-n:] / 5.0
        y = y[-n:]
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("TabPFN attention v2 history must be finite")
        y = (y - np.median(y)) / max(float(np.std(y)), 1e-12)

        model = self._get_model()
        with torch.inference_mode():
            model.fit(X, y)
            # tabpfn 2.2.1 exposes the tested embedding API on the estimator itself.
            model.model_.eval()
            emb = np.asarray(model.get_embeddings(X, data_source="train"))
        if emb.ndim == 3 and emb.shape[0] == 1:
            emb = emb[0]
        if emb.shape != (n, 192) or not np.isfinite(emb).all():
            raise RuntimeError(f"Unexpected TabPFN v2 embedding shape/content: {emb.shape}")
        emb = emb.astype(np.float32)
        np.save(path, emb)
        return emb

    def many(self, samples: Sequence[LandscapeSample]) -> list[np.ndarray]:
        return [self.one(s) for s in samples]


class TabPFNAttentionV2Embedder(LandscapeEmbedder):
    """Frozen TabPFN v2 tokens + one consensus attention backbone for all tasks.

    Architecture and optimizer settings are fixed from the supplied 95-winner LOFO
    archive, not selected per held-out function or target.  This avoids target/fold
    specific HPO while retaining the structural choices that were most consistently
    successful in the original search.
    """

    name = "tabpfn_attention_v2"
    paper_faithful = False
    requires_training = True
    fidelity_class = "archive_derived_fixed_consensus_attention"
    implementation_fidelity = (
        "TabPFN 2.2.1 frozen point embeddings + fixed consensus SearchAttention v1 pooling"
    )
    training_objective = "common multitask landscape-property objective; attention backbone only"
    source_fidelity = "derived from supplied 95 LOFO winners; no per-target/fold architecture selection"
    task_adaptation = "one fixed 64-d attention representation trained on each LOFO training fold"
    published_weights_used = True

    def __init__(
        self,
        config: EmbedderConfig,
        cache_dir: str | Path = ".cache/tabpfn_attention_v2_embeddings",
    ):
        self.config = config
        self.extractor = _TabPFNV2TokenExtractor(
            config.device,
            cache_dir,
            history_factor=int(TABPFN_ATTENTION_V2_SPEC["history_factor"]),
        )
        self.pool: _UniversalAttentionPoolV2 | None = None
        self.token_mean: np.ndarray | None = None
        self.token_scale: np.ndarray | None = None

    @property
    def embedding_dim(self) -> int:
        return int(TABPFN_ATTENTION_V2_SPEC["width"])

    def _fit_tokenizer(self, samples: Sequence[LandscapeSample]) -> None:
        tokens = self.extractor.many(samples)
        flat = np.concatenate(tokens, axis=0).astype(np.float64)
        mean = np.mean(flat, axis=0)
        scale = np.std(flat, axis=0)
        scale = np.where(scale >= 1e-8, scale, 1.0)
        self.token_mean = mean.astype(np.float32)
        self.token_scale = scale.astype(np.float32)

    def _tensor(self, samples: Sequence[LandscapeSample]) -> torch.Tensor:
        if self.token_mean is None or self.token_scale is None:
            raise RuntimeError("TabPFN attention v2 tokenizer has not been fitted")
        hs = self.extractor.many(samples)
        shapes = {x.shape for x in hs}
        if len(shapes) != 1:
            raise RuntimeError(f"TabPFN v2 token embeddings have inconsistent shapes: {shapes}")
        x = np.stack(hs).astype(np.float32)
        x = (x - self.token_mean[None, None, :]) / self.token_scale[None, None, :]
        if not np.isfinite(x).all():
            raise RuntimeError("Non-finite standardized TabPFN v2 tokens")
        return torch.tensor(x, dtype=torch.float32)

    def fit(self, train_samples, val_samples=None):
        if not train_samples:
            raise ValueError("No training samples")
        self._fit_tokenizer(train_samples)
        self.pool = _UniversalAttentionPoolV2(input_width=192)
        s = TABPFN_ATTENTION_V2_SPEC
        self.pool = fit_supervised_encoder(
            self.pool,
            train_samples,
            val_samples,
            self.embedding_dim,
            self.config.device,
            self.config.seed,
            int(s["max_epochs"]),
            int(s["batch_size"]),
            float(s["learning_rate"]),
            int(s["patience"]),
            tensorizer=self._tensor,
            optimizer_name="adamw",
            weight_decay=float(s["weight_decay"]),
            gradient_clip_norm=float(s["gradient_clip_norm"]),
            scheduler_name="cosine",
            cosine_t_max=int(s["cosine_t_max"]),
        )
        return self

    def transform(self, samples):
        if self.pool is None:
            raise RuntimeError("Call fit first")
        return encode_in_batches(
            self.pool,
            samples,
            self.config.device,
            int(TABPFN_ATTENTION_V2_SPEC["batch_size"]),
            tensorizer=self._tensor,
        )
