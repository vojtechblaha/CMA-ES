from __future__ import annotations

import copy
import math
import os
import pickle
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import EmbedderConfig, LandscapeEmbedder
from ..data.dataset import LandscapeSample
from ..models.torch_training import encode_in_batches, fit_supervised_encoder


# ---------------------------------------------------------------------------
# Seiler et al. (GECCO 2022): fitness-cloud Point Cloud Transformer
# ---------------------------------------------------------------------------


def _minmax_vector(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    lo = float(np.min(a))
    hi = float(np.max(a))
    return ((a - lo) / (hi - lo + 1e-12)).astype(np.float32)


def _samplewise_minmax_columns(a: np.ndarray) -> np.ndarray:
    """sklearn MinMaxScaler-equivalent scaling for one landscape sample."""
    a = np.asarray(a, dtype=np.float32)
    lo = np.min(a, axis=0, keepdims=True)
    hi = np.max(a, axis=0, keepdims=True)
    return ((a - lo) / (hi - lo + 1e-12)).astype(np.float32)


def _seiler_log_y(y: np.ndarray) -> np.ndarray:
    """Fitness transformation from Seiler et al. 2022.

    The sampled best fitness is shifted to zero, log1p compresses the range, and
    the result is scaled to [0,1]. This is the paper's fitness-cloud encoding,
    distinct from the min-max preprocessing used by TransOptAS and NeurELA.
    """
    y = np.asarray(y, dtype=np.float32)
    shifted = y - float(np.min(y))
    denom = float(np.log1p(np.max(shifted)))
    if denom <= 1e-12:
        return np.zeros_like(y, dtype=np.float32)
    return (np.log1p(shifted) / denom).astype(np.float32)


def _fitness_cloud_tensorizer(
    samples: Sequence[LandscapeSample],
    k: int = 5,
    delta_max: float = 1.5,
    max_dimension: int = 10,
) -> torch.Tensor:
    """Construct the paper's kNN fitness-cloud representation.

    First reproduce Eqs. (1)-(2) of Seiler et al.: box-normalize X and log-normalize
    fitness to [0,1]. For each point, concatenate k points from its L_inf neighbourhood,
    their transformed objective values, and a d_max-dimensional validity vector. The
    original study covers d in {2,3,5,10}, hence exact mode fixes d_max=10.
    """
    rows: list[np.ndarray] = []
    for s in samples:
        X_raw = np.asarray(s.X, dtype=np.float32)
        if s.lower_bounds is None or s.upper_bounds is None:
            raise ValueError(
                "PointCloudTransformer-2022 requires the declared box bounds because the paper "
                "normalizes X as (X-l)/(u-l+1e-8) before constructing the fitness cloud."
            )
        lo = np.asarray(s.lower_bounds, dtype=np.float32)
        hi = np.asarray(s.upper_bounds, dtype=np.float32)
        X = ((X_raw - lo[None, :]) / (hi - lo + 1e-8)[None, :]).astype(np.float32)
        y = _seiler_log_y(s.y)
        n, d = X.shape
        if d > max_dimension:
            raise ValueError(
                f"PointCloudTransformer-2022 is paper-defined only up to d={max_dimension}; got d={d}. "
                "Use another representation or add an explicitly labelled extrapolated PCT variant."
            )
        if n < 1:
            raise ValueError("Point cloud must contain at least one sample")

        Xpad = np.zeros((n, max_dimension), dtype=np.float32)
        Xpad[:, :d] = X
        valid = np.zeros(max_dimension, dtype=np.float32)
        valid[:d] = 1.0

        # The paper defines neighbourhoods using Minkowski p=infinity.
        distances = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
        order = np.argsort(distances, axis=1, kind="stable")

        feats = np.empty((n, k * (max_dimension + 1) + max_dimension), dtype=np.float32)
        for i in range(n):
            neigh = order[i, : min(k, n)].tolist()
            while len(neigh) < k:
                neigh.append(neigh[-1] if neigh else i)
            # Exact delta_max fallback from the fitness-cloud construction:
            # an over-distant neighbour is replaced by the previous neighbour.
            for j in range(1, len(neigh)):
                if distances[i, neigh[j]] > delta_max:
                    neigh[j] = neigh[j - 1]
            feats[i] = np.concatenate(
                [Xpad[neigh].reshape(-1), y[neigh].reshape(-1), valid], axis=0
            )
        rows.append(feats)
    return torch.tensor(np.stack(rows), dtype=torch.float32)


class _PCTLBR(nn.Module):
    """Linear/BatchNorm/ReLU block, implemented as PCT's 1x1 conv equivalent."""

    def __init__(self, inp: int, out: int):
        super().__init__()
        self.linear = nn.Linear(inp, out, bias=False)
        self.bn = nn.BatchNorm1d(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Equivalent to Conv1d(Cin,Cout,1,bias=False) on B,C,N tensors.
        x = self.linear(x).transpose(1, 2)
        x = self.bn(x).transpose(1, 2)
        return F.relu(x)


class _PCTOffsetAttention(nn.Module):
    """Source-faithful SA_Layer from the Point Cloud Transformer implementation.

    Important details that are easy to miss: Q and K *share the exact same weight
    Parameter*, V and the offset projection have biases, and attention is normalized
    once by softmax over keys and again across queries.
    """

    def __init__(self, channels: int = 256):
        super().__init__()
        qk = channels // 4
        self.q_conv = nn.Linear(channels, qk, bias=False)
        self.k_conv = nn.Linear(channels, qk, bias=False)
        # PCT source: q_conv.weight = k_conv.weight. Keep one actual Parameter.
        self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Linear(channels, channels, bias=True)
        self.trans_conv = nn.Linear(channels, channels, bias=True)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PCT reference source uses channel-first Conv1d. Algebra below is the exact
        # B,N,C equivalent: energy=B,N,N and x_v @ attention in channel-first form.
        x_q = self.q_conv(x)  # B,N,C/4
        x_k = self.k_conv(x).transpose(1, 2)  # B,C/4,N
        x_v = self.v_conv(x).transpose(1, 2)  # B,C,N
        energy = torch.bmm(x_q, x_k)
        attention = F.softmax(energy, dim=-1)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))
        x_r = torch.bmm(x_v, attention).transpose(1, 2)  # B,N,C
        x_r = self.trans_conv(x - x_r).transpose(1, 2)
        x_r = self.after_norm(x_r).transpose(1, 2)
        x_r = self.act(x_r)
        return x + x_r


class _FitnessCloudPCT2022(nn.Module):
    """Seiler et al. fitness-cloud PCT backbone; 512-D vector precedes classifier."""

    embedding_dim = 512

    def __init__(self, input_dim: int):
        super().__init__()
        self.embed1 = _PCTLBR(input_dim, 256)
        self.embed2 = _PCTLBR(256, 256)
        self.sa1 = _PCTOffsetAttention(256)
        self.sa2 = _PCTOffsetAttention(256)
        self.sa3 = _PCTOffsetAttention(256)
        self.sa4 = _PCTOffsetAttention(256)
        self.fuse = _PCTLBR(1024, 1024)
        self.final = _PCTLBR(1024, 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed2(self.embed1(x))
        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)
        x = self.fuse(torch.cat((x1, x2, x3, x4), dim=-1))
        x = torch.max(x, dim=1, keepdim=True).values
        return self.final(x)[:, 0, :]


class PointCloudTransformer2022Embedder(LandscapeEmbedder):
    name = "point_transformer_2022"
    paper_faithful = False
    requires_training = True
    fidelity_class = "paper_backbone_reimplementation_retrained_target"
    implementation_fidelity = (
        "paper/source-faithful Seiler-2022 fitness-cloud input and PCT backbone; "
        "training labels adapted to this benchmark"
    )
    source_fidelity = "paper equations + PCT reference attention/backbone architecture"
    task_adaptation = "retrained on this benchmark's landscape-property targets"
    training_objective = (
        "common landscape-property multi-task objective; original paper trained a 3-property classifier"
    )

    def __init__(self, dimension: int, config: EmbedderConfig, k: int = 5, delta_max: float = 1.5):
        if dimension > 10:
            raise ValueError("The exact Seiler-2022 fitness-cloud experiment supports d<=10 only.")
        if k not in {3, 5}:
            raise ValueError("The paper evaluates k in {3,5}; exact benchmark mode accepts only those values.")
        self.config = config
        self.dimension = dimension
        self.k = int(k)
        self.delta_max = float(delta_max)
        self.max_dimension = 10
        input_dim = self.k * (self.max_dimension + 1) + self.max_dimension
        self.encoder = _FitnessCloudPCT2022(input_dim)

    def _tensorize(self, samples: Sequence[LandscapeSample]) -> torch.Tensor:
        return _fitness_cloud_tensorizer(samples, self.k, self.delta_max, self.max_dimension)

    def fit(self, train_samples, val_samples=None):
        # Published recipe: Adam with decoupled weight decay (AdamW), lr=5e-5,
        # batch=32, 100 epochs, best validation checkpoint. The paper does not report
        # the numerical weight-decay coefficient, so we do not invent one here.
        # In any case, the supervision target is intentionally changed for this probe.
        self.encoder = fit_supervised_encoder(
            self.encoder,
            train_samples,
            val_samples,
            self.encoder.embedding_dim,
            self.config.device,
            self.config.seed,
            min(int(self.config.epochs), 100),
            min(int(self.config.batch_size), 32),
            5e-5,
            max(1, int(self.config.patience)),
            tensorizer=self._tensorize,
            optimizer_name="adamw",
            weight_decay=0.0,
        )
        return self

    def transform(self, samples):
        return encode_in_batches(
            self.encoder,
            samples,
            self.config.device,
            min(int(self.config.batch_size), 32),
            tensorizer=self._tensorize,
        )


# Backwards-compatible class name from project v0.3.
PointCloudTransformerEmbedder = PointCloudTransformer2022Embedder


# ---------------------------------------------------------------------------
# TransOptAS (GECCO 2024): exact public TST encoder architecture
# ---------------------------------------------------------------------------


def _transoptas_2024_tensorizer(samples: Sequence[LandscapeSample]) -> torch.Tensor:
    """Input semantics of the released TransOptAS 2024 ``PerformancePredictionProcessor``.

    The public processor selects the candidate-solution columns and the objective
    column and stacks them; it does *not* perform a per-sample MinMaxScaler inside
    that processor.  Therefore this adapter must not silently normalize X or y. Any
    scaling already present in the original TransOptAS dataset belongs to data
    generation, not to the encoder/preprocessor itself.
    """
    rows: list[np.ndarray] = []
    for s in samples:
        rows.append(np.concatenate(
            [np.asarray(s.X, dtype=np.float32), np.asarray(s.y, dtype=np.float32)[:, None]],
            axis=1,
        ))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def _transoptas_2025_tensorizer(samples: Sequence[LandscapeSample]) -> torch.Tensor:
    """Input convention reported for TransOptAS features in Cenikj et al. (2025).

    The comparison study states that objective values are scaled to [0,1] before
    extracting TransOptAS features. It does not report re-scaling decision variables,
    so X is passed through unchanged and only y is min-max scaled per landscape.
    """
    rows: list[np.ndarray] = []
    for s in samples:
        X = np.asarray(s.X, dtype=np.float32)
        y = _minmax_vector(np.asarray(s.y, dtype=np.float32))
        rows.append(np.concatenate([X, y[:, None]], axis=1))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


# Historical internal name retained only for imports from older notebooks.  It now
# points to the original-2024 input semantics rather than the incorrect old min-max
# implementation.
_transoptas_tensorizer = _transoptas_2024_tensorizer


class _TransOptASScaledDotProductAttention(nn.Module):
    def __init__(self, d_k: int):
        super().__init__()
        self.d_k = int(d_k)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k) / (self.d_k ** 0.5)
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v)


class _TransOptASMultiHeadAttention(nn.Module):
    """Line-for-line architectural equivalent of TransOptAS tsai_custom.py."""

    def __init__(self, d_model: int = 20, n_heads: int = 3, d_k: int = 10, d_v: int = 10):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.W_O = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.sdp = _TransOptASScaledDotProductAttention(d_k)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        bs = q.size(0)
        q_s = self.W_Q(q).view(bs, -1, self.n_heads, self.d_k).transpose(1, 2)
        k_s = self.W_K(k).view(bs, -1, self.n_heads, self.d_k).permute(0, 2, 3, 1)
        v_s = self.W_V(v).view(bs, -1, self.n_heads, self.d_v).transpose(1, 2)
        context = self.sdp(q_s, k_s, v_s)
        context = context.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * self.d_v)
        return self.W_O(context)


class _TransOptASTSTEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 20,
        n_heads: int = 3,
        d_k: int = 10,
        d_v: int = 10,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = _TransOptASMultiHeadAttention(d_model, n_heads, d_k, d_v)
        self.dropout_attn = nn.Dropout(dropout)
        self.batchnorm_attn = nn.BatchNorm1d(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout_ffn = nn.Dropout(dropout)
        self.batchnorm_ffn = nn.BatchNorm1d(d_model)

    @staticmethod
    def _bn(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        return bn(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src2 = self.self_attn(src, src, src)
        src = self._bn(self.batchnorm_attn, src + self.dropout_attn(src2))
        src2 = self.ff(src)
        return self._bn(self.batchnorm_ffn, src + self.dropout_ffn(src2))


class _TransOptASEncoder(nn.Module):
    """TransOptAS/tsai-style TST encoder with explicit published hyperparameters."""

    def __init__(
        self,
        input_dim: int,
        *,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_k: int | None = None,
        d_v: int | None = None,
        d_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_k is None:
            d_k = d_model // n_heads
        if d_v is None:
            d_v = d_model // n_heads
        self.embedding_dim = int(d_model)
        self.W_P = nn.Linear(input_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            _TransOptASTSTEncoderLayer(
                d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v,
                d_ff=d_ff, dropout=dropout
            )
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TransOptAS treats candidate solutions as an unordered set and the released
        # experiment configuration disables positional encoding.
        h = self.dropout(self.W_P(x))
        for layer in self.layers:
            h = layer(h)
        return h.mean(dim=1)


class _TransOptAS2024Encoder(_TransOptASEncoder):
    """Exact public no-tuning configuration in the original TransOptAS repository."""

    embedding_dim = 20

    def __init__(self, input_dim: int):
        super().__init__(
            input_dim, d_model=20, n_heads=3, n_layers=1,
            d_k=10, d_v=10, d_ff=256, dropout=0.1
        )


class TransOptAS2024Embedder(LandscapeEmbedder):
    name = "transoptas_2024"
    paper_faithful = False
    requires_training = True
    fidelity_class = "official_source_backbone_reimplemented_retrained_target"
    implementation_fidelity = (
        "source-faithful TransOptAS-2024 public processor input semantics/backbone/default hyperparameters; "
        "supervision adapted from algorithm-performance regression to landscape-property probing"
    )
    source_fidelity = "public TransOptAS PerformancePredictionProcessor input semantics and no-tuning TST encoder configuration"
    task_adaptation = "original performance-regression supervision replaced by common landscape-property supervision"
    training_objective = (
        "common landscape-property objective; original TransOptAS objective is optimizer-performance regression"
    )

    def __init__(self, dimension: int, config: EmbedderConfig):
        self.config = config
        self.encoder = _TransOptAS2024Encoder(dimension + 1)

    def fit(self, train_samples, val_samples=None):
        # Public no-tuning experiment: 200 epochs, lr_max=.001, batch=400.
        self.encoder = fit_supervised_encoder(
            self.encoder,
            train_samples,
            val_samples,
            self.encoder.embedding_dim,
            self.config.device,
            self.config.seed,
            min(int(self.config.epochs), 200),
            min(400, max(1, len(train_samples))),
            1e-3,
            5 if self.config.training_profile == "published" else max(1, int(self.config.patience)),
            tensorizer=_transoptas_2024_tensorizer,
            min_delta=1e-3 if self.config.training_profile == "published" else 1e-5,
            optimizer_name="adam",
            weight_decay=0.0,
        )
        return self

    def transform(self, samples):
        return encode_in_batches(
            self.encoder,
            samples,
            self.config.device,
            min(400, max(1, len(samples))),
            tensorizer=_transoptas_2024_tensorizer,
        )




class TransOptAS2025FeaturesEmbedder(LandscapeEmbedder):
    """TransOptAS landscape-feature configuration reported by Cenikj et al. (2025).

    The comparison paper reports a 50-D embedding, two encoder layers, two attention
    heads, 100 epochs and early stopping (min improvement 1e-3 for 3 epochs). The
    TST source defaults are used for unreported per-head key/value widths, i.e.
    d_k=d_v=d_model/n_heads=25. As with the 2024 adapter, this benchmark replaces
    the original *algorithm-performance* supervision with the common landscape
    property target, so the resulting weights are deliberately not called the
    published TransOptAS features.
    """

    name = "transoptas_2025_features_adapted"
    paper_faithful = False
    requires_training = True
    fidelity_class = "published_configuration_reimplemented_retrained_target"
    implementation_fidelity = (
        "2025 comparison-paper TransOptAS feature input convention/architecture/training schedule: "
        "raw X + y scaled to [0,1], 50-D, 2 layers, 2 heads, 100 epochs, "
        "min_delta=0.001/patience=3; "
        "training target adapted to common landscape properties"
    )
    source_fidelity = (
        "published 2025 TransOptAS feature configuration; unreported d_k/d_v use the "
        "underlying TST default d_model/n_heads"
    )
    task_adaptation = "algorithm-performance regression replaced by common landscape-property supervision"
    training_objective = "common landscape-property objective (not published TransOptAS performance target)"

    def __init__(self, dimension: int, config: EmbedderConfig):
        self.config = config
        self.encoder = _TransOptASEncoder(
            dimension + 1, d_model=50, n_heads=2, n_layers=2,
            d_k=25, d_v=25, d_ff=256, dropout=0.1
        )

    def fit(self, train_samples, val_samples=None):
        self.encoder = fit_supervised_encoder(
            self.encoder, train_samples, val_samples, self.encoder.embedding_dim,
            self.config.device, self.config.seed, min(int(self.config.epochs), 100),
            min(400, max(1, len(train_samples))), 1e-3,
            3 if self.config.training_profile == "published" else max(1, int(self.config.patience)),
            tensorizer=_transoptas_2025_tensorizer,
            min_delta=1e-3 if self.config.training_profile == "published" else 1e-5,
            optimizer_name="adam", weight_decay=0.0,
        )
        return self

    def transform(self, samples):
        return encode_in_batches(
            self.encoder, samples, self.config.device,
            min(400, max(1, len(samples))), tensorizer=_transoptas_2025_tensorizer
        )


# Backwards-compatible class/name. The implementation is now the exact 2024 backbone.
TransOptASLikeEmbedder = TransOptAS2024Embedder


# ---------------------------------------------------------------------------
# NeurELA (ICLR 2025): source-faithful Feature_Extractor
# ---------------------------------------------------------------------------


def _neurela_tensorizer(samples: Sequence[LandscapeSample]) -> torch.Tensor:
    """Reproduce official ``Feature_Extractor._run`` preprocessing exactly.

    The released source uses ``xs`` exactly as supplied and min-max normalizes only
    ``ys``. It then concatenates every coordinate with the corresponding normalized
    objective and transposes B,N,D,2 -> B,D,N,2. Any external optimizer-side scaling
    of decision variables therefore belongs to the caller/environment, not NeurELA.
    """
    rows: list[np.ndarray] = []
    for s in samples:
        X = np.asarray(s.X, dtype=np.float32)
        y = np.asarray(s.y, dtype=np.float32)
        denom = float(y.max() - y.min())
        yn = (y - y.min()) / (denom + 1e-12)
        pair = np.stack(
            [X.T, np.broadcast_to(yn[None, :], (s.dimension, len(yn)))], axis=-1
        )
        rows.append(pair.astype(np.float32))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


class _NeurELAPositionalEncoding:
    def __init__(self, d_model: int, max_len: int = 512):
        encoding = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        two_i = torch.arange(0, d_model, step=2, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(pos / (10000 ** (two_i / d_model)))
        encoding[:, 1::2] = torch.cos(pos / (10000 ** (two_i / d_model)))
        self.encoding = encoding

    def get_pe(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.encoding[:seq_len].to(device=device, dtype=dtype)


class _NeurELAMultiHeadAttention(nn.Module):
    """Exact parameterization used in Neur-ELA/feature_extractor/attention_block.py."""

    def __init__(self, n_heads: int, input_dim: int, embed_dim: int, val_dim: int | None = None, key_dim: int | None = None):
        super().__init__()
        if val_dim is None:
            val_dim = embed_dim // n_heads
        if key_dim is None:
            key_dim = val_dim
        self.n_heads = int(n_heads)
        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.val_dim = int(val_dim)
        self.key_dim = int(key_dim)
        self.norm_factor = 1.0 / math.sqrt(self.key_dim)
        self.W_query = nn.Parameter(torch.randn(n_heads, input_dim, self.key_dim))
        self.W_key = nn.Parameter(torch.randn(n_heads, input_dim, self.key_dim))
        self.W_val = nn.Parameter(torch.randn(n_heads, input_dim, self.val_dim))
        self.W_out = nn.Parameter(torch.randn(n_heads, self.val_dim, embed_dim))

    def forward(self, q: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = q
        batch_size, graph_size, input_dim = h.size()
        n_query = q.size(1)
        hflat = h.contiguous().view(-1, input_dim)
        qflat = q.contiguous().view(-1, input_dim)
        shp = (self.n_heads, batch_size, graph_size, -1)
        shp_q = (self.n_heads, batch_size, n_query, -1)
        Q = torch.matmul(qflat, self.W_query).view(shp_q)
        K = torch.matmul(hflat, self.W_key).view(shp)
        V = torch.matmul(hflat, self.W_val).view(shp)
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))
        attn = F.softmax(compatibility, dim=-1)
        heads = torch.matmul(attn, V)
        return torch.mm(
            heads.permute(1, 2, 0, 3).contiguous().view(-1, self.n_heads * self.val_dim),
            self.W_out.view(-1, self.embed_dim),
        ).view(batch_size, n_query, self.embed_dim)


class _NeurELAMultiHeadEncoder(nn.Module):
    def __init__(self, n_heads: int = 1, embed_dim: int = 16, feed_forward_hidden: int = 16):
        super().__init__()
        self.MHA = _NeurELAMultiHeadAttention(n_heads, embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.FF = nn.Sequential(
            nn.Linear(embed_dim, feed_forward_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_hidden, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.MHA(x) + x)
        return self.norm2(self.FF(x) + x)


class _NeurELAFeatureExtractor(nn.Module):
    """Exact h=16,n_heads=1,n_layers=1 NeurELA Feature_Extractor backbone.

    The official module returns one 16-D vector per individual. ``forward`` here
    additionally averages those individual features to form a single landscape
    embedding, as needed by this benchmark. ``forward_individuals`` exposes the
    original return value.
    """

    embedding_dim = 16

    def __init__(self, hidden_dim: int = 16, n_layers: int = 1):
        super().__init__()
        self.embedder = nn.Linear(2, hidden_dim, bias=False)
        self.position_encoder = _NeurELAPositionalEncoding(hidden_dim, 512)
        self.dimension_encoder = nn.Sequential(
            *[_NeurELAMultiHeadEncoder(1, hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.individual_encoder = nn.Sequential(
            *[_NeurELAMultiHeadEncoder(1, hidden_dim, hidden_dim) for _ in range(n_layers)]
        )
        self.hidden_dim = hidden_dim

    def forward_individuals(self, pair: torch.Tensor) -> torch.Tensor:
        # pair: B,D,N,2. This exactly starts after Feature_Extractor's numpy preprocessing.
        bs, dim, pop_size, _ = pair.shape
        h_ij = self.embedder(pair).view(-1, pop_size, self.hidden_dim)
        o_ij = self.dimension_encoder(h_ij).view(bs, dim, pop_size, self.hidden_dim)
        o_i = o_ij.permute(0, 2, 1, 3).contiguous().view(-1, dim, self.hidden_dim)
        o_i = o_i + self.position_encoder.get_pe(dim, o_i.device, o_i.dtype) * 0.5
        out = self.individual_encoder(o_i).view(bs, pop_size, dim, self.hidden_dim)
        return torch.mean(out, dim=-2)  # official return: B,N,H

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.forward_individuals(pair).mean(dim=1)


NEURELA_OFFICIAL_CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/MetaEvo/Neur-ELA/main/20240423T094221.pkl"
)


def _load_neurela_flat_checkpoint(path: str | Path, model: nn.Module) -> nn.Module:
    """Reproduce official zero-shot.py vector2nn exactly (sequential parameter fill)."""
    with open(path, "rb") as f:
        flat = np.asarray(pickle.load(f), dtype=np.float32).reshape(-1)
    expected = sum(p.numel() for p in model.parameters())
    if len(flat) != expected:
        raise ValueError(f"NeurELA checkpoint has {len(flat)} values, expected {expected}")
    ptr = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[ptr : ptr + n]).reshape_as(p))
            ptr += n
    return model


def _resolve_neurela_checkpoint(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    env = os.environ.get("NEURELA_CHECKPOINT")
    if env:
        p = Path(env).expanduser()
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    cache = Path.home() / ".cache" / "cma_landscape_embeddings" / "neurela" / "20240423T094221.pkl"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(NEURELA_OFFICIAL_CHECKPOINT_URL, cache)
        except Exception as exc:  # pragma: no cover - depends on runtime network
            raise RuntimeError(
                "Official NeurELA checkpoint is required. Set NEURELA_CHECKPOINT=/path/to/20240423T094221.pkl "
                "or allow access to the official GitHub raw file."
            ) from exc
    return cache


class NeurELAOfficialEmbedder(LandscapeEmbedder):
    """Official NeurELA architecture + official released zero-shot weight vector."""

    name = "neurela_official"
    paper_faithful = False
    requires_training = False
    fidelity_class = "official_checkpoint_reimplemented_backbone_custom_pooling"
    implementation_fidelity = (
        "exact released Feature_Extractor h=16,n_heads=1,n_layers=1 and official 20240423T094221.pkl weights; "
        "benchmark-specific mean over the official per-individual outputs is added to obtain one landscape vector"
    )
    source_fidelity = "official source architecture + official released flat checkpoint"
    task_adaptation = "mean pooling over official B,N,16 output to satisfy point-set -> one-vector benchmark"
    published_weights_used = True
    training_objective = "official pretrained MetaBBO/neuroevolution objective"

    def __init__(self, dimension: int, config: EmbedderConfig, checkpoint_path: str | None = None):
        self.config = config
        self.dimension = dimension
        self.encoder = _NeurELAFeatureExtractor(hidden_dim=16, n_layers=1)
        ckpt = _resolve_neurela_checkpoint(checkpoint_path)
        self.encoder = _load_neurela_flat_checkpoint(ckpt, self.encoder)
        self.encoder.eval()

    def transform(self, samples):
        return encode_in_batches(
            self.encoder,
            samples,
            self.config.device,
            self.config.batch_size,
            tensorizer=_neurela_tensorizer,
        )


class NeurELASupervisedEmbedder(LandscapeEmbedder):
    """Exact NeurELA architecture, re-trained under the common probing objective."""

    name = "neurela_supervised"
    paper_faithful = False
    requires_training = True
    fidelity_class = "official_source_backbone_reimplemented_retrained_target"
    implementation_fidelity = (
        "source-faithful Feature_Extractor h=16/n_heads=1/n_layers=1; supervision intentionally adapted"
    )
    source_fidelity = "official Feature_Extractor architecture and preprocessing"
    task_adaptation = "weights trained with common landscape-property supervision; official checkpoint not used"
    training_objective = (
        "common landscape-property objective; original released weights are learned by MetaBBO neuroevolution"
    )

    def __init__(self, dimension: int, config: EmbedderConfig):
        self.config = config
        self.dimension = dimension
        self.encoder = _NeurELAFeatureExtractor(hidden_dim=16, n_layers=1)

    def fit(self, train_samples, val_samples=None):
        self.encoder = fit_supervised_encoder(
            self.encoder,
            train_samples,
            val_samples,
            self.encoder.embedding_dim,
            self.config.device,
            self.config.seed,
            self.config.epochs,
            self.config.batch_size,
            self.config.learning_rate,
            self.config.patience,
            tensorizer=_neurela_tensorizer,
        )
        return self

    def transform(self, samples):
        return encode_in_batches(
            self.encoder,
            samples,
            self.config.device,
            self.config.batch_size,
            tensorizer=_neurela_tensorizer,
        )


# Backwards-compatible name; now points to the source-faithful supervised adaptation.
NeurELALikeEmbedder = NeurELASupervisedEmbedder
