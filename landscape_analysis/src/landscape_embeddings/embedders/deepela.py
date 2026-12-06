from __future__ import annotations

from collections.abc import Mapping
from typing import Sequence

import numpy as np
import pandas as pd

from .base import LandscapeEmbedder
from ..data.dataset import LandscapeSample


class DeepELAEmbedder(LandscapeEmbedder):
    """Thin adapter around the *official* DeepELA loaders/checkpoints.

    No network is reimplemented here.  ``model_variant``, ``stride`` and
    ``repetitions`` are passed to the upstream loader/call.  Raw coordinates and
    raw objective values are forwarded unchanged because the official KNNEmbedding
    performs its own per-sample standardization.
    """

    name = "deepela"
    paper_faithful = True
    implementation_fidelity = "official DeepELA implementation/checkpoint"
    training_objective = "published self-supervised pretraining"

    source_fidelity = "official upstream loader and checkpoint"
    task_adaptation = "none; output dictionary is converted to a numeric vector without reordering"
    published_weights_used = True
    fidelity_class = "official_upstream_checkpoint"

    def __init__(
        self,
        model_variant: str = "medium_50d_v1",
        stride: int | None = None,
        repetitions: int | None = None,
        device: str = "cpu",
    ):
        self.model_variant = model_variant
        # None means: use the exact loader/checkpoint default. For medium_50d_v1 this
        # is currently stride=1 and repetitions=10 in the official implementation.
        self.stride = stride
        self.repetitions = repetitions
        self.device = device
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        try:
            import pflacco.deep_ela as de
        except ImportError as exc:
            raise RuntimeError(
                "DeepELA requires the official mvseiler/deep_ela extension. "
                "Run scripts/install_deepela.sh."
            ) from exc
        loader_name = f"load_{self.model_variant}"
        if not hasattr(de, loader_name):
            available = sorted(x for x in dir(de) if x.startswith("load_"))
            raise RuntimeError(f"DeepELA loader {loader_name!r} unavailable; found {available}")
        loader = getattr(de, loader_name)
        kwargs = {"device": self.device}
        if self.stride is not None:
            kwargs["stride"] = self.stride
        if self.repetitions is not None:
            kwargs["repetitions"] = self.repetitions
        self.model = loader(**kwargs)

    @staticmethod
    def _flatten(value) -> np.ndarray:
        if isinstance(value, Mapping):
            vals = []
            # DeepELA constructs X0, X1, ... in embedding order. Preserve mapping
            # insertion order; lexicographic sorting would incorrectly place X10 before X2.
            for k, v in value.items():
                if np.isscalar(v):
                    vals.append(float(v))
                else:
                    vals.extend(np.asarray(v, dtype=float).reshape(-1).tolist())
            return np.asarray(vals, dtype=np.float32)
        if hasattr(value, "to_numpy"):
            value = value.to_numpy()
        return np.asarray(value, dtype=np.float32).reshape(-1)

    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        self._load()
        rows = []
        assert self.model is not None
        for s in samples:
            # Official DeepELA explicitly asks for raw coordinates/objective values.
            X = pd.DataFrame(s.X)
            y = pd.Series(s.y)
            kwargs = {"include_costs": False}
            if self.stride is not None:
                kwargs["stride"] = self.stride
            if self.repetitions is not None:
                kwargs["repetitions"] = self.repetitions
            try:
                out = self.model(X, y, **kwargs)
            except TypeError:
                kwargs.pop("include_costs", None)
                out = self.model(X, y, **kwargs)
            rows.append(self._flatten(out))
        dims = {len(r) for r in rows}
        if len(dims) != 1:
            raise RuntimeError(f"DeepELA returned inconsistent feature lengths: {dims}")
        return np.stack(rows).astype(np.float32)


class DeepELALarge50DR1Embedder(DeepELAEmbedder):
    """Large-50d checkpoint, one permutation-averaged forward pass (R1)."""

    name = "deepela_large_50d_r1"
    implementation_fidelity = "official DeepELA large_50d_v1 checkpoint, published stride=2, repetitions=1"

    def __init__(self, device: str = "cpu"):
        # stride=2 is the value shipped/published with the large checkpoint.
        super().__init__(model_variant="large_50d_v1", stride=2, repetitions=1, device=device)


class DeepELALarge50DR10Embedder(DeepELAEmbedder):
    """Large-50d checkpoint averaged over ten random dimension-slot permutations."""

    name = "deepela_large_50d_r10"
    implementation_fidelity = "official DeepELA large_50d_v1 checkpoint, published stride=2, repetitions=10"

    def __init__(self, device: str = "cpu"):
        super().__init__(model_variant="large_50d_v1", stride=2, repetitions=10, device=device)


class DeepELAMedium50DR10Embedder(DeepELAEmbedder):
    """Official medium-50d checkpoint at its published stride/repetition settings."""

    name = "deepela_medium_50d_r10"
    implementation_fidelity = "official DeepELA medium_50d_v1 checkpoint, published stride=1, repetitions=10"

    def __init__(self, device: str = "cpu"):
        super().__init__(model_variant="medium_50d_v1", stride=1, repetitions=10, device=device)
