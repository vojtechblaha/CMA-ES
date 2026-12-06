from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..data.dataset import LandscapeSample


class LandscapeEmbedder(ABC):
    name: str = "base"
    paper_faithful: bool = False
    requires_training: bool = False
    implementation_fidelity: str = "custom"
    training_objective: str = "none"
    source_fidelity: str = "custom"
    task_adaptation: str = "none"
    published_weights_used: bool = False
    # Machine-readable audit label. This is deliberately more nuanced than the
    # historical paper_faithful boolean.
    fidelity_class: str = "custom"

    def fit(
        self,
        train_samples: Sequence[LandscapeSample],
        val_samples: Sequence[LandscapeSample] | None = None,
    ) -> "LandscapeEmbedder":
        return self

    @abstractmethod
    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(
        self,
        train_samples: Sequence[LandscapeSample],
        val_samples: Sequence[LandscapeSample] | None = None,
    ) -> np.ndarray:
        return self.fit(train_samples, val_samples).transform(train_samples)


@dataclass
class EmbedderConfig:
    device: str = "cpu"
    seed: int = 42
    latent_dim: int = 64
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-3
    patience: int = 15
    training_profile: str = "published"  # published | common
    ela_n_jobs: int | None = None
    ela_cache_dir: str | None = None


def robust_normalize_sample(sample: LandscapeSample) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an arbitrary CMA point cloud for trainable set encoders.

    X is robust-standardized per coordinate. y is replaced by a Gaussianized rank-like
    value in [-1, 1]. Fixed published methods (DeepELA/ELA/TabPFN) receive raw data and
    do not use this helper.
    """
    X = np.asarray(sample.X, dtype=np.float32)
    y = np.asarray(sample.y, dtype=np.float32)
    med = np.median(X, axis=0, keepdims=True)
    q25 = np.quantile(X, 0.25, axis=0, keepdims=True)
    q75 = np.quantile(X, 0.75, axis=0, keepdims=True)
    scale = q75 - q25
    std = np.std(X, axis=0, keepdims=True)
    scale = np.where(scale > 1e-8, scale, np.where(std > 1e-8, std, 1.0))
    Xn = np.clip((X - med) / scale, -10.0, 10.0)
    order = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(np.float32)
    yn = 2.0 * (order + 0.5) / max(len(y), 1) - 1.0
    return Xn.astype(np.float32), yn.astype(np.float32)
