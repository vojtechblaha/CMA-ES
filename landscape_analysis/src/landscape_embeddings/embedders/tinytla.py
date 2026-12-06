from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

from .base import LandscapeEmbedder
from ..data.dataset import LandscapeSample


@dataclass(frozen=True)
class _PersistenceImageSpec:
    birth_range: tuple[float, float]
    pers_range: tuple[float, float]
    pixel_size: float
    expected: int


class _TinyTLABase(LandscapeEmbedder):
    requires_training = False
    training_objective = "none"

    @staticmethod
    def _pca_no_reduction(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n_components = min(X.shape[0], X.shape[1])
        Xp = PCA(n_components=n_components, svd_solver="full").fit_transform(X)
        if n_components < X.shape[1]:
            Xp = np.pad(Xp, ((0, 0), (0, X.shape[1] - n_components)))
        return Xp

    @classmethod
    def _axis_transform(cls, X: np.ndarray) -> np.ndarray:
        """Original TinyTLA Axis transformation: PCA, then each axis -> [-1,1]."""
        Xp = cls._pca_no_reduction(X)
        lo = np.min(Xp, axis=0, keepdims=True)
        hi = np.max(Xp, axis=0, keepdims=True)
        span = hi - lo
        out = np.zeros_like(Xp)
        active = span[0] > 1e-12
        out[:, active] = 2.0 * (Xp[:, active] - lo[:, active]) / span[:, active] - 1.0
        return out

    @classmethod
    def _volume_transform(cls, X: np.ndarray) -> np.ndarray:
        """Original Volume transform: PCA then one scalar so AABB hypervolume is 1."""
        Xp = cls._pca_no_reduction(X)
        spans = np.ptp(Xp, axis=0)
        active = spans > 1e-12
        if not np.any(active):
            return Xp
        volume = float(np.prod(spans[active]))
        if not np.isfinite(volume) or volume <= 1e-18:
            return Xp
        # One shared multiplier preserves aspect ratio.
        scale = volume ** (-1.0 / int(np.sum(active)))
        return Xp * scale

    @staticmethod
    def _minmax_columns(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        lo = np.min(a, axis=0, keepdims=True)
        hi = np.max(a, axis=0, keepdims=True)
        return (a - lo) / (hi - lo + 1e-12)

    @staticmethod
    def _normalized_distance_matrix(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        Xd = pairwise_distances(np.asarray(X, dtype=np.float64), metric="euclidean")
        Yd = pairwise_distances(np.asarray(y, dtype=np.float64).reshape(-1, 1), metric="euclidean")
        max_x = float(np.max(Xd))
        max_y = float(np.max(Yd))
        if max_x > 0:
            Xd /= max_x
        if max_y > 0:
            Yd /= max_y
        D = float(alpha) * Xd + (1.0 - float(alpha)) * Yd
        np.fill_diagonal(D, 0.0)
        return D

    @staticmethod
    def _persistence_image(
        diagram: np.ndarray,
        spec: _PersistenceImageSpec,
        kernel_size: float,
    ) -> np.ndarray:
        """Numerically reproduce the historical ``PersistenceImages==1.3.3`` path.

        The TinyTLA code references Francis Motta's ``PersistenceImages`` package.
        For its isotropic Gaussian case the package has a compact closed-form path:
        convert birth/death to birth/persistence, apply the default linear-ramp
        weighting, integrate an isotropic Gaussian CDF over every pixel, and sum.
        We implement that exact path locally to avoid depending on an unmaintained
        Python-2018 package while keeping its numerical semantics.
        """
        from scipy.special import erfc

        dgm = np.asarray(diagram, dtype=np.float64).copy()
        if dgm.size:
            dgm = dgm[np.isfinite(dgm[:, 1])]
        if dgm.size == 0:
            return np.zeros(spec.expected, dtype=np.float64)

        # Historical PersistenceImages.PersistenceImager.transform(skew=True).
        birth = dgm[:, 0]
        pers = dgm[:, 1] - dgm[:, 0]

        # weighting_fxns.linear_ramp defaults: low=0, high=1, start=0, end=1.
        weights = np.where(pers < 0.0, 0.0, np.where(pers > 1.0, 1.0, pers))

        b0, b1 = map(float, spec.birth_range)
        p0, p1 = map(float, spec.pers_range)
        px = float(spec.pixel_size)
        # Mirrors PersistenceImages._create_mesh for commensurable paper ranges.
        width = b1 - b0
        height = p1 - p0
        rb = int(width / px)
        rp = int(height / px)
        bpnts = np.linspace(b0, b1 + px, rb + 1, endpoint=False, dtype=np.float64)
        ppnts = np.linspace(p0, p1 + px, rp + 1, endpoint=False, dtype=np.float64)

        # In PersistenceImages scalar sigma denotes *variance*; the optimized path
        # divides CDF coordinates by sqrt(sigma).
        std = float(np.sqrt(kernel_size))
        image = np.zeros((rb, rp), dtype=np.float64)
        root2 = np.sqrt(2.0)
        for b, p, w in zip(birth, pers, weights):
            ncdf_b = erfc(-(bpnts - b) / std / root2) / 2.0
            ncdf_p = erfc(-(ppnts - p) / std / root2) / 2.0
            cdf = ncdf_p[None, :] * ncdf_b[:, None]
            image += w * (cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1])

        flat = image.astype(np.float64, copy=False).reshape(-1)
        if flat.size != spec.expected:
            raise RuntimeError(f"Persistence image produced {flat.size} values, expected {spec.expected}.")
        return flat

    @staticmethod
    def _diagrams(D: np.ndarray):
        try:
            from ripser import ripser
        except ImportError as exc:
            raise RuntimeError("TinyTLA requires ripser: pip install -e '.[topology]'") from exc
        return ripser(D, distance_matrix=True, maxdim=2, thresh=1.0)["dgms"]


class TinyTLAOriginalEmbedder(_TinyTLABase):
    """TinyTLA exactly as specified in Petelin et al., Swarm Evol. Comput. 2024.

    The original method concatenates six persistence images: H0/H1/H2 for both
    Axis and Volume transformations. The stated discretization yields
    2 * (100 + 10_000 + 10_000) = 40_200 features.
    """

    name = "tinytla_original"
    paper_faithful = True
    fidelity_class = "paper_spec_reimplementation_no_upstream_source_verification"
    implementation_fidelity = (
        "paper-spec TinyTLA-2024 pipeline using ripser + numerically exact PersistenceImages-1.3.3 image semantics: Axis+Volume, "
        "alpha=0.2, smoothing=0.0002, H0/H1/H2, 40,200 features"
    )

    H0_SPEC = _PersistenceImageSpec((0.0, 0.01), (0.0, 1.0), 0.01, 100)
    H12_SPEC = _PersistenceImageSpec((0.0, 1.0), (0.0, 1.0), 0.01, 10_000)

    def __init__(self, alpha: float = 0.2, kernel_size: float = 0.0002):
        self.alpha = float(alpha)
        self.kernel_size = float(kernel_size)

    def _features_for_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        D = self._normalized_distance_matrix(X, y, self.alpha)
        dgms = self._diagrams(D)
        return np.concatenate(
            [
                self._persistence_image(dgms[0], self.H0_SPEC, self.kernel_size),
                self._persistence_image(dgms[1], self.H12_SPEC, self.kernel_size),
                self._persistence_image(dgms[2], self.H12_SPEC, self.kernel_size),
            ]
        ).astype(np.float64, copy=False)

    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for sample in samples:
            # Original paper explicitly transforms X only; y is not min-max scaled here.
            X = np.asarray(sample.X, dtype=np.float64)
            y = np.asarray(sample.y, dtype=np.float64)
            axis = self._features_for_transform(self._axis_transform(X), y)
            volume = self._features_for_transform(self._volume_transform(X), y)
            rows.append(np.concatenate([axis, volume]).astype(np.float64, copy=False))
        return np.stack(rows, axis=0) if rows else np.empty((0, 40_200), dtype=np.float64)


class TinyTLA2025Embedder(_TinyTLABase):
    """Exact TinyTLA configuration used in the 2025 representation comparison.

    This is intentionally separate from the original 2024 method. The later study,
    in consultation with TinyTLA's authors, uses per-instance [0,1] scaling of X/y,
    Volume only, alpha=.3, smoothing=.002 and 5,050 output features.
    """

    name = "tinytla_2025"
    paper_faithful = True
    fidelity_class = "paper_spec_reimplementation_no_upstream_source_verification"
    implementation_fidelity = (
        "paper-spec TinyTLA configuration from the 2025 comparison using numerically exact historical PersistenceImages-1.3.3 image semantics: per-instance [0,1] X/y, "
        "Volume only, alpha=0.3, smoothing=0.002, 5,050 features"
    )

    H0_SPEC = _PersistenceImageSpec((0.0, 0.02), (0.0, 1.0), 0.02, 50)
    H12_SPEC = _PersistenceImageSpec((0.0, 1.0), (0.0, 1.0), 0.02, 2_500)

    def __init__(self, alpha: float = 0.3, kernel_size: float = 0.002):
        self.alpha = float(alpha)
        self.kernel_size = float(kernel_size)

    def transform(self, samples: Sequence[LandscapeSample]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for sample in samples:
            X = self._minmax_columns(np.asarray(sample.X, dtype=np.float64))
            y = self._minmax_columns(np.asarray(sample.y, dtype=np.float64).reshape(-1, 1)).reshape(-1)
            X = self._volume_transform(X)
            D = self._normalized_distance_matrix(X, y, self.alpha)
            dgms = self._diagrams(D)
            rows.append(
                np.concatenate(
                    [
                        self._persistence_image(dgms[0], self.H0_SPEC, self.kernel_size),
                        self._persistence_image(dgms[1], self.H12_SPEC, self.kernel_size),
                        self._persistence_image(dgms[2], self.H12_SPEC, self.kernel_size),
                    ]
                ).astype(np.float64, copy=False)
            )
        return np.stack(rows, axis=0) if rows else np.empty((0, 5_050), dtype=np.float64)


# Legacy alias retained so old experiment commands do not silently change behavior.
# It maps to the 2025 5,050-D setup because that is what v0.3 intended to implement.
TinyTLAApproxEmbedder = TinyTLA2025Embedder
