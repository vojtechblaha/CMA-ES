from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import EmbedderConfig, LandscapeEmbedder
from ..data.dataset import LandscapeSample
from ..models.torch_training import seed_everything


class _DoE2VecVAE(nn.Module):
    """Architecture-equivalent port of the authors' TensorFlow ``models.VAE``.

    Encoder: n -> n/2 ReLU -> n/4 ReLU -> z_mean,z_log_var
    Decoder: z -> n/4 ReLU -> n/2 ReLU -> n Sigmoid
    """

    def __init__(self, sample_size: int, latent_dim: int):
        super().__init__()
        h1 = int(sample_size / 2)
        h2 = int(sample_size / 4)
        if h2 < 1:
            raise ValueError("DoE2Vec requires at least 4 fixed-DoE evaluations")
        self.sample_size = int(sample_size)
        self.latent_dim = int(latent_dim)
        self.enc1 = nn.Linear(sample_size, h1)
        self.enc2 = nn.Linear(h1, h2)
        self.z_mean = nn.Linear(h2, latent_dim)
        self.z_log_var = nn.Linear(h2, latent_dim)
        self.dec1 = nn.Linear(latent_dim, h2)
        self.dec2 = nn.Linear(h2, h1)
        self.dec_out = nn.Linear(h1, sample_size)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.relu(self.enc1(x))
        h = torch.relu(self.enc2(h))
        mean = self.z_mean(h)
        log_var = self.z_log_var(h)
        eps = torch.randn_like(mean)
        z = mean + torch.exp(0.5 * log_var) * eps
        return mean, log_var, z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.dec1(z))
        h = torch.relu(self.dec2(h))
        return torch.sigmoid(self.dec_out(h))

    def forward(self, x: torch.Tensor):
        mean, log_var, z = self.encode(x)
        reconstruction = self.decode(z)
        return mean, log_var, z, reconstruction


class DoE2VecCMAAdapterEmbedder(LandscapeEmbedder):
    """DoE2Vec's exact VAE on a fixed Sobol DoE, adapted to CMA trajectories.

    Published DoE2Vec does *not* accept arbitrary point clouds: every landscape is
    evaluated on exactly the same unscrambled Sobol design of size 2**m and only the
    row-normalized y vector enters the VAE. A CMA history violates that input contract.

    This adapter therefore makes the unavoidable discrepancy explicit: it maps each
    normalized CMA history onto the largest canonical Sobol design (2**m <= N) via
    nearest-observation interpolation, then applies the exact published VAE
    architecture/loss/training recipe. No chronological ordering is ever exposed to
    the network.
    """

    name = "doe2vec_cma_adapter"
    paper_faithful = False
    requires_training = True
    fidelity_class = "published_model_reimplemented_input_contract_adapted"
    implementation_fidelity = (
        "paper/source-faithful DoE2Vec VAE architecture, row normalization, fixed Sobol semantics, "
        "MSE+beta-KL loss and 100-epoch Adam recipe; CMA->fixed-DoE interpolation is benchmark-specific"
    )
    source_fidelity = "published seven-layer VAE and fixed Sobol DoE semantics"
    task_adaptation = "arbitrary CMA samples are nearest-mapped to a canonical Sobol DoE before y-only encoding"
    training_objective = "published self-supervised VAE reconstruction + KL (beta=0.001)"

    def __init__(self, config: EmbedderConfig, beta: float = 1e-3, published_latent_dim: int = 24):
        self.config = config
        self.beta = float(beta)
        self.published_latent_dim = int(published_latent_dim)
        self.model: _DoE2VecVAE | None = None
        self.sample_size: int | None = None
        self.m: int | None = None

    @staticmethod
    def _published_sample_size(n_observed: int) -> tuple[int, int]:
        """Return (m,2**m), never using a trimmed non-Sobol-prefix design."""
        if n_observed < 4:
            raise ValueError("DoE2Vec requires >=4 observations")
        # Published experiments use m=8 (256 points). For earlier CMA states with
        # fewer than 256 observations, the adapter must reduce m because the required
        # fixed DoE cannot otherwise be populated. This reduction is benchmark-specific.
        m = min(8, int(math.floor(math.log2(n_observed))))
        return m, 2**m

    @staticmethod
    def _reference_design(m: int, d: int) -> np.ndarray:
        try:
            from scipy.stats import qmc
        except ImportError as exc:
            raise RuntimeError("DoE2Vec adapter requires scipy") from exc
        # Exact doe2vec source: qmc.Sobol(d=dim, scramble=False, seed=seed).random_base2(m)
        sampler = qmc.Sobol(d=d, scramble=False, seed=0)
        return sampler.random_base2(m=m).astype(np.float32)

    @classmethod
    def _matrix(cls, samples: Sequence[LandscapeSample], m: int | None = None) -> np.ndarray:
        if not samples:
            return np.empty((0, 0), dtype=np.float32)
        if m is None:
            m, _ = cls._published_sample_size(min(len(s.y) for s in samples))
        ref_n = 2**m
        rows: list[np.ndarray] = []
        for s in samples:
            X = np.asarray(s.X, dtype=np.float32)
            y = np.asarray(s.y, dtype=np.float32)
            if len(y) < ref_n:
                raise ValueError(f"Need at least {ref_n} observations, got {len(y)}")

            lo = np.asarray(
                s.lower_bounds if s.lower_bounds is not None else np.min(X, axis=0), dtype=np.float32
            )
            hi = np.asarray(
                s.upper_bounds if s.upper_bounds is not None else np.max(X, axis=0), dtype=np.float32
            )
            Xn = np.clip((X - lo[None, :]) / (hi - lo + 1e-12)[None, :], 0.0, 1.0)

            # Exact DoE2Vec source normalizes each function/row independently.
            y_min = float(np.min(y))
            y_max = float(np.max(y))
            yn = (y - y_min) / (y_max - y_min + 1e-12)

            ref = cls._reference_design(m, s.dimension)
            mapped = np.empty(ref_n, dtype=np.float32)
            for start in range(0, ref_n, 256):
                r = ref[start : start + 256]
                dist2 = ((r[:, None, :] - Xn[None, :, :]) ** 2).sum(axis=2)
                mapped[start : start + len(r)] = yn[np.argmin(dist2, axis=1)]
            rows.append(mapped)
        return np.stack(rows).astype(np.float32)

    @staticmethod
    def _loss(reconstruction, x, mean, log_var, beta: float):
        # Exact TF source uses reduce_mean over ALL data/input entries for both terms.
        reconstruction_loss = torch.mean((x - reconstruction) ** 2)
        kl = -0.5 * (1.0 + log_var - mean.square() - torch.exp(log_var))
        kl_loss = torch.mean(kl)
        return reconstruction_loss + beta * kl_loss

    def fit(self, train_samples, val_samples=None):
        if not train_samples:
            raise ValueError("No training samples")
        seed_everything(self.config.seed)
        self.m, self.sample_size = self._published_sample_size(min(len(s.y) for s in train_samples))
        if self.config.training_profile == "published":
            # VAE-24 is the paper's main downstream representation. Tiny early CMA
            # prefixes cannot host ls=24 because DoE2Vec requires ls<n/4, so only in
            # that unavoidable adapter case use the largest valid latent dimension.
            latent = min(self.published_latent_dim, max(1, self.sample_size // 4 - 1))
        else:
            latent = int(self.config.latent_dim)
        if latent <= 0 or latent >= self.sample_size // 4:
            raise ValueError(
                f"DoE2Vec requires 0 < latent_dim < n/4; got latent={latent}, n={self.sample_size}."
            )
        self.model = _DoE2VecVAE(self.sample_size, latent).to(self.config.device)

        X = torch.tensor(self._matrix(train_samples, self.m), dtype=torch.float32)
        # Exact package recipe: Adam defaults, batch_size=128, shuffle=True, 100 epochs.
        loader = DataLoader(
            TensorDataset(X), batch_size=min(128, len(X)), shuffle=True
        )
        opt = torch.optim.Adam(self.model.parameters())

        # Do not early-stop: official fit() runs the requested 100 epochs. The project
        # --epochs option can shorten smoke tests but cannot make published profile exceed 100.
        epochs = min(int(self.config.epochs), 100)
        for _ in range(epochs):
            self.model.train()
            for (xb,) in loader:
                xb = xb.to(self.config.device)
                mean, log_var, _z, recon = self.model(xb)
                loss = self._loss(recon, xb, mean, log_var, self.beta)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        # Published doe2vec training is fixed-epoch training; there is no validation
        # checkpoint selection.  Keep the final epoch exactly, even though the common
        # benchmark supplies a validation split for other trainable methods.
        self.model.eval()
        return self

    def transform(self, samples):
        if self.model is None or self.m is None:
            raise RuntimeError("Call fit first")
        X = torch.tensor(self._matrix(samples, self.m), dtype=torch.float32, device=self.config.device)
        with torch.no_grad():
            # Official doe_model.encode() returns z_mean for VAE models.
            mean, _log_var, _z = self.model.encode(X)
        return mean.cpu().numpy().astype(np.float32)


class DoE2Vec2025LS32CMAAdapterEmbedder(DoE2VecCMAAdapterEmbedder):
    """CMA adapter using the 32-D latent chosen in the 2025 comparison study."""

    name = "doe2vec_2025_ls32_cma_adapter"
    implementation_fidelity = (
        "DoE2Vec VAE/fixed-DoE semantics with latent size 32 as in Cenikj et al. 2025; "
        "CMA->fixed-DoE interpolation remains benchmark-specific"
    )

    def __init__(self, config: EmbedderConfig, beta: float = 1e-3):
        super().__init__(config, beta=beta, published_latent_dim=32)


# Legacy name retained for command compatibility.
DoE2VecAdaptedEmbedder = DoE2VecCMAAdapterEmbedder
