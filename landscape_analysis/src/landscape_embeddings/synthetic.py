from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .cma_collect import _run_seed, run_cma_trajectory
from .data.trajectory import save_trajectory


@dataclass(frozen=True)
class SyntheticGeneratorConfig:
    """Distribution over controlled synthetic landscape families.

    A *function family* samples these parameters once. Its 15 instances then only
    change translation and signed coordinate permutation, so the ground-truth
    landscape parameters remain identical within a family and leave-one-function-out
    evaluation cannot leak a parameter draw through another instance.
    """

    log10_conditioning_min: float = 0.0
    log10_conditioning_max: float = 6.0
    separable_probability: float = 0.35
    interaction_min: float = 0.15
    interaction_max: float = 1.0
    no_multimodality_probability: float = 0.35
    multimodality_min: float = 0.10
    multimodality_max: float = 1.0
    multimodality_frequency_min: int = 1
    multimodality_frequency_max: int = 6
    no_ruggedness_probability: float = 0.25
    ruggedness_min: float = 0.05
    ruggedness_max: float = 1.0
    noiseless_probability: float = 0.50
    log10_noise_std_min: float = -4.0
    log10_noise_std_max: float = -0.7
    effective_dimensionality_min: float = 0.35
    effective_dimensionality_max: float = 1.0
    global_structure_min: float = 0.25
    global_structure_max: float = 2.0
    funnel_bias_min: float = 0.0
    funnel_bias_max: float = 1.5

    def validate(self) -> None:
        for name in (
            "separable_probability",
            "no_multimodality_probability",
            "no_ruggedness_probability",
            "noiseless_probability",
        ):
            v = float(getattr(self, name))
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0,1], got {v}")
        for lo_name, hi_name in (
            ("log10_conditioning_min", "log10_conditioning_max"),
            ("interaction_min", "interaction_max"),
            ("multimodality_min", "multimodality_max"),
            ("ruggedness_min", "ruggedness_max"),
            ("log10_noise_std_min", "log10_noise_std_max"),
            ("effective_dimensionality_min", "effective_dimensionality_max"),
            ("global_structure_min", "global_structure_max"),
            ("funnel_bias_min", "funnel_bias_max"),
        ):
            if float(getattr(self, lo_name)) > float(getattr(self, hi_name)):
                raise ValueError(f"{lo_name} must be <= {hi_name}")
        if self.multimodality_frequency_min < 1 or self.multimodality_frequency_min > self.multimodality_frequency_max:
            raise ValueError("invalid multimodality frequency range")
        if not 0.0 < self.effective_dimensionality_min <= self.effective_dimensionality_max <= 1.0:
            raise ValueError("effective dimensionality range must lie in (0,1]")
        if self.global_structure_min < 0.0 or self.funnel_bias_min < 0.0:
            raise ValueError("global structure and funnel-bias ranges must be non-negative")


@dataclass(frozen=True)
class SyntheticFunctionSpec:
    function_id: int
    log10_conditioning: float
    interaction_strength: float
    multimodality_strength: float
    multimodality_frequency: float
    ruggedness: float
    noise_std: float
    effective_dimensionality_fraction: float
    global_structure_strength: float
    funnel_bias_strength: float
    rotation_pairs: tuple[tuple[int, int, float], ...]
    rugged_phases: tuple[float, ...]

    @property
    def is_separable(self) -> int:
        return int(self.interaction_strength == 0.0)

    @property
    def has_multimodal_component(self) -> int:
        return int(self.multimodality_strength > 0.0)

    @property
    def has_rugged_component(self) -> int:
        return int(self.ruggedness > 0.0)

    @property
    def has_noise(self) -> int:
        return int(self.noise_std > 0.0)

    def targets(self) -> dict[str, float | int]:
        return {
            "is_separable": self.is_separable,
            "has_multimodal_component": self.has_multimodal_component,
            "has_rugged_component": self.has_rugged_component,
            "has_noise": self.has_noise,
            "log10_quadratic_conditioning": float(self.log10_conditioning),
            "interaction_strength": float(self.interaction_strength),
            "multimodality_strength": float(self.multimodality_strength),
            "multimodality_frequency": float(self.multimodality_frequency),
            "ruggedness": float(self.ruggedness),
            "noise_std": float(self.noise_std),
            "effective_dimensionality_fraction": float(self.effective_dimensionality_fraction),
            "global_structure_strength": float(self.global_structure_strength),
            "funnel_bias_strength": float(self.funnel_bias_strength),
        }


@dataclass
class SyntheticCollectConfig:
    dimension: int
    output_dir: Path
    n_functions: int = 200
    instances: int = 15
    budget_per_dim: int = 1000
    sigma0: float = 2.0
    seed: int = 42
    overwrite: bool = False
    generator: SyntheticGeneratorConfig = SyntheticGeneratorConfig()


def _spec_seed(base_seed: int, function_id: int, dimension: int) -> int:
    return int(np.random.SeedSequence([base_seed, function_id, dimension, 991]).generate_state(1)[0])


def make_function_spec(
    function_id: int,
    dimension: int,
    seed: int,
    generator: SyntheticGeneratorConfig | None = None,
) -> SyntheticFunctionSpec:
    """Sample a controlled analytic landscape family with known parameters."""
    g = generator or SyntheticGeneratorConfig()
    g.validate()
    rng = np.random.default_rng(_spec_seed(seed, function_id, dimension))

    logk = float(rng.uniform(g.log10_conditioning_min, g.log10_conditioning_max))
    interaction = (
        0.0
        if rng.random() < g.separable_probability
        else float(rng.uniform(g.interaction_min, g.interaction_max))
    )
    multimodal = (
        0.0
        if rng.random() < g.no_multimodality_probability
        else float(rng.uniform(g.multimodality_min, g.multimodality_max))
    )
    frequency = (
        0.0
        if multimodal == 0.0
        else float(rng.integers(g.multimodality_frequency_min, g.multimodality_frequency_max + 1))
    )
    ruggedness = (
        0.0
        if rng.random() < g.no_ruggedness_probability
        else float(rng.uniform(g.ruggedness_min, g.ruggedness_max))
    )
    noise_std = (
        0.0
        if rng.random() < g.noiseless_probability
        else float(10.0 ** rng.uniform(g.log10_noise_std_min, g.log10_noise_std_max))
    )
    sampled_effective_fraction = float(
        rng.uniform(g.effective_dimensionality_min, g.effective_dimensionality_max)
    )
    # The target must describe the function that is actually generated.  Realize the
    # sampled fraction as an integer-dimensional active subspace and store the exact
    # realized fraction rather than the pre-rounding draw.
    effective_dims = max(1, min(dimension, int(round(sampled_effective_fraction * dimension))))
    effective_dimensionality_fraction = float(effective_dims / dimension)
    # A one-dimensional active quadratic subspace has condition number exactly one.
    # Store the realized value rather than an unidentifiable sampled condition target.
    if effective_dims == 1:
        logk = 0.0
    global_structure_strength = float(rng.uniform(g.global_structure_min, g.global_structure_max))
    funnel_bias_strength = float(rng.uniform(g.funnel_bias_min, g.funnel_bias_max))

    pairs: list[tuple[int, int, float]] = []
    if dimension > 1 and interaction > 0:
        # A sequence of Givens rotations gives a deterministic orthogonal mixing
        # matrix with continuously controlled strength. Ensure the first rotation
        # touches the active subspace so a nonzero interaction target cannot
        # accidentally rotate only irrelevant coordinates.
        n_pairs = max(dimension, min(3 * dimension, dimension * (dimension - 1) // 2))
        first_j = 1
        first_angle = float(rng.uniform(np.pi / 6, np.pi / 3) * rng.choice([-1.0, 1.0]))
        pairs.append((0, first_j, first_angle))
        for _ in range(max(0, n_pairs - 1)):
            i, j = rng.choice(dimension, size=2, replace=False).tolist()
            base_angle = float(rng.uniform(-np.pi / 3, np.pi / 3))
            pairs.append((int(i), int(j), base_angle))
    phases = tuple(float(v) for v in rng.uniform(-np.pi, np.pi, size=dimension))
    return SyntheticFunctionSpec(
        function_id=function_id,
        log10_conditioning=logk,
        interaction_strength=interaction,
        multimodality_strength=multimodal,
        multimodality_frequency=frequency,
        ruggedness=ruggedness,
        noise_std=noise_std,
        effective_dimensionality_fraction=effective_dimensionality_fraction,
        global_structure_strength=global_structure_strength,
        funnel_bias_strength=funnel_bias_strength,
        rotation_pairs=tuple(pairs),
        rugged_phases=phases,
    )


def _rotation_matrix(spec: SyntheticFunctionSpec, dimension: int, permutation: np.ndarray, signs: np.ndarray) -> np.ndarray:
    Q = np.eye(dimension, dtype=np.float64)
    for i, j, base_angle in spec.rotation_pairs:
        angle = spec.interaction_strength * base_angle
        c, s = np.cos(angle), np.sin(angle)
        G = np.eye(dimension)
        G[i, i] = c
        G[j, j] = c
        G[i, j] = -s
        G[j, i] = s
        Q = G @ Q
    # Instance-specific signed permutation leaves conditioning and separability class
    # unchanged while preventing trivial memorization of coordinate identities.
    P = np.eye(dimension)[permutation]
    S = np.diag(signs)
    return Q @ S @ P


def build_synthetic_objective(
    spec: SyntheticFunctionSpec, dimension: int, instance_id: int, seed: int
) -> tuple[Callable[[np.ndarray], float], np.ndarray]:
    """Build one instance from a family spec.

    The deterministic part is an anisotropic quadratic plus optional coordinate-wise
    cosine and high-frequency sine components in the latent axes. Observation noise
    has a dedicated RNG stream. The nominal domain is [-5,5]^d but the objective is
    well-defined outside it because vanilla CMA-ES is not artificially clipped.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, spec.function_id, instance_id, dimension, 1234]))
    shift = rng.uniform(-2.5, 2.5, size=dimension)
    permutation = rng.permutation(dimension)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=dimension)
    Q = _rotation_matrix(spec, dimension, permutation, signs)
    phases = np.asarray(spec.rugged_phases, dtype=float)[permutation] * signs
    # Use an exact active latent subspace.  All deterministic components below depend
    # only on these k_eff coordinates, so effective dimensionality is exactly k_eff/d.
    # The active quadratic eigenvalues span precisely 10**log10_conditioning, making
    # the stored conditioning target exact for the quadratic component rather than
    # being silently changed by an additional activity multiplier.
    k_eff = max(1, min(dimension, int(round(spec.effective_dimensionality_fraction * dimension))))
    if k_eff == 1:
        eigs = np.ones(1, dtype=np.float64)
    else:
        eigs = 10.0 ** np.linspace(0.0, spec.log10_conditioning, k_eff)
        eigs = eigs / np.mean(eigs)
    noise_rng = np.random.default_rng(
        np.random.SeedSequence([seed, spec.function_id, instance_id, dimension, 5678])
    )

    def objective(x: np.ndarray) -> float:
        u = (np.asarray(x, dtype=np.float64) - shift) / 5.0
        z = Q @ u
        za = z[:k_eff]
        phase_a = phases[:k_eff]
        quad = float(spec.global_structure_strength * np.mean(eigs * za * za))
        if spec.multimodality_strength > 0:
            radius = float(np.sqrt(np.mean(za * za)))
            envelope = 1.0 + spec.funnel_bias_strength * radius
            multi = float(
                spec.multimodality_strength
                * envelope
                * np.mean(1.0 - np.cos(2.0 * np.pi * spec.multimodality_frequency * za))
            )
        else:
            multi = 0.0
        if spec.ruggedness > 0:
            rugged_freq = max(4.0, spec.multimodality_frequency + 3.0)
            local = np.sin(2.0 * np.pi * rugged_freq * za + phase_a)
            rugged = float(0.15 * spec.ruggedness * np.mean(local))
        else:
            rugged = 0.0
        noise = float(spec.noise_std * noise_rng.normal()) if spec.noise_std > 0 else 0.0
        return quad + multi + rugged + noise

    return objective, shift.astype(np.float64)


def collect_synthetic_dimension(config: SyntheticCollectConfig) -> list[Path]:
    if config.instances < 1:
        raise ValueError("instances must be >= 1")
    if config.n_functions < 2:
        raise ValueError("n_functions must be >= 2 for leave-one-function-out evaluation")
    config.generator.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fid in range(1, config.n_functions + 1):
        spec = make_function_spec(fid, config.dimension, config.seed, config.generator)
        for iid in range(1, config.instances + 1):
            run_seed = _run_seed(config.seed, fid, iid, config.dimension, salt=77)
            path = config.output_dir / f"synthetic_f{fid:04d}_i{iid:02d}_d{config.dimension}_seed{run_seed}.npz"
            if path.exists() and not config.overwrite:
                written.append(path)
                continue
            objective, shift = build_synthetic_objective(spec, config.dimension, iid, config.seed)
            metadata = {
                "dataset": "synthetic",
                "suite": "parametric-generator-v4",
                "generator_version": 4,
                "function_id": fid,
                "instance_id": iid,
                "dimension": config.dimension,
                "budget_per_dim": config.budget_per_dim,
                "lower_bounds": [-5.0] * config.dimension,
                "upper_bounds": [5.0] * config.dimension,
                "instance_shift": shift.tolist(),
                "generator_config": asdict(config.generator),
                "function_parameters": asdict(spec),
                "landscape_targets": spec.targets(),
            }
            tr = run_cma_trajectory(
                objective=objective,
                x0=np.zeros(config.dimension, dtype=np.float64),
                sigma0=config.sigma0,
                maxfevals=int(config.budget_per_dim * config.dimension),
                run_seed=run_seed,
                metadata=metadata,
            )
            save_trajectory(path, tr)
            written.append(path)
    return written
