from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .data.trajectory import CMATrajectory, load_trajectory, save_trajectory
from .data.targets import (
    FUTURE_IMPROVEMENT_CLASS_THRESHOLDS,
    FUTURE_IMPROVEMENT_HORIZONS_D,
    FUTURE_IMPROVEMENT_TARGET_VERSION,
)


COCO_INSTANCES = "1-15"
COCO_DATASETS = ("coco-noiseless", "coco-noisy")


@dataclass
class CollectConfig:
    dimension: int
    output_dir: Path
    dataset: str = "coco-noiseless"
    budget_per_dim: int = 1000
    sigma0: float = 2.0
    seed: int = 42
    overwrite: bool = False
    allow_noisifier_fallback: bool = False
    future_target_max_prefix_per_dim: int = 50
    function_ids: tuple[int, ...] | None = None


def _safe_array(value: Any, shape: tuple[int, ...], fill: float = np.nan) -> np.ndarray:
    if value is None:
        return np.full(shape, fill, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == shape:
        return arr.copy()
    try:
        return np.broadcast_to(arr, shape).astype(np.float64, copy=True)
    except Exception:
        return np.full(shape, fill, dtype=np.float64)


def snapshot_cma(es: Any, dimension: int) -> dict[str, np.ndarray | float | int]:
    """Extract a stable subset of pycma state before/after every ``tell`` call."""
    C = getattr(getattr(es, "sm", None), "C", None)
    if C is None:
        C = getattr(es, "C", None)
    ps = getattr(getattr(es, "adapt_sigma", None), "ps", None)
    pc = getattr(es, "pc", None)
    stds = getattr(es, "stds", None)
    best = getattr(es, "best", None)
    best_f = getattr(best, "f", np.nan) if best is not None else np.nan
    best_x = getattr(best, "x", None) if best is not None else None
    sp = getattr(es, "sp", None)
    mu = getattr(sp, "mu", None) if sp is not None else None
    if mu is None:
        mu = getattr(es, "mu", None)
    return {
        "mean": _safe_array(getattr(es, "mean", None), (dimension,)),
        "sigma": float(getattr(es, "sigma", np.nan)),
        "popsize": int(getattr(es, "popsize", 0)),
        "mu": int(mu) if mu is not None else 0,
        "C": _safe_array(C, (dimension, dimension)),
        "stds": _safe_array(stds, (dimension,)),
        "pc": _safe_array(pc, (dimension,)),
        "p_sigma": _safe_array(ps, (dimension,)),
        "condition_number": float(getattr(es, "condition_number", np.nan)),
        "countiter": int(getattr(es, "countiter", 0)),
        "generation": int(getattr(es, "countiter", 0)),
        "countevals": int(getattr(es, "countevals", 0)),
        "evaluation_count": int(getattr(es, "countevals", 0)),
        "best_f": float(best_f) if best_f is not None else np.nan,
        "best_x": _safe_array(best_x, (dimension,)),
    }


def stack_states(states: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not states:
        return {}
    return {k: np.stack([np.asarray(s[k]) for s in states], axis=0) for k in states[0]}


def _run_seed(base_seed: int, fid: int, iid: int, dimension: int, salt: int = 0) -> int:
    ss = np.random.SeedSequence([base_seed, fid, iid, dimension, salt])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def run_cma_trajectory(
    objective: Callable[[np.ndarray], float],
    x0: np.ndarray,
    sigma0: float,
    maxfevals: int,
    run_seed: int,
    metadata: dict[str, Any],
) -> CMATrajectory:
    """Run plain pycma CMA-ES and retain every real objective evaluation.

    A generation is never truncated: if ``maxfevals`` is reached in the middle of the
    next population according to the nominal budget, pycma finishes that population.
    ``n_evaluations`` in metadata therefore remains the authoritative realised count.
    """
    try:
        import cma
    except ImportError as exc:
        raise RuntimeError("Install collection dependencies: pip install -e '.[collect]'") from exc

    dimension = int(len(x0))
    opts = {
        "seed": int(run_seed),
        "maxfevals": int(maxfevals),
        "verbose": -9,
        "verb_disp": 0,
        "verb_log": 0,
    }
    es = cma.CMAEvolutionStrategy(np.asarray(x0, dtype=float).tolist(), float(sigma0), opts)

    all_x: list[np.ndarray] = []
    all_y: list[float] = []
    pop_indices: list[np.ndarray] = []
    generation_end: list[int] = []
    states_before: list[dict[str, Any]] = []
    states_after: list[dict[str, Any]] = []

    # Dataset collection is budget-controlled, not convergence-controlled.
    # Ordinary CMA-ES applications usually stop on criteria such as tolfun/tolx/
    # stagnation.  For representation-learning trajectories we intentionally need
    # a fixed evaluation horizon so that future-improvement labels (up to 100*d)
    # are available for every function/instance.  `ask`/`tell` remain valid even
    # when a convergence criterion would be reported by `stop()`, so the realised
    # evaluation budget is authoritative here.  We still finish whole generations.
    while len(all_y) < int(maxfevals):
        before = snapshot_cma(es, dimension)
        population = es.ask()
        values = [float(objective(np.asarray(x, dtype=np.float64))) for x in population]
        start = len(all_y)
        all_x.extend(np.asarray(x, dtype=np.float64) for x in population)
        all_y.extend(values)
        indices = np.arange(start, start + len(population), dtype=np.int64)
        es.tell(population, values)
        after = snapshot_cma(es, dimension)
        states_before.append(before)
        states_after.append(after)
        pop_indices.append(indices)
        generation_end.append(len(all_y))

    pop_matrix = np.stack(pop_indices, axis=0) if pop_indices else np.empty((0, int(es.popsize)), dtype=np.int64)
    md = dict(metadata)
    md.update({
        "seed": int(run_seed),
        "sigma0": float(sigma0),
        "maxfevals": int(maxfevals),
        "popsize": int(es.popsize),
        "mu": int(getattr(getattr(es, "sp", None), "mu", getattr(es, "mu", 0)) or 0),
        "cma_state_schema_version": 2,
        "cma_state_fields": sorted(states_after[0].keys()) if states_after else sorted(states_before[0].keys()) if states_before else [],
        "termination": {str(k): str(v) for k, v in es.stop().items()},
        "n_evaluations": len(all_y),
        "n_generations": len(generation_end),
    })
    return CMATrajectory(
        X=np.stack(all_x, axis=0) if all_x else np.empty((0, dimension)),
        y=np.asarray(all_y, dtype=np.float64),
        population_indices=pop_matrix,
        generation_end=np.asarray(generation_end, dtype=np.int64),
        state_before=stack_states(states_before),
        state_after=stack_states(states_after),
        metadata=md,
    )


def _problem_bounds(problem: Any, dimension: int) -> tuple[list[float], list[float]]:
    lo = getattr(problem, "lower_bounds", None)
    hi = getattr(problem, "upper_bounds", None)
    if lo is None or np.asarray(lo).size != dimension:
        lo = np.full(dimension, -5.0)
    if hi is None or np.asarray(hi).size != dimension:
        hi = np.full(dimension, 5.0)
    return np.asarray(lo, dtype=float).tolist(), np.asarray(hi, dtype=float).tolist()


def _make_suite(cocoex: Any, dataset: str, dimension: int, allow_noisifier_fallback: bool = False):
    """Return ``(suite, noise_variant)``.

    ``coco-noisy`` first requests the historical official ``bbob-noisy`` suite.
    Recent cocoex documentation notes that this suite may need the previous COCO
    codebase. If explicitly allowed, we fall back to the current Noisifier wrapper
    over ordinary BBOB; the metadata records this as a different benchmark variant.
    """
    if dataset == "coco-noiseless":
        return cocoex.Suite("bbob", f"instances:{COCO_INSTANCES}", f"dimensions:{dimension}"), "none"
    try:
        return cocoex.Suite("bbob-noisy", f"instances:{COCO_INSTANCES}", f"dimensions:{dimension}"), "legacy-bbob-noisy"
    except Exception as exc:
        if not allow_noisifier_fallback:
            raise RuntimeError(
                "Could not construct the official COCO 'bbob-noisy' suite. COCO's current "
                "documentation notes that this legacy 30-function suite may require the previous "
                "COCO code base. Install a build providing bbob-noisy, or rerun with "
                "--allow-noisifier-fallback to use current cocoex.noiser.Noisifier on f1-f24."
            ) from exc
        try:
            suite = cocoex.Suite("bbob", f"instances:{COCO_INSTANCES}", f"dimensions:{dimension}")
            getattr(cocoex, "noiser").Noisifier
        except Exception as fallback_exc:
            raise RuntimeError("cocoex.noiser.Noisifier is unavailable in this COCO installation") from fallback_exc
        return suite, "noisifier-bbob"


def collect_dimension(config: CollectConfig) -> list[Path]:
    if config.dataset not in COCO_DATASETS:
        raise ValueError(f"COCO collector dataset must be one of {COCO_DATASETS}, got {config.dataset!r}")
    try:
        import cocoex
    except ImportError as exc:
        raise RuntimeError("Install collection dependencies: pip install -e '.[collect]'") from exc

    config.output_dir.mkdir(parents=True, exist_ok=True)
    suite, noise_variant = _make_suite(cocoex, config.dataset, config.dimension, config.allow_noisifier_fallback)
    suite_name = "bbob" if config.dataset == "coco-noiseless" else ("bbob-noisy" if noise_variant == "legacy-bbob-noisy" else "bbob+Noisifier")
    written: list[Path] = []

    selected_fids = None if config.function_ids is None else {int(v) for v in config.function_ids}
    for problem in suite:
        fid = int(problem.id_function)
        iid = int(problem.id_instance)
        if selected_fids is not None and fid not in selected_fids:
            try:
                problem.free()
            except Exception:
                pass
            continue
        run_seed = _run_seed(config.seed, fid, iid, config.dimension, 1 if config.dataset == "coco-noisy" else 0)
        prefix = "coco_noisy" if config.dataset == "coco-noisy" else "coco_noiseless"
        path = config.output_dir / f"{prefix}_f{fid:03d}_i{iid:02d}_d{config.dimension}_seed{run_seed}.npz"
        if path.exists() and not config.overwrite:
            # Do not silently keep trajectories produced by an older collector that
            # stopped early on CMA convergence.  Future-improvement targets require
            # prefix + 100*d evaluations, and the declared max prefix is normally 50*d.
            required_evaluations = (
                int(config.future_target_max_prefix_per_dim)
                + max(FUTURE_IMPROVEMENT_HORIZONS_D)
            ) * int(config.dimension)
            try:
                existing = load_trajectory(path)
                existing_n = int(len(existing.y))
                schema_version = int(existing.metadata.get("cma_state_schema_version", 0))
            except Exception:
                existing_n = -1
                schema_version = 0
            if existing_n >= required_evaluations and schema_version >= 2:
                written.append(path)
                try:
                    problem.free()
                except Exception:
                    pass
                continue
            print(
                f"[regenerate] {path.name}: existing trajectory has {existing_n} evaluations "
                f"(need >= {required_evaluations}) or old CMA-state schema={schema_version}."
            )

        lo, hi = _problem_bounds(problem, config.dimension)
        objective = problem
        noise_parameters = None
        if config.dataset == "coco-noisy" and noise_variant == "noisifier-bbob":
            noisifier = cocoex.noiser.Noisifier()
            objective = noisifier.noisify(problem)
            noise_parameters = dict(noisifier.parameters)
        maxfevals = int(config.budget_per_dim * config.dimension)
        metadata = {
            "dataset": config.dataset,
            "suite": suite_name,
            "coco_instances": COCO_INSTANCES,
            "problem_id": str(problem.id),
            "problem_name": str(getattr(problem, "name", "")),
            "function_id": fid,
            "instance_id": iid,
            "dimension": config.dimension,
            "budget_per_dim": config.budget_per_dim,
            "lower_bounds": lo,
            "upper_bounds": hi,
            "cocoex_version": str(getattr(cocoex, "__version__", "unknown")),
            "noise_variant": noise_variant,
            "noise_parameters": noise_parameters,
            "future_improvement_target_schema": {
                "version": FUTURE_IMPROVEMENT_TARGET_VERSION,
                "horizons_per_dimension": list(FUTURE_IMPROVEMENT_HORIZONS_D),
                "classification_thresholds_relative_improvement": list(FUTURE_IMPROVEMENT_CLASS_THRESHOLDS),
                "normalization": "robust observed-prefix objective spread",
                "regression_transform": "log10(1 + relative_improvement)",
                "max_supported_prefix_per_dim_declared": int(config.future_target_max_prefix_per_dim),
            },
        }
        trajectory = run_cma_trajectory(
            objective=objective,
            x0=np.asarray(problem.initial_solution, dtype=np.float64),
            sigma0=config.sigma0,
            maxfevals=maxfevals,
            run_seed=run_seed,
            metadata=metadata,
        )
        save_trajectory(path, trajectory)
        written.append(path)
        try:
            problem.free()
        except Exception:
            pass
    return written
