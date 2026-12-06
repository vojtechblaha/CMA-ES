#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import ensure_src_on_path
ensure_src_on_path()

import argparse
import json
import subprocess
import sys
from pathlib import Path

from landscape_embeddings.data.dataset import find_trajectory_files, resolve_dataset_dir
from landscape_embeddings.data.trajectory import load_trajectory
from landscape_embeddings.embedders.registry import CANONICAL_APPROACHES
from landscape_embeddings.data.targets import FUTURE_IMPROVEMENT_HORIZONS_D
from landscape_embeddings.models.probe import CLASSIFICATION_HEADS, REGRESSION_HEADS


def fail(stage: str, detail: str, cmd: list[str] | None = None) -> "NoReturn":
    print("\n" + "=" * 80, file=sys.stderr)
    print("FULL INTEGRATION TEST FAILED", file=sys.stderr)
    print(f"Stage: {stage}", file=sys.stderr)
    print(detail, file=sys.stderr)
    if cmd:
        print("Command:", " ".join(cmd), file=sys.stderr)
    print("=" * 80, file=sys.stderr)
    raise SystemExit(1)


def run_checked(stage: str, cmd: list[str]) -> None:
    print("\n" + "=" * 80, flush=True)
    print(stage, flush=True)
    print("RUN:", " ".join(cmd), flush=True)
    print("=" * 80, flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        fail(stage, f"Process exited with code {proc.returncode}.", cmd)


def count_trajectories(data_root: Path, dataset: str, dimension: int) -> tuple[int, dict[int, int], list[int]]:
    data_dir = resolve_dataset_dir(data_root, dataset)
    paths = list(find_trajectory_files(data_dir, dimension, dataset))
    by_function: dict[int, int] = {}
    lengths: list[int] = []
    for p in paths:
        try:
            tr = load_trajectory(p)
        except Exception as exc:
            fail(f"dataset validation: {dataset}", f"Could not load trajectory {p}: {exc}")
        fid = int(tr.metadata.get("function_id", -1))
        by_function[fid] = by_function.get(fid, 0) + 1
        lengths.append(int(len(tr.y)))
    return len(paths), by_function, lengths


def validate_dataset(data_root: Path, dataset: str, dimension: int, points_per_dim: int, synthetic_functions: int, instances: int) -> None:
    total, by_function, lengths = count_trajectories(data_root, dataset, dimension)
    if not lengths:
        fail(f"dataset validation: {dataset}", "No trajectory files were produced.")

    if dataset == "coco-noiseless":
        expected_fids = set(range(1, 25))
        missing = sorted(expected_fids - set(by_function))
        bad_counts = {fid: by_function.get(fid, 0) for fid in expected_fids if by_function.get(fid, 0) < 15}
        if missing or bad_counts or total < 24 * 15:
            fail(
                f"dataset validation: {dataset}",
                f"Expected at least 15 instances for each f1..f24 (360 trajectories). total={total}, "
                f"missing={missing}, short_counts={bad_counts}",
            )
    elif dataset == "coco-noisy":
        # Legacy bbob-noisy has 30 functions x15; Noisifier fallback has 24x15.
        valid_shape = (len(by_function) >= 30 and total >= 450) or (len(by_function) >= 24 and total >= 360)
        bad_counts = {fid: n for fid, n in by_function.items() if n < 15}
        if not valid_shape or bad_counts:
            fail(
                f"dataset validation: {dataset}",
                f"Expected either legacy noisy >=450 trajectories/30 functions or fallback >=360/24, 15 instances each. "
                f"total={total}, functions={len(by_function)}, short_counts={bad_counts}",
            )
    elif dataset == "synthetic":
        expected = synthetic_functions * instances
        if total < expected or len(by_function) < synthetic_functions:
            fail(
                f"dataset validation: {dataset}",
                f"Expected at least {expected} trajectories ({synthetic_functions} functions x {instances} instances); "
                f"found total={total}, functions={len(by_function)}.",
            )

    # Validate against what the integration test actually consumes, not against the
    # nominal generation budget. Existing/legacy trajectories may be shorter than
    # budget_per_dim*d while still being fully valid for this probe configuration.
    # COCO needs the observed prefix plus the longest future-improvement horizon;
    # synthetic probes need only the observed prefix.
    if dataset.startswith("coco-"):
        required = dimension * (points_per_dim + max(FUTURE_IMPROVEMENT_HORIZONS_D))
        requirement_detail = (
            f"dimension={dimension}, ppd={points_per_dim}, "
            f"max_future_horizon={max(FUTURE_IMPROVEMENT_HORIZONS_D)}d"
        )
    else:
        required = dimension * points_per_dim
        requirement_detail = f"dimension={dimension}, ppd={points_per_dim}"

    too_short = sum(1 for n in lengths if n < required)
    if too_short:
        fail(
            f"dataset validation: {dataset}",
            f"{too_short}/{len(lengths)} trajectories contain fewer than {required} evaluations "
            f"required by the integration test ({requirement_detail}).",
        )
    print(
        f"DATASET OK: {dataset}: trajectories={total}, functions={len(by_function)}, "
        f"min_evals={min(lengths)}, required_evals={required}",
        flush=True,
    )


def expected_result_path(results_dir: Path, dataset: str, approach: str, dimension: int, ppd: int,
                         fid: int, cls_head: str, reg_head: str, seed: int) -> Path:
    stem = (
        f"{approach}_d{dimension}_ppd{ppd}_holdout_f{fid:04d}"
        f"_cls-{cls_head}_reg-{reg_head}_seed{seed}.json"
    )
    return results_dir / "embedding_only" / dataset / stem


def validate_probe_result(path: Path, *, dataset: str, approach: str, dimension: int, ppd: int,
                          fid: int, cls_head: str, reg_head: str, seed: int) -> None:
    if not path.is_file():
        fail(
            "probe result validation",
            f"Probe process returned success but expected result file was not created: {path}",
        )
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail("probe result validation", f"Could not parse {path}: {exc}")

    expected = {
        "dataset": dataset,
        "approach": approach,
        "dimension": dimension,
        "points_per_dim": ppd,
        "test_function": fid,
        "classification_head": cls_head,
        "regression_head": reg_head,
    }
    mismatches = {k: (obj.get(k), v) for k, v in expected.items() if obj.get(k) != v}
    if mismatches:
        fail("probe result validation", f"Wrong configuration in {path}: {mismatches}")

    metrics = obj.get("metrics", {})
    for split in ("in_distribution_test", "heldout_function"):
        block = metrics.get(split)
        if not isinstance(block, dict):
            fail("probe result validation", f"Missing metrics.{split} in {path}")
        targets = block.get("targets")
        if not isinstance(targets, dict) or not targets:
            fail("probe result validation", f"Missing/non-empty per-target metrics for {split} in {path}")


def run_probe(*, python: str, results_dir: Path, data_root: Path, dataset: str, approach: str,
              dimension: int, ppd: int, fid: int, cls_head: str, reg_head: str,
              device: str, seed: int, ela_n_jobs: int | None) -> None:
    path = expected_result_path(results_dir, dataset, approach, dimension, ppd, fid, cls_head, reg_head, seed)
    # Delete the expected detail file first so a stale result can never make a failed/no-op run look successful.
    if path.exists():
        path.unlink()

    cmd = [
        python, "main_probe.py",
        "--device", device,
        "--points-per-dim", str(ppd),
        "--dimension", str(dimension),
        "--classification-head", cls_head,
        "--regression-head", reg_head,
        "--dataset", dataset,
        "--approach", approach,
        "--test-function", str(fid),
        "--data-root", str(data_root),
        "--results-dir", str(results_dir),
        "--seed", str(seed),
    ]
    if ela_n_jobs is not None:
        cmd += ["--ela-n-jobs", str(ela_n_jobs)]

    stage = f"probe dataset={dataset} approach={approach} f={fid} cls={cls_head} reg={reg_head}"
    run_checked(stage, cmd)
    validate_probe_result(
        path,
        dataset=dataset,
        approach=approach,
        dimension=dimension,
        ppd=ppd,
        fid=fid,
        cls_head=cls_head,
        reg_head=reg_head,
        seed=seed,
    )
    print(f"RESULT OK: {path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fail-fast end-to-end test: generate all datasets, probe all approaches on BBOB noiseless f1..f24, then DeepELA medium with all head pairs."
    )
    p.add_argument("--dimension", type=int, default=5)
    p.add_argument("--points-per-dim", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--results-dir", type=Path, default=Path("results/full_integration_test"))
    p.add_argument("--budget-per-dim", type=int, default=1000)
    p.add_argument("--synthetic-functions", type=int, default=200)
    p.add_argument("--function-ids", nargs="+", type=int, default=[1, 5, 18], help="COCO function IDs used by probe integration tests.")
    p.add_argument("--instances", type=int, default=15)
    p.add_argument("--ela-n-jobs", type=int, default=None)
    p.add_argument("--overwrite-datasets", action="store_true")
    p.add_argument(
        "--deepela-head-mode", choices=("cartesian", "paired"), default="cartesian",
        help="cartesian tests every classification x regression head pair (7x7); paired tests only matching head names.",
    )
    return p.parse_args()


def main() -> None:
    a = parse_args()
    py = sys.executable
    print(f"Python: {py}")
    print(f"Dimension={a.dimension}, ppd={a.points_per_dim}, device={a.device}")
    print(f"Results: {a.results_dir.resolve()}")

    # 1) Generate and validate all three datasets.
    for dataset in ("coco-noiseless", "coco-noisy", "synthetic"):
        cmd = [
            py, "main_generate_dataset.py",
            "--dataset", dataset,
            "--dimension", str(a.dimension),
            "--data-root", str(a.data_root),
            "--budget-per-dim", str(a.budget_per_dim),
            "--seed", str(a.seed),
        ]
        if a.overwrite_datasets:
            cmd.append("--overwrite")
        if dataset == "coco-noisy":
            cmd.append("--allow-noisifier-fallback")
        if dataset == "synthetic":
            cmd += ["--n-functions", str(a.synthetic_functions), "--instances", str(a.instances)]
        run_checked(f"dataset generation: {dataset}", cmd)
        validate_dataset(a.data_root, dataset, a.dimension, a.points_per_dim, a.synthetic_functions, a.instances)

    function_ids = list(dict.fromkeys(a.function_ids))
    invalid = [x for x in function_ids if x < 1 or x > 24]
    if invalid:
        fail("argument validation", f"--function-ids must be within 1..24; invalid={invalid}")

    # 2) Every canonical approach, selected noiseless functions, linear/linear.
    print("\n" + "#" * 80)
    print(f"PHASE 2: ALL CANONICAL APPROACHES, COCO-NOISELESS functions={function_ids}, linear/linear")
    print("#" * 80, flush=True)
    for approach in CANONICAL_APPROACHES:
        for fid in function_ids:
            run_probe(
                python=py,
                results_dir=a.results_dir,
                data_root=a.data_root,
                dataset="coco-noiseless",
                approach=approach,
                dimension=a.dimension,
                ppd=a.points_per_dim,
                fid=fid,
                cls_head="linear",
                reg_head="linear",
                device=a.device,
                seed=a.seed,
                ela_n_jobs=a.ela_n_jobs,
            )

    # 3) Every medium DeepELA approach with matching classification/regression heads only.
    medium = [x for x in CANONICAL_APPROACHES if x.startswith("deepela_medium")]
    if not medium:
        fail(
            "DeepELA head matrix",
            "No canonical approach starting with 'deepela_medium' is registered.",
        )

    # Use only heads supported for both classification and regression,
    # with classification_head == regression_head.
    head_pairs = [
        (h, h)
        for h in CLASSIFICATION_HEADS
        if h in REGRESSION_HEADS
    ]

    print("\n" + "#" * 80)
    print(
        f"PHASE 3: DEEPELA MEDIUM, {len(head_pairs)} MATCHING HEAD CONFIGURATIONS, "
        f"COCO-NOISELESS functions={function_ids}"
    )
    print("#" * 80, flush=True)

    for approach in medium:
        for cls_head, reg_head in head_pairs:
            for fid in function_ids:
                run_probe(
                    python=py,
                    results_dir=a.results_dir,
                    data_root=a.data_root,
                    dataset="coco-noiseless",
                    approach=approach,
                    dimension=a.dimension,
                    ppd=a.points_per_dim,
                    fid=fid,
                    cls_head=cls_head,
                    reg_head=reg_head,
                    device=a.device,
                    seed=a.seed,
                    ela_n_jobs=a.ela_n_jobs,
                )

    print("\n" + "=" * 80)
    print("ALL TESTS PASSED")
    print("All three datasets were generated and validated.")
    print(
        f"All canonical approaches produced valid results for "
        f"coco-noiseless functions={function_ids}."
    )
    print(
        f"All DeepELA medium approaches produced valid results for "
        f"{len(head_pairs)} matching downstream head configurations "
        f"on functions={function_ids}."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
