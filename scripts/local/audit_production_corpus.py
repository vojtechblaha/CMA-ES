"""Audit a production collection corpus and write its manifest.

Layout, as written by scripts/remote/pbs/jobs/run_production_collection.sh:
    ROOT/<variant>/f<function>/attempt_*/artifacts/collect/f<f>_i<i>_d5_s42/dataset.jsonl

Each (variant, function) must have exactly one completed attempt. Failed attempts
stay on disk and are listed. The audit fails on any malformed record, a run that
differs between variants, or a fold with too few eligible context records.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e00_validation import PORTFOLIO, file_hash, read_jsonl, require, validate_dataset  # noqa: E402

from pfn_cmaes.ranking import MATCHED_UTILITY_PROTOCOL  # noqa: E402

VARIANTS = ("matched", "ela", "deepela_medium_50d_r10", "tabpfn_attention")


def status(attempt: Path) -> dict[str, str]:
    path = attempt / "status.txt"
    if not path.is_file():
        return {}
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def completed_attempt(root: Path, variant: str, function: int) -> tuple[Path, list[str]]:
    attempts = sorted((root / variant / f"f{function}").glob("attempt_*"))
    done = [a for a in attempts if status(a) == {"exit_code": "0", "stage": "completed"}]
    require(len(done) == 1, f"{variant} f{function}: expected one completed attempt, found {len(done)}")
    return done[0], [a.name for a in attempts if a != done[0]]


def check_matched(path: Path) -> int:
    rows = read_jsonl(path)
    auxiliary = 0
    for generation, row in enumerate(rows):
        label = row["metadata"]["matched_improvement"]
        require(label["protocol"] == MATCHED_UTILITY_PROTOCOL, "Missing utility protocol")
        require(tuple(row["surrogate_scores"]) == PORTFOLIO, "Wrong utility actions")
        require(label["auxiliary_true_evaluations"] == (50 if generation else 0), "Wrong auxiliary call count")
        auxiliary += label["auxiliary_true_evaluations"]
    (summary,) = read_jsonl(path.parent / "run_summary.jsonl")
    require(summary["metadata"]["auxiliary_true_evaluations"] == auxiliary, "Auxiliary accounting mismatch")
    return auxiliary


def audit_function(root: Path, variant: str, function: int, instances) -> tuple[dict, int]:
    extractor = None if variant == "matched" else variant
    attempt, other = completed_attempt(root, variant, function)
    runs = {}
    for instance in instances:
        run = attempt / "artifacts" / "collect" / f"f{function}_i{instance}_d5_s42"
        dataset = run / "dataset.jsonl"
        result = validate_dataset(dataset, function, extractor, instance=instance, expected_records=None)
        if variant == "matched":
            result["auxiliary_true_evaluations"] = check_matched(dataset)
        else:
            tokens = {row["landscape_token_file"] for row in read_jsonl(dataset) if row["landscape_token_file"]}
            result["token_bytes"] = sum((run / t).stat().st_size for t in tokens)
        runs[str(instance)] = result
    entry = {
        "attempt": str(attempt.relative_to(root)),
        "other_attempts": other,
        "source_commit": (attempt / "source_commit.txt").read_text().strip(),
        "job_sha256": file_hash(attempt / "job.sh"),
        "timings": (attempt / "timings.tsv").read_text(),
        "runs": runs,
    }
    return entry, sum(r["feature_or_token_records"] for r in runs.values())


def audit(root: Path, variants, functions, instances, min_context: int, workers: int = 1) -> dict:
    manifest = {"root": str(root), "variants": {v: {} for v in variants}, "trajectories": {}, "folds": {}}
    eligible: dict[str, dict[int, int]] = {v: {} for v in variants}
    tasks = [(v, f) for v in variants for f in functions]
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(audit_function, root, v, f, list(instances)) for v, f in tasks]
        for n, ((variant, function), future) in enumerate(zip(tasks, futures), 1):
            entry, eligible[variant][function] = future.result()
            manifest["variants"][variant][str(function)] = entry
            for instance, result in entry["runs"].items():
                key = f"f{function}_i{instance}"
                known = manifest["trajectories"].setdefault(key, result["trajectory_sha256"])
                require(known == result["trajectory_sha256"], f"{variant} {key}: trajectory differs between variants")
            print(f"[{n}/{len(tasks)}] {variant} f{function} ok", flush=True)
    for variant in variants:
        if variant == "matched":
            continue
        counts = eligible[variant]
        folds = {f: sum(n for g, n in counts.items() if g != f) for f in functions}
        manifest["folds"][variant] = {str(f): n for f, n in folds.items()}
        short = {f: n for f, n in folds.items() if n < min_context}
        require(not short, f"{variant}: folds below {min_context} eligible records: {short}")
    commits = {e["source_commit"] for v in manifest["variants"].values() for e in v.values()}
    require(len(commits) == 1, f"Mixed source commits: {sorted(commits)}")
    manifest["source_commit"] = commits.pop()
    return manifest


def int_range(text: str) -> list[int]:
    start, _, end = text.partition("-")
    return list(range(int(start), int(end or start) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="Manifest JSON path; must not exist")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--functions", type=int_range, default=int_range("1-24"))
    parser.add_argument("--instances", type=int_range, default=int_range("1-20"))
    parser.add_argument("--min_context", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    require(not args.output.exists(), f"{args.output} exists; choose a fresh manifest path")
    manifest = audit(args.root.resolve(), args.variants, args.functions, args.instances, args.min_context, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"passed: {args.output}")


if __name__ == "__main__":
    main()
