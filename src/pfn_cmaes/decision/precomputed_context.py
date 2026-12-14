"""Immutable feature and ranking-label banks for TabPFN V3."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .. import ranking

BANK_FILENAME = "context_bank_v1.npz"
RowIdentity = tuple[int, int, str, int]
LabelCache = dict[RowIdentity, tuple[bytes, list[list[float]]]]


def ranking_source_hash() -> str:
    # Normalize line endings so matching Windows and Linux source has the same identity.
    return hashlib.sha256(Path(ranking.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_context_bank(root: Path, destination: Path, *, label_cache: LabelCache | None = None) -> dict:
    """Build once per feature representation, preserving source row order and line IDs."""
    if destination.exists():
        raise FileExistsError(destination)
    rows, labels, identities, sources = [], [], [], []
    seen = set()
    protocol = control = portfolio = None
    for path in sorted(root.glob("f*_i*_d*_s*/dataset.jsonl")):
        before = path.stat()
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                if not line.strip():
                    continue
                record = json.loads(line)
                features = record.get("landscape_features")
                if record.get("prediction_target") != "ranking" or features is None:
                    continue
                where = f"{path}:{line_number}"
                if not isinstance(features, dict) or not features:
                    raise ValueError(f"Malformed landscape features in {where}")
                metadata = record["metadata"]
                ranks = record["surrogate_ranks"]
                if protocol is None:
                    protocol = metadata["feature_protocol"]
                    control = metadata["common_evolution_control"]
                    portfolio = sorted(ranks)
                    if not protocol or not control or not portfolio:
                        raise ValueError(f"Missing bank protocol, control or portfolio in {where}")
                if metadata["feature_protocol"] != protocol or metadata["common_evolution_control"] != control:
                    raise ValueError(f"Mixed feature protocol or evolution control in {where}")
                if sorted(ranks) != portfolio:
                    raise ValueError(f"Surrogate portfolio mismatch in {where}")
                identity = (
                    record["function_id"],
                    record["dimension"],
                    record["run_id"],
                    record["generation_index"],
                )
                if identity in seen:
                    raise ValueError(f"Duplicate context identity in {where}")
                seen.add(identity)
                identities.append((*identity, line_number))
                rows.append(features)
                truth = record["true_ranks"]
                cached = None
                if label_cache is not None:
                    # Encoder folds change features; ranking labels for a state stay fixed.
                    rank_input = json.dumps([truth, [ranks[name] for name in portfolio]], allow_nan=False)
                    signature = hashlib.sha256(rank_input.encode()).digest()
                    cached = label_cache.get(identity)
                if cached is None:
                    values = [
                        [ranking.ranking_distance(truth, ranks[name], metric) for name in portfolio]
                        for metric in ranking.RANKING_METRICS
                    ]
                    if label_cache is not None:
                        label_cache[identity] = signature, values
                else:
                    old_signature, values = cached
                    if signature != old_signature:
                        raise ValueError(f"Ranks disagree across banks in {where}")
                labels.append(values)
                count += 1
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while building bank: {path}")
        sources.append({"path": path.relative_to(root).as_posix(), "sha256": digest.hexdigest(), "rows": count})
    if not rows:
        raise ValueError(f"No eligible feature rows in {root}")

    feature_names = sorted(set().union(*(row.keys() for row in rows)))
    raw_features = np.asarray([[row.get(name, np.nan) for name in feature_names] for row in rows], dtype=float)
    row_f, row_d, row_run, row_gen, row_line = zip(*identities, strict=True)
    run_names, run_indices = np.unique(row_run, return_inverse=True)
    metadata = {
        "schema_version": 1,
        "feature_protocol": protocol,
        "common_evolution_control": control,
        "surrogate_names": portfolio,
        "metrics": list(ranking.RANKING_METRICS),
        "ranking_source_sha256": ranking_source_hash(),
        "row_count": len(rows),
        "function_ids": sorted(set(row_f)),
        "sources": sources,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_suffix(".lock")
    with lock.open("x"):
        pass
    try:
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            staged = Path(temp) / BANK_FILENAME
            np.savez(
                staged,
                metadata=json.dumps(metadata, allow_nan=False),
                feature_names=feature_names,
                features=raw_features,
                labels=np.asarray(labels, dtype=float),
                run_names=run_names,
                run_indices=run_indices,
                function_ids=np.asarray(row_f, dtype=np.int64),
                dimensions=np.asarray(row_d, dtype=np.int64),
                generations=np.asarray(row_gen, dtype=np.int64),
                lines=np.asarray(row_line, dtype=np.int64),
            )
            os.replace(staged, destination)
    finally:
        lock.unlink()
    return metadata


def load_context_bank(
    path: Path,
    *,
    excluded_function: int,
    surrogate_names: list[str],
    feature_protocol: dict,
    common_evolution_control: dict,
    ranking_metric: str,
) -> tuple[list[str], np.ndarray, np.ndarray, list[dict]]:
    with np.load(path, allow_pickle=False) as bank:
        metadata = json.loads(bank["metadata"].item())
        if metadata["schema_version"] != 1 or metadata["ranking_source_sha256"] != ranking_source_hash():
            raise ValueError(f"Unsupported bank schema or ranking implementation: {path}")
        if metadata["feature_protocol"] != feature_protocol:
            raise ValueError(f"Feature protocol mismatch in {path}")
        if metadata["common_evolution_control"] != common_evolution_control:
            raise ValueError(f"Evolution control mismatch in {path}")
        if sorted(surrogate_names) != metadata["surrogate_names"]:
            raise ValueError(f"Surrogate portfolio mismatch in {path}")
        function_ids = bank["function_ids"]
        eligible = function_ids != excluded_function
        if not eligible.any():
            raise ValueError(f"No eligible landscape records in {path}, excluding function {excluded_function}.")
        feature_names = bank["feature_names"].tolist()
        features, labels = bank["features"], bank["labels"]
        metric_index = metadata["metrics"].index(ranking_metric)
        column_indices = [metadata["surrogate_names"].index(name) for name in surrogate_names]
        count = metadata["row_count"]
        if features.shape != (count, len(feature_names)) or labels.shape != (
            count,
            len(metadata["metrics"]),
            len(surrogate_names),
        ):
            raise ValueError(f"Invalid precomputed bank dimensions in {path}")
        features = features[eligible]
        targets = labels[eligible, metric_index][:, column_indices]
        if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
            raise ValueError(f"Invalid precomputed ranking labels in {path}")
        ids = [
            {"function_id": f, "dimension": d, "run_id": run, "generation_index": gen, "line": line}
            for f, d, run, gen, line in zip(
                function_ids[eligible].tolist(),
                bank["dimensions"][eligible].tolist(),
                bank["run_names"][bank["run_indices"][eligible]].tolist(),
                bank["generations"][eligible].tolist(),
                bank["lines"][eligible].tolist(),
                strict=True,
            )
        ]
    return feature_names, features, targets, ids
