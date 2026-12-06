#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

import argparse
import json
import csv
import logging
import sqlite3
import tempfile
import time
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landscape_embeddings.result_aggregation import (
    latest_results_per_holdout,
    nested_get,
    pooled_balanced_accuracy,
    probe_signature,
    result_family_key,
)


def get(d: dict[str, Any] | None, *path: str):
    return nested_get(d, *path)


def _seed(r: dict[str, Any]) -> Any:
    return get(r, "config", "seed")


def _base_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": r.get("dataset"),
        "dataset_variant": ",".join(r.get("dataset_variants") or []),
        "approach": r.get("approach"),
        "dimension": r.get("dimension"),
        "ppd": r.get("points_per_dim"),
        "heldout_fid": r.get("test_function"),
        "classification_head": r.get("classification_head"),
        "regression_head": r.get("regression_head"),
        "use_cmaes_values": bool(r.get("use_cmaes_values", get(r, "config", "use_cmaes_values") or False)),
        "seed": _seed(r),
        "probe_signature": probe_signature(r),
        "timestamp_utc": r.get("timestamp_utc"),
        "paper_faithful": r.get("paper_faithful"),
        "implementation_fidelity": r.get("implementation_fidelity"),
        "training_objective": r.get("training_objective"),
        "embedding_dim": r.get("embedding_dim"),
    }


def row_from_result(r: dict[str, Any], *, flatten_targets: bool = True) -> dict[str, Any]:
    idm = get(r, "metrics", "in_distribution_test") or {}
    ood = get(r, "metrics", "heldout_function") or {}
    row = {
        **_base_row(r),
        "id_mean_cls_acc": get(idm, "summary", "mean_classification_accuracy"),
        "ood_mean_cls_acc": get(ood, "summary", "mean_classification_accuracy"),
        "id_mean_cls_bal_acc": get(idm, "summary", "mean_classification_balanced_accuracy"),
        "ood_mean_cls_bal_acc": get(ood, "summary", "mean_classification_balanced_accuracy"),
        "id_mean_reg_nrmse": get(idm, "summary", "mean_regression_nrmse"),
        "ood_mean_reg_nrmse": get(ood, "summary", "mean_regression_nrmse"),
        "id_group_acc": get(idm, "targets", "group", "accuracy"),
        "ood_group_acc": get(ood, "targets", "group", "accuracy"),
        "id_group_bal_acc": get(idm, "targets", "group", "balanced_accuracy"),
        "ood_group_bal_acc": get(ood, "targets", "group", "balanced_accuracy"),
        "id_landscape_cls_acc": get(idm, "summary", "by_category", "landscape_property", "mean_classification_accuracy"),
        "ood_landscape_cls_acc": get(ood, "summary", "by_category", "landscape_property", "mean_classification_accuracy"),
        "id_future_cls_acc": get(idm, "summary", "by_category", "future_optimization", "mean_classification_accuracy"),
        "ood_future_cls_acc": get(ood, "summary", "by_category", "future_optimization", "mean_classification_accuracy"),
        "id_future_reg_nrmse": get(idm, "summary", "by_category", "future_optimization", "mean_regression_nrmse"),
        "ood_future_reg_nrmse": get(ood, "summary", "by_category", "future_optimization", "mean_regression_nrmse"),
    }
    if flatten_targets:
        for split_name, prefix in (("in_distribution_test", "id"), ("heldout_function", "ood")):
            targets = get(r, "metrics", split_name, "targets") or {}
            for target, metrics in targets.items():
                if not isinstance(metrics, dict):
                    continue
                for metric, value in metrics.items():
                    if isinstance(value, (int, float)) or value is None:
                        row[f"{prefix}__{target}__{metric}"] = value
    return row


def target_rows_from_result(r: dict[str, Any]) -> list[dict[str, Any]]:
    specs = {s.get("name"): s for s in (r.get("target_specs") or []) if isinstance(s, dict)}
    out: list[dict[str, Any]] = []
    for split, split_short in (("in_distribution_test", "id"), ("heldout_function", "ood"), ("validation", "validation")):
        targets = get(r, "metrics", split, "targets") or {}
        for target, metrics in targets.items():
            spec = specs.get(target, {})
            row = {
                **_base_row(r),
                "split": split_short,
                "target": target,
                "task": spec.get("task"),
                "n_classes": spec.get("n_classes"),
                "description": spec.get("description"),
                "category": spec.get("category"),
            }
            if isinstance(metrics, dict):
                for k, v in metrics.items():
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        row[k] = v
                    elif k in {"class_labels", "class_support", "prediction_counts", "confusion_matrix"}:
                        row[k] = json.dumps(v, separators=(",", ":"))
            out.append(row)
    return out


def _mean_or_none(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None and pd.notna(v)]
    return float(np.mean(vals)) if vals else None


def summarize_per_target(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    families: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in results:
        families.setdefault(result_family_key(r), []).append(r)

    for family_results in families.values():
        first = family_results[-1]
        specs = {s.get("name"): s for s in (first.get("target_specs") or []) if isinstance(s, dict)}
        target_names = sorted({
            name
            for r in family_results
            for split in ("in_distribution_test", "heldout_function")
            for name in (get(r, "metrics", split, "targets") or {}).keys()
        })
        for split, split_short in (("in_distribution_test", "id"), ("heldout_function", "ood")):
            for target in target_names:
                metric_dicts = [get(r, "metrics", split, "targets", target) for r in family_results]
                metric_dicts = [m for m in metric_dicts if isinstance(m, dict)]
                if not metric_dicts:
                    continue
                spec = specs.get(target, {})
                base = _base_row(first)
                base.pop("heldout_fid", None)
                base.pop("timestamp_utc", None)
                base.update({
                    "n_holdouts": len({r.get("test_function") for r in family_results}),
                    "split": split_short,
                    "target": target,
                    "task": spec.get("task"),
                    "n_classes": spec.get("n_classes"),
                    "description": spec.get("description"),
                    "category": spec.get("category"),
                })
                if spec.get("task") in {"binary", "multiclass"}:
                    for metric in ("accuracy", "macro_f1", "nll", "brier", "roc_auc"):
                        base[metric] = _mean_or_none([m.get(metric) for m in metric_dicts])
                    base["balanced_accuracy"] = pooled_balanced_accuracy(family_results, split, target)
                else:
                    for metric in ("mae", "rmse", "nrmse", "r2", "pearson_r"):
                        base[metric] = _mean_or_none([m.get(metric) for m in metric_dicts])
                rows.append(base)
    return pd.DataFrame(rows)



LOG = logging.getLogger("summarize")
GROUP_COLS = [
    "dataset", "dataset_variant", "approach", "dimension", "ppd",
    "classification_head", "regression_head", "use_cmaes_values", "seed", "probe_signature",
]
NUMERIC_COLS = [
    "id_mean_cls_acc", "ood_mean_cls_acc", "id_mean_cls_bal_acc", "ood_mean_cls_bal_acc",
    "id_mean_reg_nrmse", "ood_mean_reg_nrmse", "id_group_acc", "ood_group_acc",
    "id_group_bal_acc", "ood_group_bal_acc", "id_landscape_cls_acc", "ood_landscape_cls_acc",
    "id_future_cls_acc", "ood_future_cls_acc", "id_future_reg_nrmse", "ood_future_reg_nrmse",
]
POOLED_COLS = (
    ("id_mean_cls_bal_acc", "in_distribution_test", None),
    ("ood_mean_cls_bal_acc", "heldout_function", None),
    ("id_group_bal_acc", "in_distribution_test", "group"),
    ("ood_group_bal_acc", "heldout_function", "group"),
)


def _key(value: Any) -> str:
    """Stable serialization of the same family tuple used by the original summarizer."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _load_pointer(handles, pointer):
    file_id, offset, length = pointer
    handle = handles[file_id]
    handle.seek(offset)
    raw = handle.read(length)
    return json.loads(raw)


def _output_rows(conn, query, output, handles, *, batch=250):
    """Export selected records using byte offsets in original JSONL files."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = {}
    count = 0
    for pointer in conn.execute(query):
        row = row_from_result(_load_pointer(handles, pointer))
        fields.update(dict.fromkeys(row))
        count += 1
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for n, pointer in enumerate(conn.execute(query), 1):
            writer.writerow(row_from_result(_load_pointer(handles, pointer)))
            if n % batch == 0:
                file.flush()
    LOG.info("CSV saved %s (%d rows)", output, count)


def _summarize_family(family_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Original summary aggregation logic applied to one family at a time."""
    family_rows = [row_from_result(r, flatten_targets=False) for r in family_results]
    first = family_rows[0]
    summary = {c: first.get(c) for c in GROUP_COLS}
    summary["n_holdouts"] = len({r.get("test_function") for r in family_results})
    for col in NUMERIC_COLS:
        values = [r.get(col) for r in family_rows]
        summary[col] = _mean_or_none(values)
    for col, split, target in POOLED_COLS:
        bal = pooled_balanced_accuracy(family_results, split, target)
        if bal is not None:
            summary[col] = bal
    return summary


def _discover_files(a: argparse.Namespace) -> list[Path]:
    if a.results is not None:
        return [a.results]
    candidates = {
        "without": a.results_dir / "embedding_only" / "metrics.jsonl",
        "with": a.results_dir / "with_cmaes_values" / "metrics.jsonl",
    }
    keys = ("without", "with") if a.cmaes_mode == "all" else (a.cmaes_mode,)
    paths = [candidates[k] for k in keys if candidates[k].exists()]
    legacy = a.results_dir / "metrics.jsonl"
    if a.cmaes_mode in ("all", "without") and legacy.exists():
        paths.insert(0, legacy)
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description="Low-memory, progress-logging version of main_summarize_results.py")
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--cmaes-mode", choices=("all", "without", "with"), default="all")
    p.add_argument("--dataset", default=None)
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--raw-csv", type=Path, default=None)
    p.add_argument("--per-target-csv", type=Path, default=None)
    p.add_argument("--all-runs-csv", type=Path, default=None)
    p.add_argument("--log-every", type=int, default=10, help="Print progress every N JSONL records/families")
    p.add_argument("--work-dir", type=Path, default=None, help="Directory for small SQLite offset index; defaults to OS temporary folder")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--strict-json", action="store_true", help="Stop on malformed JSON instead of skipping it")
    p.add_argument("--bad-json-log", type=Path, default=Path("results/summarize_bad_json.log"),
                   help="File recording malformed JSONL rows (never stores the potentially huge JSON payload)")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler()])
    if a.log_every < 1:
        p.error("--log-every must be >= 1")
    paths = _discover_files(a)
    if not paths:
        raise SystemExit("No matching metrics.jsonl files found")
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Results file not found: {path}")

    start = time.monotonic()
    work_root = a.work_dir if a.work_dir else Path(tempfile.gettempdir())
    free = shutil.disk_usage(work_root).free
    LOG.info("Temporary storage: %s, free space: %.2f GiB", work_root, free / (1024**3))
    # TemporaryDirectory keeps the SQLite file off RAM and removes it even on failure.
    with tempfile.TemporaryDirectory(prefix="summarize_", dir=a.work_dir) as tempdir:
        conn = sqlite3.connect(str(Path(tempdir) / "stage.sqlite"))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute("CREATE TABLE latest (family TEXT NOT NULL, holdout TEXT NOT NULL, file_id INTEGER NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL, PRIMARY KEY(family, holdout)) WITHOUT ROWID")
        if a.all_runs_csv:
            conn.execute("CREATE TABLE history (file_id INTEGER NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
        n_in = n_valid = n_replaced = n_bad = 0
        LOG.info("Reading %d file(s). SQLite OFFSET index: %s (no JSON payload copies)", len(paths), tempdir)
        # Keep original JSONL files as immutable backing store: only byte offsets are indexed.
        # The inputs must NOT be modified while this script runs.
        handles = [path.open("rb") for path in paths]
        for file_id, path in enumerate(paths):
            LOG.info("Reading %s (%.1f MB)", path, path.stat().st_size / 1048576)
            with path.open("rb") as source:
                lineno = 0
                while True:
                    offset = source.tell()
                    line = source.readline()
                    if not line:
                        break
                    lineno += 1
                    if not line.strip():
                        continue
                    n_in += 1
                    try:
                        r = json.loads(line)
                        if not isinstance(r, dict):
                            raise ValueError(f"JSON root is {type(r).__name__}, expected object")
                    except (json.JSONDecodeError, ValueError) as exc:
                        n_bad += 1
                        problem = f"{path}:{lineno} bytes={len(line)} error={exc}"
                        if a.strict_json:
                            raise ValueError(f"Invalid JSON in {problem}") from exc
                        LOG.warning("Skipping invalid record: %s", problem)
                        a.bad_json_log.parent.mkdir(parents=True, exist_ok=True)
                        with a.bad_json_log.open("a", encoding="utf-8") as badlog:
                            badlog.write(problem + "\n")
                        if n_in % a.log_every == 0:
                            LOG.info("Read %d records; included=%d, duplicates=%d, invalid=%d, elapsed=%.1fs",
                                     n_in, n_valid, n_replaced, n_bad, time.monotonic()-start)
                        continue
                    if "use_cmaes_values" not in r:
                        r["use_cmaes_values"] = bool(get(r, "config", "use_cmaes_values") or False)
                    if a.dataset is not None and r.get("dataset") != a.dataset:
                        continue
                    n_valid += 1
                    length = len(line)
                    if a.all_runs_csv:
                        conn.execute("INSERT INTO history(file_id,offset,length) VALUES (?,?,?)", (file_id, offset, length))
                    family = _key(result_family_key(r))
                    holdout = _key(r.get("test_function"))
                    previous = conn.execute("SELECT file_id,offset,length FROM latest WHERE family=? AND holdout=?", (family, holdout)).fetchone()
                    if previous is None:
                        conn.execute("INSERT INTO latest(family,holdout,file_id,offset,length) VALUES (?,?,?,?,?)", (family, holdout, file_id, offset, length))
                    else:
                        old = _load_pointer(handles, previous)
                        winners = latest_results_per_holdout([old, r])
                        if len(winners) != 1:
                            raise RuntimeError("Holdout identity differs from aggregation helper; cannot safely deduplicate. Please share result_aggregation.py for a compatible key.")
                        if winners[0] is r:
                            conn.execute("UPDATE latest SET file_id=?,offset=?,length=? WHERE family=? AND holdout=?", (file_id, offset, length, family, holdout))
                        n_replaced += 1
                    if n_in % a.log_every == 0:
                        LOG.info("Read %d records; included=%d, duplicates=%d, invalid=%d, elapsed=%.1fs", n_in, n_valid, n_replaced, n_bad, time.monotonic()-start)
                    if n_in % 100 == 0:
                        conn.commit()
            conn.commit()
        if n_valid == 0:
            raise SystemExit("No matching results found")
        LOG.info("Input finished: %d included, %d duplicated holdout keys, %d invalid records", n_valid, n_replaced, n_bad)
        if n_bad:
            LOG.warning("Skipped %d invalid records. Details: %s. Results are incomplete for these records.", n_bad, a.bad_json_log)

        if a.all_runs_csv:
            _output_rows(conn, "SELECT file_id,offset,length FROM history ORDER BY rowid", a.all_runs_csv, handles)
        if a.raw_csv:
            _output_rows(conn, "SELECT file_id,offset,length FROM latest ORDER BY family,holdout", a.raw_csv, handles)

        total_families = conn.execute("SELECT COUNT(DISTINCT family) FROM latest").fetchone()[0]
        LOG.info("Summarizing %d independent configuration families", total_families)
        summary_rows: list[dict[str, Any]] = []
        target_path = a.per_target_csv
        if target_path is None and a.csv is not None:
            target_path = a.csv.with_name(a.csv.stem + "_per_target" + a.csv.suffix)
        # Family-size buffering only, not global result buffering.
        targets_db = None
        if target_path:
            targets_db = sqlite3.connect(str(Path(tempdir) / "targets.sqlite"))
            targets_db.execute("CREATE TABLE rows (payload TEXT NOT NULL)")

        family_keys = [x[0] for x in conn.execute("SELECT DISTINCT family FROM latest ORDER BY family")]
        for idx, family in enumerate(family_keys, 1):
            results = [_load_pointer(handles, x) for x in conn.execute("SELECT file_id,offset,length FROM latest WHERE family=? ORDER BY holdout", (family,))]
            summary_rows.append(_summarize_family(results))
            if targets_db is not None:
                target_summary = summarize_per_target(results)
                for rec in target_summary.to_dict("records"):
                    # Pandas missing values round-trip as JSON null.
                    targets_db.execute("INSERT INTO rows(payload) VALUES (?)", (json.dumps(rec, ensure_ascii=False, default=str),))
                targets_db.commit()
            del results
            if idx % a.log_every == 0 or idx == total_families:
                LOG.info("Summarized %d/%d families, %.1fs elapsed", idx, total_families, time.monotonic()-start)

        summary = pd.DataFrame(summary_rows)
        summary = summary.sort_values(["dataset", "dimension", "ppd", "approach"])
        display_cols = [c for c in ["dataset", "approach", "dimension", "ppd", "classification_head", "regression_head", "use_cmaes_values", "id_mean_cls_acc", "ood_mean_cls_acc", "id_mean_cls_bal_acc", "ood_mean_cls_bal_acc", "id_mean_reg_nrmse", "ood_mean_reg_nrmse", "id_group_acc", "ood_group_acc", "id_group_bal_acc", "ood_group_bal_acc", "id_future_cls_acc", "ood_future_cls_acc", "id_future_reg_nrmse", "ood_future_reg_nrmse", "n_holdouts"] if c in summary.columns]
        preview = summary[display_cols]
        if len(preview) > 30:
            print(preview.head(30).to_string(index=False), flush=True)
            print(f"... remaining {len(preview)-30} rows omitted; pass --csv to save full summary.", flush=True)
        else:
            print(preview.to_string(index=False), flush=True)
        if a.csv:
            a.csv.parent.mkdir(parents=True, exist_ok=True)
            summary.to_csv(a.csv, index=False)
            LOG.info("Saved summary: %s", a.csv)
        if target_path and targets_db is not None:
            fields: dict[str, None] = {}
            for (payload,) in targets_db.execute("SELECT payload FROM rows"):
                fields.update({k: None for k in json.loads(payload)})
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
                writer.writeheader()
                for (payload,) in targets_db.execute("SELECT payload FROM rows"):
                    writer.writerow(json.loads(payload))
            LOG.info("Saved per-target summary: %s", target_path)
            targets_db.close()
        conn.close()
        for handle in handles:
            handle.close()
    LOG.info("Finished in %.1fs", time.monotonic()-start)


if __name__ == "__main__":
    main()
