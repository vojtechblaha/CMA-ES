"""Build reusable TabPFN V3 banks and optionally verify parity with raw pilot data."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from pfn_cmaes.decision.precomputed_context import BANK_FILENAME, build_context_bank  # noqa: E402
from pfn_cmaes.decision.tabpfn_model import LandscapeContextBank  # noqa: E402
from scripts.local.e00_validation import file_hash  # noqa: E402


def verify(root: Path, bank_path: Path, metadata: dict, functions: list[int]) -> list[dict]:
    checks = []
    for function in functions:
        for metric in metadata["metrics"]:
            options = {
                "dimension": 5,
                "excluded_function": function,
                "surrogate_names": metadata["surrogate_names"][::-1],  # Exercise runtime column reordering.
                "feature_protocol": metadata["feature_protocol"],
                "common_evolution_control": metadata["common_evolution_control"],
                "ranking_metric": metric,
            }
            start = time.perf_counter()
            raw = LandscapeContextBank(root, **options)
            raw_seconds = time.perf_counter() - start
            start = time.perf_counter()
            built = LandscapeContextBank(root, precomputed=bank_path, **options)
            built_seconds = time.perf_counter() - start
            if raw.ids != built.ids or raw.feature_names != built.feature_names:
                raise ValueError(f"Bank row identities or feature schema changed for f{function}/{metric}")
            for name in ("medians", "mean", "scale", "x", "y"):
                np.testing.assert_array_equal(getattr(raw, name), getattr(built, name), err_msg=name)
            query = dict(zip(raw.feature_names, raw.medians, strict=True))
            for feature_row in (query, {}):
                for actual, expected in zip(built.nearest(feature_row), raw.nearest(feature_row), strict=True):
                    np.testing.assert_array_equal(actual, expected)
            if any(row["function_id"] == function for row in built.ids):
                raise ValueError(f"Held-out function leaked for f{function}/{metric}")
            checks.append(
                {
                    "held_out_function": function,
                    "metric": metric,
                    "pool_rows": len(built.ids),
                    "context_rows": min(1000, len(built.ids)),
                    "raw_load_seconds": raw_seconds,
                    "precomputed_load_seconds": built_seconds,
                }
            )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Collection bank root, including models/ for attention")
    parser.add_argument("output", type=Path, help="Fresh persistent directory for the built banks and report")
    parser.add_argument("--attention", action="store_true", help="Build one bank per encoded attention fold")
    parser.add_argument("--verify", action="store_true", help="Compare all pilot folds and metrics to the raw loader")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.attention:
        banks = sorted((source / "attention_context").glob("*/"))
        folds = {
            file_hash(path): int(path.stem.rsplit("_f", 1)[1])
            for path in (source / "models").glob("attention_dim*_heldout_f*.pt")
        }
        if not banks or {bank.name for bank in banks} != set(folds):
            raise ValueError("Attention bank folders must match the saved fold checkpoint hashes")
    else:
        banks, folds = [source], {}

    report = {"source": str(source), "status": "running", "banks": []}
    report_path = output / "build_report.json"
    cache = {} if args.attention else None
    try:
        for root in banks:
            relative = root.relative_to(source) / BANK_FILENAME
            bank_path = output / relative
            start = time.perf_counter()
            metadata = build_context_bank(root, bank_path, label_cache=cache)
            result = {
                "path": relative.as_posix(),
                "bytes": bank_path.stat().st_size,
                "sha256": file_hash(bank_path),
                "build_seconds": time.perf_counter() - start,
                "metadata": metadata,
            }
            report["banks"].append(result)
            if args.verify:
                functions = [folds[root.name]] if args.attention else metadata["function_ids"]
                result["parity"] = verify(root, bank_path, metadata, functions)
            print(f"{relative}: {metadata['row_count']} rows", flush=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if cache is not None:
            report["unique_rank_states_computed"] = len(cache)
        report["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
