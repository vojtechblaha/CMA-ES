"""Collect per-fold attention-head and context-bank results into one JSON summary.

Reads the attempt folders written by run_attention_training.sh and
run_attention_banks.sh. Stdlib only, so it runs with the login node's python3:
    python3 summarize_attention.py /storage/brno2/home/furdav/CMA-ES production_v1
Writes results/attention_heads/<run>_summary.json and prints a short report.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EPOCH = re.compile(r"epoch=(\d+)/(\d+) loss=([0-9.]+)")
ENCODED = re.compile(r"encoded (\d+) context records")
DEVICE = re.compile(r"^\S+\+cu\d+ (.+)$", re.MULTILINE)


def read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def number(path: Path) -> int | None:
    text = read(path)
    return int(text) if text else None


def status(attempt: Path) -> dict:
    text = read(attempt / "status.txt") or ""
    fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {"attempt": attempt.name, "exit_code": fields.get("exit_code"), "stage": fields.get("stage")}


def completed(attempts: list[dict]) -> list[dict]:
    return [a for a in attempts if a["exit_code"] == "0" and a["stage"] == "completed"]


def head(folder: Path) -> dict:
    attempts = [status(a) for a in sorted(folder.glob("attempt_*"))]
    entry = {"attempts": attempts}
    done = completed(attempts)
    if len(done) != 1:
        entry["error"] = f"{len(done)} completed attempts"
        return entry
    attempt = folder / done[0]["attempt"]
    sha, checkpoint = (read(attempt / "models.sha256") or " ").split(maxsplit=1)
    log = read(attempt / "train.log") or ""
    contexts = sorted(p.name for p in (attempt / "attention_context").glob("*/"))
    device = DEVICE.search(read(attempt / "job.log") or "")
    encoded = ENCODED.search(log)
    entry.update(
        completed_attempt=attempt.name,
        checkpoint=checkpoint.strip(),
        checkpoint_sha256=sha,
        context_folders=contexts,
        context_matches_checkpoint=contexts == [sha],
        encoded_context_records=int(encoded.group(1)) if encoded else None,
        epoch_losses=[float(m.group(3)) for m in EPOCH.finditer(log)],
        train_seconds=number(attempt / "train_seconds.txt"),
        max_rss_kb=number(attempt / "max_rss_kb.txt"),
        device=device.group(1).strip() if device else None,
        source_commit=read(attempt / "source_commit.txt"),
    )
    return entry


def bank(folder: Path, checkpoint_sha256: str | None) -> dict:
    attempts = [status(a) for a in sorted(folder.glob("attempt_*"))]
    entry = {"attempts": attempts}
    done = completed(attempts)
    if len(done) != 1:
        entry["error"] = f"{len(done)} completed attempts"
        return entry
    attempt = folder / done[0]["attempt"]
    report = json.loads((attempt / "precomputed" / "build_report.json").read_text(encoding="utf-8"))
    banks = report["banks"]
    entry.update(
        completed_attempt=attempt.name,
        report_status=report["status"],
        build_seconds=number(attempt / "build_seconds.txt"),
        max_rss_kb=number(attempt / "max_rss_kb.txt"),
        unique_rank_states_computed=report.get("unique_rank_states_computed"),
        banks=[
            {
                "path": b["path"],
                "rows": b["metadata"]["row_count"],
                "bytes": b["bytes"],
                "sha256": b["sha256"],
                "build_seconds": b["build_seconds"],
                "parity_checks": len(b.get("parity", [])),
                "parity_metrics": sorted({p["metric"] for p in b.get("parity", [])}),
            }
            for b in banks
        ],
    )
    entry["bank_matches_checkpoint"] = len(banks) == 1 and Path(banks[0]["path"]).parent.name == checkpoint_sha256
    return entry


def summarize(project: Path, run: str) -> dict:
    folds = {}
    for fold in range(1, 25):
        h = head(project / "results" / "attention_heads" / run / f"f{fold}")
        b = bank(project / "results" / "context_banks" / run / "attention" / f"f{fold}", h.get("checkpoint_sha256"))
        folds[str(fold)] = {"head": h, "bank": b}
    heads = [f["head"] for f in folds.values() if "error" not in f["head"]]
    banks = [f["bank"] for f in folds.values() if "error" not in f["bank"]]
    hashes = [h["checkpoint_sha256"] for h in heads]
    return {
        "run": run,
        "heads_completed": len(heads),
        "heads_verified": sum(h["context_matches_checkpoint"] for h in heads),
        "distinct_checkpoints": len(set(hashes)),
        "head_train_seconds_total": sum(h["train_seconds"] or 0 for h in heads),
        "banks_completed": len(banks),
        "banks_verified": sum(b["report_status"] == "passed" and b["bank_matches_checkpoint"] for b in banks),
        "bank_build_seconds_total": sum(b["build_seconds"] or 0 for b in banks),
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path)
    parser.add_argument("run", nargs="?", default="production_v1")
    args = parser.parse_args()
    summary = summarize(args.project, args.run)
    output = args.project / "results" / "attention_heads" / f"{args.run}_summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "folds"})
    for fold, entry in summary["folds"].items():
        for kind in ("head", "bank"):
            if "error" in entry[kind]:
                print(f"f{fold} {kind}: {entry[kind]['error']}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
