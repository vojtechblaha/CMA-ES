#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cocoex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify COCO/BBOB instance selection and observer output.")
    parser.add_argument("--function-id", type=int, required=True)
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--instances-start", type=int, default=1)
    parser.add_argument("--instances-end", type=int, default=15)
    parser.add_argument(
        "--info",
        type=Path,
        default=None,
        help="Optional COCO .info file whose recorded instance IDs must also match.",
    )
    return parser.parse_args()


def expected_ids(args: argparse.Namespace) -> list[int]:
    return list(range(args.instances_start, args.instances_end + 1))


def suite_ids(args: argparse.Namespace) -> list[int]:
    suite = cocoex.Suite(
        "bbob",
        f"instances: {args.instances_start}-{args.instances_end}",
        f"dimensions: {args.dimension} function_indices: {args.function_id}",
    )
    return [int(problem.id_instance) for problem in suite]


def info_ids(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    data_lines = [line for line in text.splitlines() if ".dat," in line]
    if len(data_lines) != 1:
        raise ValueError(f"Expected one data line in {path}, found {len(data_lines)}")
    return [int(value) for value in re.findall(r"(?:^|,\s)(\d+):", data_lines[0])]


def main() -> int:
    args = parse_args()
    expected = expected_ids(args)
    resolved = suite_ids(args)
    if resolved != expected:
        raise SystemExit(f"COCO suite mismatch: expected {expected}, resolved {resolved}")
    print(f"COCO suite instances verified: {resolved}")

    if args.info is not None:
        recorded = info_ids(args.info)
        if recorded != expected:
            raise SystemExit(f"COCO observer mismatch in {args.info}: expected {expected}, recorded {recorded}")
        print(f"COCO observer instances verified: {recorded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
