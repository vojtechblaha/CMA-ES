"""Measure five BBOB functions and probe the intended V3 context size."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.local.e00_validation import (  # noqa: E402
    PORTFOLIO,
    file_hash,
    read_jsonl,
    require,
    run_directory,
    validate_dataset,
    validate_evaluation,
    validate_warmup_prefix,
)
from scripts.local.run_e00_pilot import EXTRACTORS, Pilot, now  # noqa: E402

FUNCTIONS = (1, 8, 12, 15, 21)
WIDTHS = (24, 55, 64)


def capacity_worker(device: str, width: int, output: Path) -> None:
    import numpy as np
    import torch

    from pfn_cmaes.landscape_features import new_tabpfn_v3

    gpu = device.startswith("cuda")
    if gpu:
        require(torch.cuda.is_available(), "CUDA is not available in this runtime")
        torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1000, width)).astype(np.float32)
    y = rng.uniform(size=(1000, len(PORTFOLIO))).astype(np.float32)
    queries = rng.normal(size=(3, width)).astype(np.float32)
    model = new_tabpfn_v3(device=device, seed=42, n_estimators=2)
    timings, predictions = [], []
    try:
        for query in queries:
            start = time.perf_counter()
            scores = []
            for target in y.T:
                model.fit(x, target)
                scores.append(float(model.predict(query[None, :])[0]))
            if gpu:
                torch.cuda.synchronize(device)
            require(np.isfinite(scores).all(), "Nonfinite V3 predictions")
            timings.append(time.perf_counter() - start)
            predictions.append(scores)
    finally:
        output.write_text(
            json.dumps(
                {
                    "data": "synthetic capacity probe",
                    "device": device,
                    "torch": torch.__version__,
                    "context_rows": len(x),
                    "width": width,
                    "estimators": 2,
                    "scores_per_decision": len(PORTFOLIO),
                    "seconds_per_decision": timings,
                    "predictions": predictions,
                    "cuda_peak_allocated": torch.cuda.max_memory_allocated(device) if gpu else None,
                    "cuda_peak_reserved": torch.cuda.max_memory_reserved(device) if gpu else None,
                    "cuda_total_bytes": torch.cuda.get_device_properties(device).total_memory if gpu else None,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def capacity(pilot: Pilot) -> None:
    results = pilot.report["capacity"] = {}
    for width in reversed(WIDTHS):
        output = pilot.output / f"capacity_width{width}.json"
        try:
            pilot.command(
                f"capacity_width{width}",
                [sys.executable, str(Path(__file__).resolve()), "--worker", pilot.device, str(width), str(output)],
                "capacity",
            )
        finally:
            if output.exists():
                results[str(width)] = json.loads(output.read_text(encoding="utf-8"))
            pilot.save()


def representative(pilot: Pilot) -> None:
    for function in FUNCTIONS:
        pilot.cli(
            f"warmup_f{function}",
            "warmup",
            function,
            [
                "--fixed_surrogate",
                PORTFOLIO[0],
                "--evolution_control",
                "all",
                "--warmup_true_evals",
                "100",
                "--max_generations",
                "10",
                "--max_true_evals",
                "100",
            ],
            stage="reference",
        )
    for extractor in (None, *EXTRACTORS):
        name = extractor or "matched_raw"
        experiment = f"{name}_bank"
        corpus = pilot.output / "artifacts" / experiment
        evidence = pilot.report["families"][name] = {"datasets": {}, "training": [], "evaluations": []}
        for function in FUNCTIONS:
            extra = ["--generate_dataset", "--max_generations", "20", "--max_true_evals", "200"]
            if extractor is None:
                extra += ["--collect_improvement_labels"]
            pilot.cli(f"{name}_collect_f{function}", experiment, function, extra, extractor, "collect")
            run = run_directory(corpus, function)
            dataset = run / "dataset.jsonl"
            audit = validate_dataset(dataset, function, extractor)
            rows = read_jsonl(dataset)
            audit["auxiliary_true_evaluations"] = sum(
                row["metadata"].get("matched_improvement", {}).get("auxiliary_true_evaluations", 0) for row in rows
            )
            audit["token_bytes"] = sum(
                (run / row["landscape_token_file"]).stat().st_size for row in rows if row.get("landscape_token_file")
            )
            evidence["datasets"][str(function)] = audit
            pilot.save()
        if extractor is None:
            continue
        for function in FUNCTIONS:
            if extractor == "tabpfn_attention":
                pilot.cli(
                    f"{name}_train_f{function}",
                    experiment,
                    function,
                    [
                        "--train_decision_model",
                        "--train_epochs",
                        "1",
                        "--train_steps_per_epoch",
                        "1",
                        "--train_batch_size",
                        "2",
                        "--attention_features",
                        "64",
                    ],
                    extractor,
                    "train",
                )
                import torch

                checkpoint = corpus / "models" / f"attention_dim5_heldout_f{function}.pt"
                state = torch.load(checkpoint, weights_only=True, map_location="cpu")
                require(
                    state["training_function_ids"] == [f for f in FUNCTIONS if f != function], "Attention fold leakage"
                )
                require(
                    state["training_samples"] == 24 and state["pool_config"]["out_dim"] == 64, "Wrong attention fold"
                )
                evidence["training"].append({"held_out": function, "samples": 24, "sha256": file_hash(checkpoint)})
            evaluation = f"{name}_kendall"
            pilot.cli(
                f"{name}_eval_f{function}",
                evaluation,
                function,
                [
                    "--ranking_metric",
                    "kendall",
                    "--warmup_true_evals",
                    "100",
                    "--max_generations",
                    "13",
                    "--max_true_evals",
                    "115",
                    "--context_experiment",
                    experiment,
                    "--context_size",
                    "1000",
                    "--tabpfn_estimators",
                    "2",
                ],
                extractor,
            )
            run = run_directory(pilot.output / "artifacts" / evaluation, function)
            audit = validate_evaluation(run, function, "kendall", foundation=True, warmup_true_evals=100)
            require(audit["actual_context_counts"] == [40] and audit["selector_decisions"] == 3, "Wrong sample size")
            audit["warmup_prefix"] = validate_warmup_prefix(
                run, run_directory(pilot.output / "artifacts/warmup", function), 100
            )
            audit["generation_log_bytes"] = (run / "generation_logs.jsonl").stat().st_size
            evidence["evaluations"].append(audit)
            pilot.save()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("capacity", "representative"))
    parser.add_argument("--worker", nargs=3, metavar=("DEVICE", "WIDTH", "OUTPUT"))
    args = parser.parse_args()
    if args.worker:
        device, width, output = args.worker
        capacity_worker(device, int(width), Path(output))
        return 0
    if args.output_dir is None or args.mode is None:
        parser.error("--mode and a fresh --output-dir are required")
    pilot = Pilot(args.output_dir, args.device, 900, ROOT / "landscape_analysis", True)
    report = pilot.report
    report.update(scope=f"E00 resource check: {args.mode}", status="running")
    if args.mode == "representative":
        report["configuration"].update(
            functions=FUNCTIONS, metrics=["kendall"], true_budget=115, evaluation_max_generations=13
        )
    else:
        report["configuration"] = {
            "context_size": 1000,
            "widths": WIDTHS,
            "estimators": 2,
            "decisions_per_width": 3,
            "data": "synthetic",
        }
    report["pending_gates"] = ["Real 1,000-row context and cluster execution", "Full 24-function production corpus"]
    report["source_sha256"][str(Path(__file__).relative_to(ROOT))] = file_hash(Path(__file__))
    pilot.save()
    try:
        require(not report["foundation"]["preflight_blockers"], str(report["foundation"]["preflight_blockers"]))
        (capacity if args.mode == "capacity" else representative)(pilot)
        report["status"] = "passed"
        report["foundation"]["status"] = "passed"
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report["foundation"]["status"] = "failed"
        return 1
    finally:
        report["finished_at_utc"] = now()
        report["total_output_bytes"] = sum(p.stat().st_size for p in pilot.output.rglob("*") if p.is_file())
        pilot.save()
        print(f"{report['status']}: {pilot.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
