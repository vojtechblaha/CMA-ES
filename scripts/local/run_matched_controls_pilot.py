"""Verify joint-state ranking/BCE/MSE controls before launching E04."""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.ranking import MATCHED_CONTROL, MATCHED_UTILITY_PROTOCOL, checkpoint_filename  # noqa: E402
from pfn_cmaes.training.decision_model_trainer import load_training_records  # noqa: E402
from scripts.local.e00_validation import (  # noqa: E402
    FUNCTIONS,
    METRICS,
    PORTFOLIO,
    file_hash,
    read_jsonl,
    require,
    run_directory,
    validate_dataset,
    validate_evaluation,
    validate_training_log,
    validate_warmup_prefix,
)
from scripts.local.run_e00_pilot import Pilot, now  # noqa: E402
from scripts.local.verify_coco_instances import info_ids  # noqa: E402

VARIANTS = [("ranking", metric) for metric in METRICS] + [
    ("improvement_bce", "kendall"),
    ("improvement_mse", "kendall"),
]


def validate_matched_evaluation(run: Path, function: int, target: str) -> dict:
    logs = read_jsonl(run / "generation_logs.jsonl")
    (summary,) = read_jsonl(run / "run_summary.jsonl")
    require(
        (summary["function_id"], summary["instance_id"], summary["dimension"]) == (function, 1, 5), "Wrong run identity"
    )
    require(np.isfinite(summary["best_y"]), "Nonfinite objective result")
    require(summary["logs"] == logs and len(logs) == summary["generations"] == 30, "Wrong matched run length")
    require(summary["true_evaluations"] == sum(log["num_true_evals"] for log in logs) == 200, "Wrong matched budget")
    require(summary["metadata"]["auxiliary_true_evaluations"] == 0, "Online evaluation performed auxiliary labels")
    for generation, log in enumerate(logs):
        require(log["generation_index"] == generation, "Wrong generation order")
        require(log["metadata"]["prediction_target"] == target, "Wrong online formulation")
        require(log["metadata"]["common_evolution_control"] == MATCHED_CONTROL, "Wrong online control")
        if generation < 10:
            require(log["surrogate_name"] is None and log["num_true_evals"] == 10, "Incorrect initialization")
            require(
                log["metadata"]["decision_metadata"].get("warmup") is True and log["num_surrogate_evals"] == 0,
                "Initialization queried a surrogate",
            )
        else:
            require(log["num_true_evals"] == 5, "Incorrect top50 budget")
            if target == "improvement_mse":
                predictions = log["metadata"]["decision_metadata"]["predicted_utility_losses"]
                require(log["surrogate_name"] == min(predictions, key=predictions.get), "MSE selection is not argmin")
            else:
                scores = log["decision_goodness"]
                require(tuple(scores) == PORTFOLIO and np.isfinite(list(scores.values())).all(), "Invalid BCE scores")
                maximum = max(scores.values())
                expected = next(name for name, value in scores.items() if value >= maximum - 0.001)
                require(log["surrogate_name"] == expected, "BCE selection differs from the legacy tie rule")
    return {
        "function": function,
        "prediction_target": target,
        "generations": 30,
        "true_evaluations": 200,
        "selector_decisions": 20,
        "warmup_true_evaluations": 100,
    }


def run(pilot: Pilot) -> int:
    report = pilot.report
    report.update(scope="Matched-target plumbing pilot, not an E04 performance comparison", matched_controls={})
    report["configuration"]["target_variants"] = VARIANTS
    report["source_sha256"][str(Path(__file__).relative_to(REPO_ROOT))] = file_hash(Path(__file__))
    try:
        pilot.command(
            "matched_contracts",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                *[
                    str(REPO_ROOT / "tests" / name)
                    for name in (
                        "test_matched_improvement.py",
                        "test_shared_warmup.py",
                        "test_ranking.py",
                        "test_landscape_chronology.py",
                    )
                ],
            ],
            "contracts",
        )
        pilot.warmup_references()
        experiment = "e00_matched_train"
        corpus = pilot.output / "artifacts" / experiment
        evidence = report["matched_controls"]
        evidence.update(collection=[], training=[], evaluations=[])
        for function in FUNCTIONS:
            pilot.cli(
                f"joint_collect_f{function}",
                experiment,
                function,
                [
                    "--generate_dataset",
                    "--collect_improvement_labels",
                    "--max_generations",
                    "20",
                    "--max_true_evals",
                    "200",
                ],
                stage="collect",
            )
            directory = run_directory(corpus, function)
            audit = validate_dataset(directory / "dataset.jsonl", function)
            rows = read_jsonl(directory / "dataset.jsonl")
            require(
                all(row["metadata"]["matched_improvement"]["protocol"] == MATCHED_UTILITY_PROTOCOL for row in rows),
                "Missing utility protocol",
            )
            require(all(tuple(row["surrogate_scores"]) == PORTFOLIO for row in rows), "Wrong utility actions")
            auxiliary = sum(row["metadata"]["matched_improvement"]["auxiliary_true_evaluations"] for row in rows)
            require(auxiliary == 950, "Expected 19 × 5 × 10 auxiliary calls")
            (summary,) = read_jsonl(directory / "run_summary.jsonl")
            require(summary["metadata"]["auxiliary_true_evaluations"] == auxiliary, "Auxiliary accounting mismatch")
            audit["auxiliary_true_evaluations"] = auxiliary
            evidence["collection"].append(audit)
        pilot.cli(
            "ranking_only_reference_f1",
            "e00_ranking_only_reference",
            1,
            ["--generate_dataset", "--max_generations", "20", "--max_true_evals", "200"],
            stage="collection_reference",
        )
        ordinary = read_jsonl(run_directory(pilot.output / "artifacts/e00_ranking_only_reference", 1) / "dataset.jsonl")
        joint = read_jsonl(run_directory(corpus, 1) / "dataset.jsonl")
        fields = (
            "candidate_x",
            "true_y",
            "true_ranks",
            "surrogate_ranks",
            "surrogate_predictions",
            "history_x",
            "history_y",
            "optimizer_state",
        )
        require(
            all(all(a[key] == b[key] for key in fields) for a, b in zip(ordinary, joint, strict=True)),
            "Joint labels altered collection states",
        )
        evidence["ranking_only_trajectory_equal"] = True
        for function in FUNCTIONS:
            identities = []
            for target, metric in VARIANTS:
                records = load_training_records(
                    corpus,
                    target_dimension=5,
                    held_out_function_id=function,
                    surrogate_names=PORTFOLIO,
                    prediction_target=target,
                    common_evolution_control=MATCHED_CONTROL,
                )
                ids = [(row["run_id"], row["generation_index"]) for row in records]
                require(
                    len(ids) == 19 and all(row["function_id"] != function for row in records), "Invalid training fold"
                )
                identities.append(ids)
                pilot.cli(
                    f"train_f{function}_{target}_{metric}",
                    experiment,
                    function,
                    [
                        "--prediction_target",
                        target,
                        "--ranking_metric",
                        metric,
                        "--train_decision_model",
                        "--train_epochs",
                        "1",
                        "--train_steps_per_epoch",
                        "1",
                        "--train_batch_size",
                        "2",
                        "--train_hidden_dim",
                        "128",
                        "--train_shuffle_buffer",
                        "8",
                    ],
                    stage="train",
                )
                checkpoint = corpus / "models" / checkpoint_filename(5, function, target, metric)
                evidence["training"].append(
                    {
                        "function": function,
                        "target": target,
                        "metric": metric,
                        "checkpoint_sha256": file_hash(checkpoint),
                        "eligible_state_ids": ids,
                        "loss": validate_training_log(Path(report["commands"][-1]["log"])),
                    }
                )
                pilot.save()
            require(all(ids == identities[0] for ids in identities), "Targets used different training states")
            for target, metric in VARIANTS:
                evaluation = f"e00_matched_{target}_{metric}"
                filename = checkpoint_filename(5, function, target, metric)
                destination = pilot.output / "artifacts" / evaluation / "models" / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(corpus / "models" / filename, destination)
                pilot.cli(
                    f"eval_f{function}_{target}_{metric}",
                    evaluation,
                    function,
                    [
                        "--prediction_target",
                        target,
                        "--ranking_metric",
                        metric,
                        "--warmup_true_evals",
                        "100",
                        "--max_generations",
                        "40",
                        "--max_true_evals",
                        "200",
                    ],
                    stage="evaluate",
                )
                directory = run_directory(pilot.output / "artifacts" / evaluation, function)
                audit = (
                    validate_evaluation(directory, function, metric, warmup_true_evals=100)
                    if target == "ranking"
                    else validate_matched_evaluation(directory, function, target)
                )
                audit["warmup_prefix"] = validate_warmup_prefix(
                    directory, run_directory(pilot.output / "artifacts/e00_warmup_reference", function), 100
                )
                info = pilot.output / "exdata" / f"{evaluation}_bbob_dim5_f{function}" / f"bbobexp_f{function}.info"
                require(info_ids(info) == [1], "COCO instance mismatch")
                evidence["evaluations"].append(audit)
                audit["run_directory"] = str(directory)
                pilot.save()
        evidence["status"] = "passed"
        report["pending_gates"] = [
            g for g in report["pending_gates"] if not g.startswith(("Common 100-", "Matched five-"))
        ]
        report.update(status="partial", requested_paths_status="passed")
        return 0
    except Exception as exc:
        report.update(status="failed", requested_paths_status="failed", error=f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        report["finished_at_utc"] = now()
        report["total_output_bytes"] = sum(p.stat().st_size for p in pilot.output.rglob("*") if p.is_file())
        pilot.save()
        print(f"[matched pilot] {report['status']}; {pilot.output / 'report.json'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "results/e00" / f"matched_{uuid.uuid4().hex[:8]}"
    )
    args = parser.parse_args()
    try:
        pilot = Pilot(args.output_dir, "cpu", 600, REPO_ROOT / "landscape_analysis", False)
    except FileExistsError:
        parser.error("Choose a fresh --output-dir; existing results are preserved")
    return run(pilot)


if __name__ == "__main__":
    raise SystemExit(main())
