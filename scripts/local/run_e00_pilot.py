"""Run an isolated E00 plumbing pilot; report full-study blockers explicitly."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import math
import os
import platform
import runpy
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfn_cmaes.storage.provenance import source_metadata  # noqa: E402
from scripts.local.e00_validation import (  # noqa: E402
    CONTROL,
    FUNCTIONS,
    METRICS,
    PORTFOLIO,
    file_hash,
    read_jsonl,
    require,
    run_directory,
    validate_checkpoint,
    validate_dataset,
    validate_evaluation,
    validate_training_log,
    validate_warmup_prefix,
)
from scripts.local.verify_coco_instances import info_ids  # noqa: E402

EXTRACTORS = ("ela", "deepela_medium_50d_r10", "tabpfn_attention")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def installed_versions() -> dict[str, str]:
    return dict(
        sorted(
            (d.metadata["Name"].lower(), d.version) for d in importlib.metadata.distributions() if d.metadata["Name"]
        )
    )


def foundation_blockers(project: Path, versions: dict, python_version: tuple = sys.version_info[:2]) -> list[str]:
    blockers = []
    if not (project / "src/landscape_embeddings").is_dir():
        blockers.append(f"Missing landscape project: {project / 'src/landscape_embeddings'}")
    if python_version != (3, 11):
        blockers.append(
            f"Tested foundation runtime requires Python 3.11; found {python_version[0]}.{python_version[1]}"
        )
    for line in (REPO_ROOT / "requirements-tabpfn-v3.txt").read_text().splitlines() + ["pflacco==1.2.2"]:
        if not line or line.startswith("#"):
            continue
        name, expected = line.strip().split("==")
        actual = versions.get(name.lower())
        if actual is None or actual.split("+")[0] != expected:
            blockers.append(f"{name}: tested {expected}, installed {actual or 'MISSING'}")
    return blockers


class PeakMemory:
    """Read the executing interpreter's native process high-water mark."""

    def __init__(self, pid: int):
        self.pid, self.peak, self.handle = pid, None, None
        self.method = "unavailable"
        if os.name == "nt":
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t)
                    for name in (
                        "peak_working",
                        "working",
                        "peak_paged",
                        "paged",
                        "peak_nonpaged",
                        "nonpaged",
                        "pagefile",
                        "peak_pagefile",
                    )
                ]

            self.counters = Counters()
            self.counters.cb = ctypes.sizeof(Counters)
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.kernel.OpenProcess.restype = wintypes.HANDLE
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            self.memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            self.handle = self.kernel.OpenProcess(0x1000 | 0x10, False, pid)
            if self.handle:
                self.method = "Windows PeakWorkingSetSize in executing interpreter"
        elif sys.platform.startswith("linux"):
            self.method = "Linux VmHWM in executing interpreter"

    def sample(self) -> None:
        value = None
        if self.handle:
            if self.memory_info(self.handle, ctypes.byref(self.counters), ctypes.sizeof(self.counters)):
                value = self.counters.peak_working
        elif sys.platform.startswith("linux"):
            try:
                for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        value = int(line.split()[1]) * 1024
            except (OSError, ValueError):
                pass
        if value is not None:
            self.peak = max(value, self.peak or 0)

    def close(self) -> None:
        if self.handle:
            self.kernel.CloseHandle(self.handle)


def measured_worker(metrics_path: Path, args: list[str]) -> int:
    """Measure inside Python, avoiding Windows venv redirector PIDs."""
    try:
        require(bool(args), "Worker needs a Python entry point")
        if args[0] == "-m":
            sys.argv = args[1:]
            runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        elif args[0] == "-c":
            sys.argv = ["-c", *args[2:]]
            exec(compile(args[1], "<e00-command>", "exec"), {"__name__": "__main__"})
        else:
            sys.argv = args
            runpy.run_path(args[0], run_name="__main__")
    finally:
        memory = PeakMemory(os.getpid())
        try:
            memory.sample()
            metrics_path.write_text(
                json.dumps(
                    {"worker_pid": os.getpid(), "peak_rss_bytes": memory.peak, "memory_measurement": memory.method}
                ),
                encoding="utf-8",
            )
        finally:
            memory.close()
    return 0


def stop_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


class Pilot:
    def __init__(
        self,
        output: Path,
        device: str,
        timeout: float,
        project: Path,
        include_foundation: bool,
        warmup_true_evals: int = 100,
    ):
        require(warmup_true_evals in range(0, 200, 10), "Pilot warm-up must be a multiple of ten from zero through 190")
        self.warmup_true_evals = warmup_true_evals
        self.output, self.device, self.timeout, self.project = output.resolve(), device, timeout, project.resolve()
        # JSONL logging appends. Refuse even an empty existing directory rather than mix attempts.
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "logs").mkdir()
        versions = installed_versions()
        revision = source_metadata(REPO_ROOT)
        sources = [
            REPO_ROOT / "examples/run_coco_experiment.py",
            Path(__file__).resolve(),
            Path(__file__).with_name("e00_validation.py"),
            *sorted((REPO_ROOT / "src/pfn_cmaes").rglob("*.py")),
        ]
        self.report = {
            "schema_version": 1,
            "status": "running",
            "started_at_utc": now(),
            "scope": "small plumbing pilot, not a scientific comparison",
            "full_study_ready": False,
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "device": device,
            "git_commit": revision["commit"],
            "git_dirty": revision["dirty"],
            "git_metadata_provider": revision["provider"],
            "source_sha256": {str(p.relative_to(REPO_ROOT)): file_hash(p) for p in sources},
            "configuration": {
                "functions": FUNCTIONS,
                "instance": 1,
                "dimension": 5,
                "seed": 42,
                "population": 10,
                "collection_generations": 20,
                "true_budget": 200,
                "warmup_true_evals": warmup_true_evals,
                "evaluation_max_generations": 40,
                "train_steps": 1,
                "context_size": 1000,
            },
            "packages": versions,
            "commands": [],
            "families": {},
            "warmup_references": {},
            "foundation": {
                "requested": include_foundation,
                "preflight_blockers": foundation_blockers(self.project, versions),
                "weights": "Not probed in preflight; actual fit/predict must succeed when requested.",
            },
            "pending_gates": [
                "Common 100-evaluation warm-up across custom PFN and baseline policies (separate branch)",
                "Matched five-surrogate improvement controls and I_MSE (separate branch)",
                "Full-study corpus, 1000 eligible neighbors, and all 24 held-out functions",
                "Representative f1/f8/f12/f15/f21 resource sample before full-run estimates",
            ],
        }
        self.save()

    @staticmethod
    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return result.stdout.strip()

    def save(self) -> None:
        temporary = self.output / "report.json.tmp"
        temporary.write_text(json.dumps(self.report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.output / "report.json")

    def command(self, label: str, argv: list[str], stage: str) -> None:
        number = len(self.report["commands"]) + 1
        log = self.output / "logs" / f"{number:02}_{label}.log"
        metrics = log.with_suffix(".resources.json")
        executed = [argv[0], str(Path(__file__).resolve()), "--_measure", str(metrics), *argv[1:]]
        record = {
            "label": label,
            "stage": stage,
            "argv": argv,
            "executed_argv": executed,
            "cwd": str(self.output),
            "log": str(log),
            "started_at_utc": now(),
            "status": "running",
        }
        self.report["commands"].append(record)
        self.save()
        print(f"[E00 {number:02}] {label}", flush=True)
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUTF8": "1",
            "TABPFN_NO_BROWSER": "1",
            "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
        }
        start = time.monotonic()
        process, timed_out = None, False
        try:
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(
                    executed,
                    cwd=self.output,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                )
                try:
                    process.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    stop_process_tree(process)
            record["status"] = "passed" if process.returncode == 0 and not timed_out else "failed"
        except BaseException as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            resource_data = json.loads(metrics.read_text()) if metrics.exists() else {}
            record.update(
                ended_at_utc=now(),
                wall_seconds=time.monotonic() - start,
                returncode=process.returncode if process else None,
                timed_out=timed_out,
                peak_rss_bytes=resource_data.get("peak_rss_bytes"),
                worker_pid=resource_data.get("worker_pid"),
                memory_measurement=resource_data.get("memory_measurement", "unavailable: worker interrupted"),
            )
            self.save()
        require(record["status"] == "passed", f"Command failed or timed out: {label}; see {log}")

    def cli(
        self,
        label: str,
        experiment: str,
        function: int,
        extra: list[str],
        extractor: str | None = None,
        stage: str = "evaluate",
    ) -> None:
        argv = [
            sys.executable,
            str(REPO_ROOT / "examples/run_coco_experiment.py"),
            "--experiment_name",
            experiment,
            "--output_dir",
            str(self.output / "artifacts"),
            "--function_id",
            str(function),
            "--dimension",
            "5",
            "--seed",
            "42",
            "--pop_size",
            "10",
            "--instances_start",
            "1",
            "--instances_end",
            "1",
            "--prediction_target",
            "ranking",
            "--evolution_control",
            "top_fraction",
            "--device",
            self.device,
            "--no_coco_postprocessing",
        ]
        if extractor:
            argv += [
                "--model_type",
                "tabpfn_v3",
                "--feature_extractor",
                extractor,
                "--landscape_project_dir",
                str(self.project),
                "--feature_seed",
                "42",
            ]
        self.command(label, argv + extra, stage)

    def family(self, extractor: str | None = None) -> None:
        from pfn_cmaes.ranking import checkpoint_filename
        from pfn_cmaes.training.decision_model_trainer import load_training_records

        name = extractor or "custom_pfn"
        experiment = f"e00_{name}_train"
        corpus = self.output / "artifacts" / experiment
        evidence = {"status": "running", "datasets": {}, "training": [], "evaluations": []}
        self.report["families"][name] = evidence
        for function in FUNCTIONS:
            self.cli(
                f"{name}_collect_f{function}",
                experiment,
                function,
                ["--generate_dataset", "--max_generations", "20", "--max_true_evals", "200"],
                extractor,
                "collect",
            )
            evidence["datasets"][str(function)] = validate_dataset(
                run_directory(corpus, function) / "dataset.jsonl", function, extractor
            )
            self.save()
        for function in FUNCTIONS:
            if extractor is None:
                eligible = load_training_records(
                    corpus,
                    target_dimension=5,
                    held_out_function_id=function,
                    surrogate_names=PORTFOLIO,
                    prediction_target="ranking",
                    common_evolution_control=CONTROL,
                )
                ids = sorted({row["function_id"] for row in eligible})
                require(
                    ids == [next(f for f in FUNCTIONS if f != function)] and len(eligible) == 19,
                    "Wrong held-out training pool",
                )
            for metric in METRICS if extractor is None else ("kendall",):
                self.cli(
                    f"{name}_train_f{function}_{metric}",
                    experiment,
                    function,
                    [
                        "--train_decision_model",
                        "--ranking_metric",
                        metric,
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
                        "--attention_features",
                        "64",
                    ],
                    extractor,
                    "train",
                )
                if extractor is None:
                    checkpoint = corpus / "models" / checkpoint_filename(5, function, "ranking", metric)
                    audit = validate_checkpoint(checkpoint, function, metric)
                    audit.update(eligible_training_functions=ids, eligible_training_records=len(eligible))
                    audit["training_loss"] = validate_training_log(Path(self.report["commands"][-1]["log"]))
                    evidence["training"].append(audit)
                elif extractor == "tabpfn_attention":
                    import torch

                    path = corpus / "models" / f"attention_dim5_heldout_f{function}.pt"
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    require(
                        checkpoint["held_out_function"] == function and checkpoint["dimension"] == 5,
                        "Wrong attention fold",
                    )
                    require(
                        checkpoint["training_function_ids"] == [next(f for f in FUNCTIONS if f != function)],
                        "Attention training leakage",
                    )
                    require(
                        checkpoint["pool_config"]["out_dim"] == 64 and checkpoint["training_samples"] == 6,
                        "Wrong attention training samples or width",
                    )
                    evidence["training"].append(
                        {
                            "path": str(path),
                            "sha256": file_hash(path),
                            "held_out_function": function,
                            "training_samples": 6,
                            "training_loss": validate_training_log(Path(self.report["commands"][-1]["log"])),
                        }
                    )
                self.save()
        if extractor is None:
            import torch

            function, metric = FUNCTIONS[0], METRICS[0]
            path = corpus / "models" / checkpoint_filename(5, function, "ranking", metric)
            original = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
            command = next(c for c in self.report["commands"] if c["label"] == f"{name}_train_f{function}_{metric}")
            self.command(f"{name}_same_seed_repeat", command["argv"], "train_repeat")
            repeated = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
            require(
                original.keys() == repeated.keys()
                and all(torch.equal(original[key], repeated[key]) for key in original),
                "Same-seed checkpoint weights are not reproducible",
            )
            audit = next(
                a
                for a in evidence["training"]
                if a["held_out_function_id"] == function and a["ranking_metric"] == metric
            )
            audit["sha256"] = file_hash(path)
            loss = validate_training_log(Path(self.report["commands"][-1]["log"]))
            require(loss == audit["training_loss"], "Same-seed training loss changed")
            evidence["same_seed_repeat"] = {
                "function": function,
                "metric": metric,
                "bitwise_weights_equal": True,
                "training_loss": loss,
            }
            self.save()
        for metric in METRICS:
            evaluation = f"e00_{name}_{metric}"
            for function in FUNCTIONS:
                extra = [
                    "--ranking_metric",
                    metric,
                    "--max_generations",
                    "40",
                    "--max_true_evals",
                    "200",
                    "--warmup_true_evals",
                    str(self.warmup_true_evals),
                ]
                if extractor is None:
                    filename = checkpoint_filename(5, function, "ranking", metric)
                    destination = self.output / "artifacts" / evaluation / "models" / filename
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(corpus / "models" / filename, destination)
                else:
                    extra += ["--context_experiment", experiment, "--context_size", "1000", "--tabpfn_estimators", "2"]
                self.cli(f"{name}_eval_f{function}_{metric}", evaluation, function, extra, extractor)
                run = run_directory(self.output / "artifacts" / evaluation, function)
                audit = validate_evaluation(
                    run,
                    function,
                    metric,
                    foundation=extractor is not None,
                    warmup_true_evals=self.warmup_true_evals,
                )
                audit["warmup_prefix"] = validate_warmup_prefix(
                    run,
                    run_directory(self.output / "artifacts/e00_warmup_reference", function),
                    max(self.warmup_true_evals, 100 if extractor else 0),
                )
                info = self.output / "exdata" / f"{evaluation}_bbob_dim5_f{function}" / f"bbobexp_f{function}.info"
                require(info_ids(info) == [1], f"COCO instance mismatch: {info}")
                audit["coco_info"] = str(info)
                evidence["evaluations"].append(audit)
                self.save()
        evidence["status"] = "passed"
        self.save()

    def warmup_references(self) -> None:
        # Collection fits every surrogate before tell(). In particular sklearn
        # SVR consumes NumPy's global RNG, also used by pycma. A separate run
        # without predictions is the independent pure-CMA-ES reference.
        required = max(100, self.warmup_true_evals)
        for function in FUNCTIONS:
            self.cli(
                f"warmup_reference_f{function}",
                "e00_warmup_reference",
                function,
                [
                    "--fixed_surrogate",
                    PORTFOLIO[0],
                    "--evolution_control",
                    "all",
                    "--warmup_true_evals",
                    str(required),
                    "--max_generations",
                    str(required // 10),
                    "--max_true_evals",
                    str(required),
                ],
                stage="warmup_reference",
            )
            run = run_directory(self.output / "artifacts/e00_warmup_reference", function)
            (summary,) = read_jsonl(run / "run_summary.jsonl")
            require(summary["true_evaluations"] == required, "Incomplete pure-CMA-ES reference")
            require(
                all(log["surrogate_name"] is None and log["num_true_evals"] == 10 for log in summary["logs"]),
                "Reference queried a surrogate or used a partial population",
            )
            self.report["warmup_references"][str(function)] = {
                "run_directory": str(run),
                "true_evaluations": required,
                "summary_sha256": file_hash(run / "run_summary.jsonl"),
            }
            self.save()

    def run(self) -> int:
        try:
            tests = [
                "test_ranking.py",
                "test_landscape_chronology.py",
                "test_tabpfn_selector.py",
                "test_baseline_decision_models.py",
                "test_shared_warmup.py",
            ]
            self.command(
                "contracts",
                [sys.executable, "-m", "pytest", "-q", *[str(REPO_ROOT / "tests" / name) for name in tests]],
                "contracts",
            )
            self.warmup_references()
            self.family()
            if (
                self.warmup_true_evals == 100
                and self.report["families"].get("custom_pfn", {}).get("status") == "passed"
            ):
                self.report["shared_warmup"] = {
                    "status": "passed",
                    "evidence": "Policy-prefix contracts and six custom-PFN/pure-CMA-ES prefix audits",
                    "foundation_runtime": "Feature-path contracts passed; real foundation checks remain pending",
                }
                self.report["pending_gates"] = [
                    g for g in self.report["pending_gates"] if not g.startswith("Common 100-")
                ]
            foundation = self.report["foundation"]
            if foundation["requested"] and not foundation["preflight_blockers"]:
                for extractor in EXTRACTORS:
                    self.family(extractor)
                foundation["status"] = "passed"
            else:
                foundation["status"] = "blocked" if foundation["preflight_blockers"] else "not_requested"
            self.report["status"] = "partial"
            self.report["requested_paths_status"] = (
                "blocked" if foundation["requested"] and foundation["status"] != "passed" else "passed"
            )
            return 2 if self.report["requested_paths_status"] == "blocked" else 0
        except (Exception, KeyboardInterrupt) as exc:
            self.report.update(status="failed", requested_paths_status="failed", error=f"{type(exc).__name__}: {exc}")
            for family in self.report["families"].values():
                if family["status"] == "running":
                    family["status"] = "failed"
            return 1
        finally:
            self.report["finished_at_utc"] = now()
            self.report["total_output_bytes"] = sum(p.stat().st_size for p in self.output.rglob("*") if p.is_file())
            self.save()
            print(f"[E00] {self.report['status']}; report: {self.output / 'report.json'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--_measure":
        return measured_worker(Path(argv[1]), argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/e00" / uuid.uuid4().hex[:12])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timeout", type=float, default=600, help="Timeout in seconds for each subprocess.")
    parser.add_argument("--include-foundation", action="store_true", help="Also exercise all three real extractors.")
    parser.add_argument(
        "--warmup-true-evals",
        type=int,
        default=100,
        help="Shared online initialization; zero repeats the old pilot protocol.",
    )
    parser.add_argument("--landscape-project-dir", type=Path, default=REPO_ROOT / "landscape_analysis")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.warmup_true_evals not in range(0, 200, 10):
        parser.error("--warmup-true-evals must be a multiple of ten from zero through 190")
    try:
        pilot = Pilot(
            args.output_dir,
            args.device,
            args.timeout,
            args.landscape_project_dir,
            args.include_foundation,
            args.warmup_true_evals,
        )
    except FileExistsError:
        parser.error("--output-dir already exists; choose a fresh directory to prevent appended or mixed runs")
    return pilot.run()


if __name__ == "__main__":
    raise SystemExit(main())
