# Research scripts

Run commands from the repository root with the project environment activated. Data paths remain relative to that root.

| Location | Purpose |
|---|---|
| `local/` | Result analysis, COCO instance verification, and paper figures |
| `local/oracle/` | Held-out PFN oracle-agreement evaluation and summaries |
| `remote/` | Cluster analysis wrappers |
| `remote/pbs/jobs/` | Dataset generation, training, and evaluation job arrays |
| `remote/pbs/jobs/eval_fixed_models/` | Original seven fixed-policy baselines |
| `windows/` | Existing batch launchers for COCO graphs, tables, and TabPFN surrogate experiments |

The main three-stage Windows pipeline remains at `pipelines.bat` in the repository root. The root modules `coco_eval_graph.py` and `coco_eval_table.py` remain in place because analysis scripts import or invoke them.

## E00 pilot

Run the small custom-PFN pilot with a fresh output directory:

```bash
python scripts/local/run_e00_pilot.py --output-dir results/e00/my_first_pilot
```

The launcher exercises BBOB f1 and f8 in dimension 5, instance 1, seed 42, population 10. It collects twenty generations/200 true evaluations per function, trains one batch per held-out function and ranking metric, and evaluates all six checkpoints with a 200-true-evaluation budget and a forty-generation cap. By default the first 100 evaluations are shared all-true initialization, followed by twenty top-50% decisions: thirty generations total. Every initialization update is compared against a separate pure-CMA-ES reference's optimizer state and incumbent. Those two reference runs each consume at least 100 additional true evaluations, separately recorded in the report. Collection fits surrogates and can consume the optimizer's ambient random stream, so it is not the reference for this equality check. Runtime contracts separately compare the exact first 100 objective inputs across policies and check feature chronology and budget boundaries. `--warmup-true-evals 0` repeats the earlier pilot's initialization; other multiples of ten below 200 are accepted but do not clear the common-100 gate. It repeats one training command in a fresh process and checks equal weights and loss for the same seed. CPU repeatability is exercised; cross-hardware or CUDA bitwise identity is not assumed. All three metrics reuse the same collection records. Evaluation experiment names are metric-specific, so their append-only logs cannot mix.

The output directory must not already exist. It contains `report.json`, exact commands and combined stdout/stderr logs under `logs/`, datasets/checkpoints/evaluation logs under `artifacts/`, and isolated COCO observer data under `exdata/`. The report records environment versions, source and artifact hashes, held-out training-pool audits, finite training losses, rank/history/selection/budget checks, wall times, and native process peak RSS on Windows/Linux. A worker wrapper measures memory inside the interpreter executing the command, avoiding Windows virtual-environment launcher PIDs; its resource sidecars and actual argv are also saved. Peak RSS covers that interpreter, not an entire process tree; VRAM and per-generation latency are not measured here. Timed-out commands terminate their process group/tree and have no completed memory measurement.

To also exercise the three real feature extractors in the documented foundation environment:

```bash
python scripts/local/run_e00_pilot.py --output-dir results/e00/foundation_pilot --include-foundation --landscape-project-dir landscape_analysis
```

Foundation preflight checks Python 3.11, the versions in `requirements-tabpfn-v3.txt`, pflacco 1.2.2, and the external landscape source tree. Weights are verified by actual fit/predict, not by preflight. No packages or weights are installed by the launcher. Each attention head is trained once per fold and reused across metrics. Small banks use fewer than 1,000 neighbors and report the actual count.

Exit code 0 means the requested pilot paths passed; 1 means execution or artifact validation failed; 2 means foundation paths were requested but their prerequisites blocked them. Every completed attempt produces a report, including failed commands. The common initialization gate clears after the policy contracts and all six custom-PFN prefix audits pass with warm-up 100. Real foundation execution remains a separate gate. The overall status remains `partial` and `full_study_ready` remains false: matched improvement controls, full context coverage, and the representative resource sample are additional gates in the [paper experiment plan](../paper/experiments.md). Passing this plumbing pilot is not evidence of optimization quality or completion of all E00 gates.

## Matched target pilot

```bash
python scripts/local/run_matched_controls_pilot.py --output-dir results/e00/my_matched_pilot
```

This separate E00 check collects joint ranking/improvement labels on f1/f8, D=5,
instance 1, seed 42, population ten. Each function uses 200 trajectory evaluations
and 950 separately counted auxiliary look-ahead evaluations. A fresh ranking-only
f1 collection checks equality of all twenty recorded states. Ten one-batch models
cover two held-out folds × (three ranking criteria, I_BCE, I_MSE). Their eligible
state identities must match exactly. Each online run uses 100 shared initialization
evaluations followed by twenty top-50% decisions, for exactly 200 true evaluations
and no auxiliary labels. Separate experiment names prevent appended log mixing.

The report records hashes, exact commands, training losses, record identities,
accounting, and pure-CMA-ES prefix comparisons. Exit zero means this matched pilot
passed; the overall research status remains partial. It does not exercise real
TabPFN or clear full-context and representative-resource gates. Existing output
directories are refused. Raw artifacts remain ignored by Git.

## E01 portfolio opportunity

```bash
python scripts/local/analyze_portfolio_opportunity.py --corpus-root results/e00/matched_controls_verified/artifacts/e00_matched_train --output-dir eval_results/e01/pilot_verified
```

The analyzer consumes one metric-independent ranking corpus and evaluates all three
criteria. Its default minimum is 100 preceding true evaluations, matching the point
at which online selection starts; `--min-true-evals 0` includes initialization
states explicitly. `--dimension` defaults to five. Expected inputs are direct
`f*_i*_d*_s*/dataset.jsonl` children of the corpus root, with the five-action,
top-50% protocol and ten-candidate populations.

Outputs include per-function and function-group/global CSVs, an audited JSON report,
and a standalone PNG/PDF figure. State means are averaged within runs, then runs
within functions, then functions equally. Fixed actions are chosen using other
functions only. Ties use absolute tolerance 1e-12 and fractional best-action credit.
The report also records tie-aware changes between adjacent best sets. No objective
calls or selector training are performed. Source validation and a streaming digest
reject corrupt or changing data; existing output directories are refused.

The existing two-function corpus is a pilot diagnostic, not full E01 evidence.
See [E01 status](../paper/e01_status.md) for measured values and interpretation.

## First MetaCentrum CPU pilot

For the real TabPFN GPU context gate, use
[run_v3_context_pilot.sh](remote/pbs/jobs/run_v3_context_pilot.sh).
See the [upload and submission commands](../paper/e00_metacentrum_commands.md).

The first cluster job is a bounded compatibility/cost check, using
[run_cpu_pilot.sh](remote/pbs/jobs/run_cpu_pilot.sh). It requests two CPU cores,
16 GB RAM, 10 GB local scratch, and one hour; no GPU or landscape source is needed.
It runs the tested f1/f8 matched-controls pilot followed by E01 analysis. This is
not the full E02 baseline batch or the 11,160-run study.

Stage a clean, isolated Git clone containing the intended commit. Create a fresh
persistent output directory, then submit from the server with concrete paths:

```bash
qsub -v SOURCE_DIR=/absolute/snapshot,SOURCE_COMMIT=FULL_COMMIT,OUTPUT_DIR=/absolute/fresh/output,SIF_PATH=/storage/brno2/home/furdav/CMA-ES/pytorch_env.sif -o /absolute/fresh/output/stdout.log -e /absolute/fresh/output/stderr.log /absolute/snapshot/scripts/remote/pbs/jobs/run_cpu_pilot.sh
```

The job checks the pinned source commit and refuses reused outputs. It copies the
snapshot to scratch and creates a clean Python 3.10 venv inside the existing
container. The old container's torch is 2.1.2; the job installs CPU torch 2.5.1 and
[pinned pilot packages](../requirements-cpu-pilot.txt). Foundation dependencies
are intentionally absent from this custom-only runtime. Package installation,
tests, training, and evaluation run on the allocated compute node.

The host verifies the source commit and clean Git state before launching the
container. If Git is absent inside the container, provenance uses those explicit
host-verified values and records that provider in both reports. Missing or invalid
source metadata fails the job.

Persistent outputs include `matched/`, `e01/`, package freeze, source/container
identity, node CPU information, PBS stdout/stderr, and `job_status.json`. The exit
handler copies completed/partial artifacts on normal failure or termination when
possible. Exit zero plus both completed reports establishes cluster-pilot success;
inspect failed stages before any larger launch. The existing remote checkout and
research results are not updated by this job. Scratch is not deleted by the wrapper.

## Matched PFN evaluation

The matched protocol uses BBOB dimension 5, functions 1–24, instances 1–15, CMA-ES seed 42, population size 10, and a budget of 1,000 true evaluations. Submit jobs from the repository root on the cluster:

```bash
qsub scripts/remote/pbs/jobs/eval_pfn_v1_matched.sh
qsub scripts/remote/pbs/jobs/eval_round_robin_matched.sh
qsub scripts/remote/pbs/jobs/eval_uniform_random_matched.sh
```

See [the dynamic-baseline instructions](remote/pbs/jobs/DYNAMIC_BASELINES.md) for seed mapping, expected outputs, and transfers. Job scripts use MetaCentrum paths; check `PROJECT_HOME` and container paths before submission.

```bash
python scripts/local/analyze_fixed_vs_pfn.py --help
python scripts/local/analyze_dynamic_baselines.py --help
python scripts/local/surrogate_usage_distribution.py --help
python scripts/local/oracle/evaluate_pfn_oracle_agreement.py --help
python scripts/local/oracle/summarize_oracle_agreement.py --help
```

The dynamic analysis defaults to ten selector seeds. For the existing nine-seed transfer, use:

```bash
python scripts/local/analyze_dynamic_baselines.py --expected-uniform-seeds 9 --out eval_results/dynamic_baselines_v1_matched_9seeds
```

For deterministic baselines while random-selector runs are pending, point `--baseline-root` at a directory containing `round_robin/` but no `uniform_random/seed_*` directories and pass `--expected-uniform-seeds 0`.

## Paper figures

These commands consume the existing matched-analysis CSVs and write PDF/PNG figures. Use `--help` to select other inputs or output directories.

```bash
python scripts/local/plot_pfn_v1_matched_paper_figures.py
python scripts/local/plot_pfn_v1_matched_function_heatmap.py
```

## Windows launchers

```powershell
.\scripts\windows\pipeline-generate_graphs.bat
.\scripts\windows\pipeline-generate_tables.bat
.\scripts\windows\pipeline-tabpfn_cma_es.bat
```

The three batch files retain their existing experiment lists and budgets.

## Local artifacts

Keep raw runs and checkpoints in `results/`, derived reports in `eval_results/`, and presentation/workbook deliverables in `outputs/`. These directories are ignored and are not included in source-control commits. Existing local files are preserved when a generated snapshot is removed from the Git index. Store research data separately before deleting a checkout.

`coco_cache/`, temporary renders in `tmp/`, Python/test/lint caches, and root `*.tar.gz` transfer archives are also ignored. Delete a transfer archive only after checking that its extracted files are complete and identical. The optional `landscape_analysis` source tree and foundation-model weights are required for the foundation experiments described in the main README.
