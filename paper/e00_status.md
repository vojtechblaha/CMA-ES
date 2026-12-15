# E00 pilot status

**The f1/f8 correctness pilot and the 24-fold real-context cluster pilot passed.** The cluster pilot used one Kendall decision per fold for each of the three extractors, with exactly 1,000 distinct real held-out neighbors per decision. Precomputed banks passed local parity checks and the 24-fold MetaCentrum replay for all three extractors and metrics. The production corpus remains. See the [cluster audit](e00_metacentrum_commands.md#verified-metacentrum-results) and the [five-function resource check](e00_resource_check.md).

The completed f1/f8 foundation report is
`results/e00/foundation_f1_f8_c9f66e7f/report.json`. All 18 V3 evaluations
and six custom-PFN evaluations passed on CPU at D=5. Each used a shared
100-evaluation warm-up and 20 top-50% decisions, for 200 true evaluations.
Every V3 decision used 10 records from the other function. Both attention
heads passed held-out checks. The job took 39.6 minutes.

## Earlier landscape source and local extractor probe

On 6 December 2026, upstream main at `888f4064898fb9f1617872477d38aedcccaccf6b`
was merged on `furdav/foundation-extractor-pilot`. The source dependency is present.
A separate local environment at `tmp/foundation-venv` uses Python 3.11.15 and the
pinned V3 requirements (TabPFN 9.2.0, torch 2.5.1, pflacco 1.2.2); dependency
preflight reports zero blockers. The existing custom-PFN environment is preserved.

The official DeepELA extension installed at pinned revision
`c0368677461f96a17536111ee947bf111e8b8425`. Its installer now supports commit
hashes, pins that revision by default, and records the installed revision.

| Check | Result |
|---|---|
| Actual ELA extraction, 100 synthetic D=5 observations | 55 of 55 features finite |
| Actual DeepELA medium-50D/R10 extraction on those observations | 24 of 24 features finite |
| Attention target helpers from published source | Imported; scale and thresholds computed |
| Existing foundation smoke commands | ELA f1 collection completed 13 generations/130 true evaluations; ELA no-op training passed; first V3 prediction stopped at license acceptance |
| Focused contracts in the new runtime | Initial 37 passed; after browser guard, all 24 E00 tests passed, including the new guard check |
| Real V3 predictions / attention tokens and training | Not passed; requires locally configured Prior Labs V3 access |

The first model request launched the library's browser login and then failed in
its Windows noninteractive input handler. No V3 result was obtained. Automated
E00 commands and the opt-in foundation test now force `TABPFN_NO_BROWSER=1` so
missing access produces a visible error without browser login. License acceptance
is a user action; no credentials belong in the repository or experiment logs.

Ignored local evidence: `tmp/foundation-extractors-20261206.json` (package versions,
feature counts and implementation fingerprints), its reproducible probe
`tmp/probe_foundation_extractors.py`, and command logs under
`tmp/foundation-smoke-20261206a/test_readme_foundation_command0/`. These are
engineering checks, not optimization-performance evidence. Resume the real-model
smoke test in a fresh output directory after access is configured, then run the
larger f1/f8 E00 foundation pilot. The prepared cluster CPU job is separate and
remains pinned to its earlier source snapshot.

## MetaCentrum CPU pilot: superseded, never run

This job was never run. Its `submission.json` records `submission_rejected`. The later GPU jobs were submitted from the user's login shell and cover the cluster checks. The original record follows.

On 6 December 2026, source commit `89f397d0cf0ca55f67e3143e76cc60f04f9e9cf1`
was staged as a clean isolated clone under the remote project's
`pilot_snapshots/`. The bounded job requests two CPU cores, 16 GB RAM, 10 GB
scratch, and one hour. It reruns matched controls on f1/f8 and then E01 analysis,
using a clean Python 3.10 container environment with CPU torch 2.5.1. It does not
require `landscape_analysis`, pretrained foundation weights, or a GPU.

Local validation passed 50 focused tests, Ruff, formatting, repository hooks,
and Bash syntax checks. The scheduler rejected automated submission with
authentication error 15010; no job ID was issued and no cluster result exists.
Ticket troubleshooting remains deferred. The prepared manual submission command
for the user's existing server terminal is:

```bash
python3 /storage/brno2/home/furdav/CMA-ES/results/cluster_pilots/cpu_89f397d_20261206/submit.py
```

The helper records the scheduler response in the adjacent `submission.json` and
refuses duplicate submission after acceptance. Runtime logs and reports go to
that same persistent directory. Inspect `job_status.json`, `matched/report.json`,
and `e01/report.json` after execution; report presence alone does not establish
success. Existing remote research data is preserved. Implementation and review:
[PR #10](https://github.com/vojtechblaha/CMA-ES/pull/10).

## Matched improvement controls

```bash
python scripts/local/run_matched_controls_pilot.py --output-dir results/e00/matched_controls_verified
```

The requested matched paths passed; the report remains partial because this is an E00 implementation check, not E04 or the full study. Local evidence is in `results/e00/matched_controls_verified/report.json`.

| Check | Observed result |
|---|---|
| Joint collection | f1/f8, D=5, instance 1, seed 42, population ten; 20 records and 200 true trajectory evaluations per function |
| Offline labeling | 950 additional true calls per function: 19 eligible states × five actions × ten look-ahead points; current-population truth is reused |
| Unchanged states | All twenty joint f1 records match the ranking-only reference's candidates, history, truth, ranks, predictions, and optimizer states |
| Matched folds | Every formulation uses the same 19 eligible states from the other function; the held-out function is excluded |
| Training | Ten one-batch checkpoints: two folds × (three ranking criteria, I_BCE, I_MSE); losses finite |
| Online evaluation | Ten runs, each 30 generations and exactly 200 true evaluations, including 100 initialization evaluations and 20 five-evaluation decisions |
| Decision rules | Ranking and I_MSE choose minimum predicted loss; I_BCE retains the legacy tie rule; no auxiliary labels are computed online |
| Prefix audits | Every online initialization matches its independent pure-CMA-ES reference |
| Label variation | Nonzero utility occurs in 18 f1 and 17 f8 records; utilities differ between actions in 17 records per function |

Runtime contracts check exact collection/feature-window equality with and without auxiliary labels, common look-ahead draws, finite target construction, held-out state identities, distinct checkpoints, and preservation of the legacy seven-bundle default. Additional tests independently reproduce the utility formula and prove NumPy RNG restoration even when a label objective raises.

This attempt took 304.02 seconds including contracts, references, collection, and training. Maximum executing-worker RSS outside contracts was 391.9 MiB; output was 160.26 MiB. Online runs consume 2,000 true evaluations in total; auxiliary collection labeling adds 1,900, separately from trajectory and reference evaluations. A collection COCO observer sees auxiliary calls too and is not an online optimization benchmark. These small-run measurements do not estimate the full matrix.

## Shared initialization: current verified CPU run

```bash
python scripts/local/run_e00_pilot.py --output-dir results/e00/shared_warmup_verified --include-foundation
```

The local report is `results/e00/shared_warmup_verified/report.json`. Every recorded source hash matches the verified implementation. The shared-warm-up gate passed; requested foundation paths remain blocked by preflight, so the overall report is still partial.

| Check | Observed result |
|---|---|
| Shared initialization | Two independent pure-CMA-ES references, f1/f8, D=5, instance 1, seed 42, population 10; 100 true evaluations each |
| Six custom-PFN evaluations | Two functions × three ranking metrics; 30 generations and exactly 200 true evaluations per run |
| Prefix audits | All ten initialization updates match the corresponding reference's optimizer state and incumbent in all six runs |
| Selection checks | 20 decisions per run, 120 total; exact minimum predicted loss selected and five true evaluations consumed per decision |
| Runtime policy contracts | Exact first 100 objective inputs match an independent ask/tell reference for PFN, all five fixed choices, uniform random, round robin, and all-true control; no selector queries or surrogate predictions during initialization |
| Feature contracts | A test extractor receives the preceding chronological 100 points; both the feature and configured warm-up requirements must be satisfied; actual foundation extractors remain untested |
| Budget boundaries | Caps 55, 100, 103, and 105 stop at 50, 100, 100, and 105; odd populations use rounded-up top fractions; invalid warm-up sizes fail before evaluation |
| Compatibility | Zero remains the CLI default; legacy CLI smoke tests and feature chronology pass; collection labels and trajectory are unchanged by the new setting |
| Repeatability | Same-seed CPU weights remain bitwise equal, with repeated training loss 0.056285 |
| Automated checks | 56 runtime contracts, 23 E00 guard tests, and the existing ranking/legacy-improvement CLI integration test passed; lint and formatting passed |

This small attempt took 205.26 seconds including startup and contracts. Its maximum executing-worker RSS outside contract tests was 390.3 MiB, and total output was 96.26 MiB. The two reference runs add 200 true evaluations outside the six evaluation budgets. The measurement limits described below still apply; these timings do not estimate the full study.

The first warm-up attempt, retained as `results/e00/shared_warmup_cpu_pilot`, failed its prefix check against the collection trajectory. Investigation showed that the SVM surrogate's prediction call consumes NumPy's global RNG, which pycma also uses. Collection fits all surrogates, while initialization deliberately makes no predictions, so collection is not an independent pure-CMA-ES reference. The launcher now produces separate reference runs and checks against them. The existing collection protocol and older evidence are preserved.

## Earlier CPU run without additional custom-PFN warm-up

Run on 5 December 2026 with Python 3.10.11 and PyTorch 2.11.0 on CPU:

```bash
python scripts/local/run_e00_pilot.py --output-dir results/e00/seeded_cpu_pilot --include-foundation
```

The local, Git-ignored evidence is in `results/e00/seeded_cpu_pilot/report.json`, with exact commands, resource sidecars, logs, source/artifact hashes, and environment versions. Exit code 2 is expected for this attempt: the custom-PFN path passed, while the requested foundation paths were blocked by preflight.

| Check | Observed result |
|---|---|
| Collection | f1/f8, D=5, instance 1, seed 42, population 10; 20 records and 200 true evaluations per function |
| Held-out pools | 19 eligible records from the other function per fold; the initial empty-history record is excluded |
| Trained models | Six checkpoints: two held-out functions × three ranking metrics; one batch per model |
| Repeatability | A repeated f1/Kendall training command in a fresh process produced bitwise-equal CPU weights and the same loss |
| Online evaluation | All six runs completed 40 generations and exactly 200 true evaluations each |
| Selection checks | All 240 decisions selected the exact minimum predicted loss and consumed five true evaluations |
| Data checks | Candidate-aligned true/predicted ranks and preceding history validated; COCO recorded instance 1 |
| Automated checks | 35 ranking/baseline/retrieval/chronology contracts, 19 E00-specific tests, and the existing ranking/legacy-improvement CLI integration test passed |
| Lint and formatting | Passed |

## Measured cost of this small run

| Quantity | Measurement |
|---|---:|
| Whole pilot wall time, including contracts and startup | 243.51 seconds |
| Collection subprocesses | 57.55 seconds |
| Six training subprocesses | 71.25 seconds |
| Repeated training subprocess | 11.14 seconds |
| Six evaluation subprocesses | 74.67 seconds |
| Maximum executing-worker peak RSS, excluding contract tests | 389.9 MiB |
| Total local output | 96.56 MiB |
| Collection JSONL size | 315,700 bytes for f1; 317,841 bytes for f8 |

Wall times include interpreter/module startup. Peak RSS is measured inside the executing interpreter, not the Windows virtual-environment redirector; it excludes the coordinator and separate descendant processes. VRAM and per-generation latency are not measured. These one-batch, two-function timings and short-history record sizes do not estimate the full training corpus or foundation-model study.

## Reproducibility defect found and fixed

The first two attempts collected identical datasets but produced different trained checkpoints despite the same configured seed. The trainer seeded streaming shuffle but left PyTorch model initialization and dropout unseeded. It now seeds the PyTorch RNG from the training configuration and stores `training_seed` in new checkpoints.

A regression test failed before the fix and passed afterward: equal training seeds reproduce weights despite different ambient RNG states, while changing the training seed changes weights. The verified pilot additionally checks a fresh-process repeat. Earlier local reports are retained and explicitly marked as superseded; their unseeded training results are not the verified evidence above. Existing saved models are not retrained or modified.

## Remaining E00 gates

- The [reusable bank cluster replay](e00_metacentrum_commands.md#reusable-bank-pilot) passed on 15 December 2026. Next, prepare the production corpus and its banks. Use the resource check to size the first batch.
