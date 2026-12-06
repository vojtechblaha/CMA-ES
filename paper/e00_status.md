# E00 pilot status

**Custom-PFN plumbing is validated; E00 remains partial.** Real foundation paths and the additional protocol controls have not passed their launch gates.

## Verified CPU run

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

- Prepare the external `landscape_analysis` source tree and documented Python 3.11 foundation runtime. Current preflight reports sixteen missing-package/version/source mismatches, including absent pflacco and TabPFN 8.0.3 versus the tested 9.2.0. Actual V3 weights and all three extractors remain unexercised.
- Implement the common 100-true-evaluation warm-up for every compared policy. The custom pilot currently has no additional warm-up; feature-based code has its own 100-point warm-up.
- Implement and verify the matched five-surrogate improvement controls and I_MSE on identical states.
- Exercise full-study context coverage and the representative f1/f8/f12/f15/f21 resource sample before freezing the study protocol or estimating the full matrix.

The next implementation task is `furdav/shared-warmup`. Foundation-specific preparation belongs on `furdav/tabpfn-pilot`; matched target controls belong on `furdav/matched-improvement-controls`. See the [experiment plan](experiments.md#e00-correctness-and-cost-pilot) for the complete gate definition.
