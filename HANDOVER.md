# CMA-ES research handover

Last verified **2026-12-15 (Europe/Prague)**, after the bank replay audit.
This file is the starting point for any session continuing the
ranking-based surrogate selection paper.

## Resume here

1. Read this file, then check `git status --short --branch`. E00 is complete:
   the precomputed-bank cluster replay passed for all three extractors on
   15 December 2026.
2. Prepare the versioned production corpus and run manifests, size the
   resources, then run E01 on the complete corpus. The steps are under
   "Production sequence" below. Keep the 11,160-run launch separate.
3. If a job fails, inspect `status.txt`, `job.log`, and the last stage log.
   Keep the first attempt, fix the specific failure, and link any retry to
   the original job ID.

## Workspace and research goal

- Local workspace: `C:\Users\SpaceDimension\PycharmProjects\CMA-ES`.
- Current local branch: `furdav/precomputed-context-banks`. Relevant commits:
  `503e41a` (precomputed banks), `c696d3b` (shared MetaCentrum patch path),
  and `820dc6f` (updated experiment plan and paper outline). Check the branch
  and working tree afresh when resuming. New branches start with `furdav/`.
- The paper compares predicting a surrogate's rank accuracy with predicting
  objective improvement. Use the same five-surrogate portfolio, 100 true
  evaluations of shared CMA-ES initialization, and top-50% evolution control
  with population ten. Compare Kendall, weighted Kendall, and NDCG. Include
  custom PFN and pretrained TabPFN V3 via ELA, DeepELA medium-50D R10, and
  64-feature learned attention. Fit and preprocess each fold without any
  records from its held-out function.
- Authoritative method/run matrix: [experiments.md](paper/experiments.md).
  Manuscript: [outline.md](paper/outline.md). Detailed resource evidence:
  [e00_resource_check.md](paper/e00_resource_check.md).

## Verified work and saved evidence

| Work | Verified result | Evidence |
|---|---|---|
| E00 custom and matched controls | Shared warm-up, custom ranking with all three losses, and matched I_BCE/I_MSE passed the f1/f8 pilots with 200 true evaluations per online run. | [E00](paper/e00_status.md), `results/e00/matched_controls_verified/report.json` |
| E00 real V3 | All 18 f1/f8 V3 evaluations passed across three extractors and metrics. The small runs used ten eligible context rows per fold. | `results/e00/foundation_f1_f8_c9f66e7f/report.json` |
| E00 resources | f1/f8/f12/f15/f21 sample passed. RTX 3050 fit 1,000 synthetic rows at all widths, with 1.35 GiB peak PyTorch reserved VRAM. A real f21 ELA/CUDA replay passed at 40 rows. | `results/e00/resource_f1_f8_f12_f15_f21_20261214/resource_summary.json` |
| E00 real cluster context | ELA `26519930`, DeepELA `26520473`, and attention `26520474` passed. Each made one Kendall decision per held-out function, all at exactly 1,000 neighbors and 105 total true evaluations. | [Cluster audit](paper/e00_metacentrum_commands.md#verified-metacentrum-results), `results/e00/metacentrum_v3_context1000/context_checks.json` |
| Precomputed banks | 45 local fold/metric checks and nine real 1,000-context f21 checks preserved labels, feature scaling, neighbor order, and distances. Nine real local f21 V3 decisions replayed with matching predictions and choices. The saved cluster f21 inputs had 1,092 eligible rows. Local load times were 8–26 ms from built banks and 3.6–9.6 s from raw JSONL. | `results/e00/precomputed_context_pilot_20261215_retry1/` |
| Precomputed-bank cluster replay | ELA `26524617`, DeepELA `26524619`, and attention `26524620` passed (ELA on an NVIDIA L40, DeepELA on an RTX A4000, and attention on a Quadro RTX 5000). Each passed 72 raw-versus-bank parity checks (24 folds × three metrics) and 24 Kendall decisions with exactly 1,000 distinct neighbors from other functions and 105 true evaluations. Median fold loading took 10–14 ms from banks versus 2.1–3.3 s from raw JSONL. | `results/e00/metacentrum_precomputed_context_retries/audit.json` |
| E01 opportunity diagnostic | Analysis implemented and checked on 20 eligible saved f1/f8 states. The function-balanced oracle, random, and held-out fixed comparator demonstrate diagnostic headroom on those states. Full E01 awaits the production corpus. | [E01](paper/e01_status.md), `eval_results/e01/pilot_verified/` |

These are engineering checks and a small offline diagnostic. The full
optimization results, effect sizes, and paper conclusions remain open.

## MetaCentrum jobs and commands

SSH user and host: `furdav@skirit.metacentrum.cz`. Use this explicit shared
project path on compute nodes: `/storage/brno2/home/furdav/CMA-ES`. PBS may
set `$HOME` to a different storage volume than the login node.

| Extractor | Passed bank retry job on `pbs-m1.metacentrum.cz` | Persistent directory basename |
|---|---|---|
| ELA | `26524617`, passed | `ela_26524617.pbs-m1.metacentrum.cz.nBAUFA` |
| DeepELA | `26524619`, passed | `deepela_medium_50d_r10_26524619.pbs-m1.metacentrum.cz.IrK6I6` |
| Attention | `26524620`, passed | `tabpfn_attention_26524620.pbs-m1.metacentrum.cz.RiXnUP` |

The initial bank jobs `26522136`, `26522138`, and `26522140` failed at
`bank_source_patch` before building any banks. The corrected wrapper and
patch are already staged and hash-verified in the shared project's
`cluster_jobs/`. The jobs reuse the saved raw pilot corpus and attention
heads, pin source commit `3c2209aa11f8001f54b0feeb1b5d070d1f205a09` plus the
verified patch, and download the V3 checkpoint into compute-node scratch.
The existing private token setup is sufficient. Never put the token in this
file, shell command history, source, PBS variables, or experiment logs.

Read-only status commands on MetaCentrum:

```bash
qstat -t -u furdav
cd /storage/brno2/home/furdav/CMA-ES/results/cluster_pilots/v3_precomputed1000
cat *_2652461[79].*/status.txt *_26524620.*/status.txt
wc -l *_2652461[79].*/context_checks.jsonl *_26524620.*/context_checks.jsonl
```

For each completed job check `exit_code=0`, `stage=completed`, a passing
`precomputed/build_report.json`, and the 24 audit rows. Verify the fold IDs
are exactly 1–24, every `context_count` is 1,000, and every `true_evals` is
105. Confirm the build report has every fold/metric pair. Save a compact
audit locally under `results/e00/metacentrum_precomputed_context_retries/`,
keeping the complete artifacts in the existing remote result directories.
Noninteractive SSH from the workstation cannot query PBS (`qstat` fails
with error 15010), but it can read the result directories. If `qstat` is
unavailable, times out, or returns no active jobs, read the persistent
status files before declaring failure or success. The exact submit, build,
and evaluation commands are in the [runbook](paper/e00_metacentrum_commands.md).

## Production sequence

1. Freeze the corpus and run manifests. Plan noiseless BBOB f1–f24, D=5,
   population ten, CMA-ES seed 42, 20 collection instances and 15 evaluation
   instances, at most 1,000 collection generations and 1,000 true evaluations
   per online run. Keep auxiliary improvement-label evaluations separate.
2. Collect/version the shared raw states and the feature/token corpora.
   Verify trajectory identities, control, chronology, rank alignment, and
   sufficient eligible contexts in every production fold. Train the 24
   held-out attention heads and build compact banks using
   `scripts/local/build_context_banks.py`. Use `--attention` for the
   checkpoint-keyed fold banks and `--precomputed_context_root` at V3 eval.
3. Run E01 on the complete corpus, then E02 baselines and E03 custom ranking,
   E04 matched target/formulation comparisons, E05 the nine V3 cells, E06
   selection diagnostics, and E07 compute/storage analysis. Capture resource
   measurements from the start. E08–E12 are separate follow-ups.
4. Use the resource estimate for initial scheduling: 3,240 V3 online runs,
   up to 583,200 V3 decisions, and 11,160 runs in the full primary matrix.
   The measured local GPU rate projects about 492 GPU-hours for V3 inference
   alone. The older output layout projects about 389 GB, so plan at least
   500 GB of persistent space and measure the production layout before
   committing to the full batch.

## How to maintain this file

- At session start, verify live status and preserve earlier job IDs. At
  session end, update the date, last checked status, what passed or failed,
  exact artifact paths, new changes or commits, and the next concrete action.
- Save every attempt in a new directory, including failures and partial
  results. Keep exact commands, source, input and checkpoint hashes,
  environment, logs, status, raw results, and analysis. Link retries to the
  failed attempt; mark preliminary results as such. Result directories are
  Git-ignored. A session on another machine needs the branch and the relevant
  local audit artifacts or read access to the persistent cluster copy.
- Keep detailed protocol and commands in the linked paper files and runbook.
  Update the summary and job table here in place. Add a dated log entry for
  important changes and identify where the evidence lives.

### Handover log

- **2026-12-15:** Recorded the verified E00 evidence and production order.
  Checked directly on MetaCentrum that all three corrected bank retries were
  running and had created separate persistent result directories. Completion
  and parity reports had not yet been written at that check.
- **2026-12-15 (later):** Audited all three bank retries over SSH. Each has
  `exit_code=0`, `stage=completed`, a passing build report with 72 parity
  checks, and 24 audit rows. All used source `3c2209aa`, the patch identical
  to the local copy, and the same V3 checkpoint. Saved the compact audit to
  `results/e00/metacentrum_precomputed_context_retries/audit.json`. Marked
  E00 complete in the paper docs. The 6 December CPU pilot was never run
  (`submission_rejected`) and is marked as superseded.
- **2026-12-15 (later):** Added the E01 pilot values, E04 label variation,
  and E00 resource measurements to the outline and experiment plan.
  Corrected the replay hardware: only ELA ran on an L40. DeepELA ran on an
  RTX A4000 and attention on a Quadro RTX 5000, so production jobs must
  request a GPU type or group timings by hardware.
