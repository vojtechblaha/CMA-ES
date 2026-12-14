# E00 five-function resource check

The resource sample uses BBOB f1, f8, f12, f15, and f21 at D=5, instance 1,
seed 42, population 10. For each extractor, each function contributes 20
collection states and is then evaluated using contexts from the four other
functions. The online runs use Kendall, 100 shared true evaluations, and three
top-50% decisions. The previous f1/f8 pilot verified all three ranking metrics.

The five-function runs request 1,000 neighbors and use all 40 eligible real
records in each fold. A separate capacity probe uses 1,000 synthetic rows at
each extractor's width (24, 55, 64), two V3 estimators, and five fit/predict
calls per decision. The first call loads model weights. Record that separately
from the two following decisions. Report PyTorch allocated and reserved
memory separately from process RAM.

## Measured results

The CPU representative run passed 45 commands in 24.8 minutes, including
20 collections, five pure-CMA-ES references, five attention folds, and 15
real online evaluations. Each of the 15 matched its warm-up reference,
used 40 eligible contexts and spent 115 true evaluations. Each matched raw
collection logged 950 auxiliary objective calls. The representative run
saved 40.0 MiB of outputs, and peak evaluation worker RAM was 1.59 GiB.

| Extractor width | Warm decision on single-thread CPU, seconds | Warm decision on RTX 3050, seconds | Peak CUDA reserved, GiB |
|---|---:|---:|---:|
| DeepELA, 24 | 71.29 | 2.76 | 0.78 |
| ELA, 55 | 112.48 | 3.17 | 1.20 |
| Attention, 64 | 116.72 | 3.18 | 1.35 |

These are synthetic 1,000-row model probes. The real f21 ELA CUDA replay
passed three decisions using the saved 40-row real bank. It took 32.6 seconds
including startup and warm-up, and reserved 0.47 GiB of VRAM. Separate f21
DeepELA extraction and attention token extraction also passed on CUDA.
PyTorch reserved memory measures its allocator, excluding driver overhead.
The experiments ran on a single workstation with some overlapping stages.

At the planned evaluation count, the measured warm model inference alone
projects to about **492 GPU-hours** on the tested RTX 3050 or **16,200
single-thread CPU-hours**. Cluster GPU speed, context retrieval, extraction,
training, I/O, and queueing require separate measurements. A synthetic
455,400-row, 64-feature bank retrieved 1,000 records in 0.43 seconds median.
Timing the five ranking labels on real sample states projects to 22–49
minutes of CPU time to rebuild a full fold bank, before corpus parsing.
Precompute labels and reuse fold banks before the evaluation matrix.

The current output layout projects to about **389 GB** for four collection
copies, compressed attention tokens, 24 encoded banks, and context ID and
distance logs, including their copy in run summaries. This estimate uses
sampled record sizes and the 512-point logged history cap. Allow at least
500 GB persistent storage for the current layout, with headroom for the
rest of the benchmark, retries, and archival copies. Validate the estimate
on a longer cluster run before committing to the production layout.

Saved local evidence is under
`results/e00/resource_f1_f8_f12_f15_f21_20261214/`. It contains the raw
trajectories, contexts, per-run logs, checkpoints, package and source
metadata, CUDA probes, model checkpoint identity, and
`resource_summary.json`. The source of the executed resource runner is
preserved with those artifacts and its SHA-256 matches the report.

## What the 24-function run needs

1. **Real context coverage.** Collect a first corpus over all 24 functions,
   one instance each, with 60 generations per trajectory. Each function
   contributes 50 states after the 100-point history requirement, so a held-out
   fold can retrieve up to 1,150 eligible records. Verify that every extractor
   fold has at least 1,000 usable records after validation, fit all 24 attention
   heads on the other functions, and verify one real V3 run logs exactly 1,000
   distinct neighbors for every decision. Validate the 10D future label horizon
   separately for attention-head training.
2. **Pinned cluster runtime.** Use Python 3.11, the tested V3 package and
   checkpoint, and a CUDA build of PyTorch. Cache the licensed checkpoint in a
   location compute nodes can read and record its digest. Verify all three
   extractors and the attention checkpoint on the target node. Run the first
   GPU job with one GPU, two to four CPU cores, 16–32 GiB of RAM, and scratch
   for that job's input shard and output. Choose the production wall time and
   concurrency after measuring the real-context job on MetaCentrum.
3. **Versioned inputs.** Collect once by function and instance, with true
   objective/ranking labels, chronological observations, and matched
   counterfactual labels. Store tokens once. Write compact, reusable
   feature/label banks with stable record IDs and fold checkpoints. The
   current context bank reads JSONL and rebuilds distances and ranking labels;
   benchmark or replace repeated parsing of long histories before launching
   thousands of evaluations. Store fold scaling and imputation based solely
   on eligible functions and preserve retrieval tie handling.
4. **Staged execution.** Keep collection, attention training, context
   validation, and online evaluation as separate resumable jobs. The planned
   production collection is 24 functions × 20 instances with up to 1,000
   generations each. The TabPFN evaluation block is 24 functions × 15
   instances × 3 extractors × 3 ranking metrics, or 3,240 online runs. At the
   full evaluation budget that is 583,200 selector decisions. The other
   methods bring the planned paper matrix to 11,160 online runs.
5. **Retained evidence.** Give every attempt a fresh output directory and keep
   raw trajectories, per-run results, model checksums, context audits, runtime
   metadata, logs, partial failures, and retry records. Keep derived tables
   linked to the exact input manifest. Write the persistent outputs before
   scratch cleanup and verify the submitted manifest against reports before
   computing paper summaries.
