# MetaCentrum commands for the real 1,000-row V3 pilot

The existing `generate_datasets.sh`, `final_train_pfn.sh`, and
`eval_pfn_v2.sh` target the older runtime and larger budgets. This pilot
uses the same experiment entry point with a pinned Python 3.11/CUDA runtime.
It collects 60 generations on one instance of each BBOB function and runs
one post-warm-up decision on each of the 24 held-out functions. Attention
trains a short separate head for each fold. All three extractors use Kendall
for this pilot. The local f1/f8 correctness run already covered all metrics.

From the local CMA-ES repository, copy the two scripts. The job downloads V3
weights directly to compute-node scratch and verifies the checkpoint hash.
It reads the pinned commit from the existing MetaCentrum clone when available
and fetches that commit from GitHub otherwise. Both paths stage source in
scratch and keep the existing checkout and its results intact.

```powershell
scp scripts/remote/pbs/jobs/setup_v3_access.sh scripts/remote/pbs/jobs/run_v3_context_pilot.sh furdav@skirit.metacentrum.cz:
ssh furdav@skirit.metacentrum.cz
```

In your MetaCentrum login shell, run the setup script once. Paste your token
at the hidden prompt. Then submit ELA.

```bash
bash ~/setup_v3_access.sh
qsub ~/run_v3_context_pilot.sh
qstat -u "$USER"
```

Each attempt has a separate persistent directory. Inspect it using the
returned job ID. A successful job writes `exit_code=0`, `stage=completed`,
and 24 lines in `context_checks.jsonl`; each line confirms exactly 1,000
real neighbors and the correct held-out exclusion.

```bash
cd /storage/brno2/home/furdav/CMA-ES/results/cluster_pilots/v3_context1000
ls -td ela_*
```

Open the directory matching your job ID to read its logs and status. After
ELA passes, submit the other two extractors.

```bash
qsub -v EXTRACTOR=deepela_medium_50d_r10 ~/run_v3_context_pilot.sh
qsub -v EXTRACTOR=tabpfn_attention ~/run_v3_context_pilot.sh
```

The wrapper saves commands, logs, outputs, installed package versions, and
partial results directly under the persistent experiment directory. The private
token is read only during V3 download and CUDA preflight. The weights and
dependency caches stay in scratch.

## Verified MetaCentrum results

MetaCentrum job `26519930.pbs-m1.metacentrum.cz` completed with exit code 0
on an NVIDIA L40 with Python 3.11.18 and PyTorch 2.5.1+cu121. The V3
checkpoint hash check passed. The reported `context_checks.jsonl` contains
24 lines, one for each successful held-out fold using exactly 1,000 distinct
real neighbors. The persistent output directory is
`/storage/brno2/home/furdav/CMA-ES/results/cluster_pilots/v3_context1000/ela_26519930.pbs-m1.metacentrum.cz.oPGF6r`.
This verifies the ELA path on MetaCentrum at the pilot budget of one
Kendall decision per fold.

DeepELA job `26520473.pbs-m1.metacentrum.cz` and attention job
`26520474.pbs-m1.metacentrum.cz` also completed with exit code 0. Their
persistent directories are `deepela_medium_50d_r10_26520473.pbs-m1.metacentrum.cz.NCVerN`
and `tabpfn_attention_26520474.pbs-m1.metacentrum.cz.Q6Nz0U` under the same root.
The audit verified functions 1–24, exactly 1,000 neighbors, and 105 true
evaluations per fold for all three jobs. A local copy of the compact audit is
`results/e00/metacentrum_v3_context1000/context_checks.json`.

## Reusable bank pilot

Local validation matched feature schemas, imputation, scaling, labels, source
row identities, distances, and neighbor order in 45 five-function checks
across the three extractors and metrics. The evaluation CLI also replayed
three real f21 V3 decisions per extractor with matching neighbors, scores,
and selections. A separate local comparison used the saved cluster f21
inputs. For each extractor and metric it selected the same 1,000 neighbors
from the original pool of 1,092. This small pool loaded in 8–26 ms from
the built bank versus 3.6–9.6 s from raw JSONL on the local workstation.
These are bank-loading times. The bank still calculates fold-specific
imputation and scaling after excluding the held-out function.

The reports, banks, raw inputs, replay logs, and the earlier failed attempts
are kept under `results/e00/precomputed_context_pilot_20261215*`.

The next PBS jobs read the completed pilot collections and the saved attention
heads. They build reusable banks with all three sets of ranking labels, compare
the raw and precomputed loaders for each fold and metric, then replay one
Kendall decision per fold with exactly 1,000 real neighbors. Each attempt saves
its banks, source patch, timings, logs, and outputs in a fresh directory.

The first submissions, jobs `26522136`, `26522138`, and `26522140`,
all exited with code 1 at `bank_source_patch`. Their compute nodes mapped
`$HOME` to a different storage volume from the login node. The wrapper now
reads the patch from the explicit Brno2 project path. The earlier attempts
remain in the persistent results directory.

The corrected retry launcher and patch have been staged and verified in
`/storage/brno2/home/furdav/CMA-ES/cluster_jobs`. To stage them again from
the local CMA-ES terminal, use:

```powershell
scp scripts/remote/pbs/jobs/run_v3_context_pilot.sh furdav@skirit.metacentrum.cz:/storage/brno2/home/furdav/CMA-ES/cluster_jobs/run_v3_bank_retry.sh
scp results/e00/precomputed_context_pilot_20261215_retry1/cmaes-context-bank.patch furdav@skirit.metacentrum.cz:/storage/brno2/home/furdav/CMA-ES/cluster_jobs/
```

In the MetaCentrum terminal, using the existing V3 token setup:

```bash
cd ~/CMA-ES/cluster_jobs
qsub -v BANK_PILOT=1 run_v3_bank_retry.sh
qsub -v BANK_PILOT=1,EXTRACTOR=deepela_medium_50d_r10 run_v3_bank_retry.sh
qsub -v BANK_PILOT=1,EXTRACTOR=tabpfn_attention run_v3_bank_retry.sh
```

Results are under `~/CMA-ES/results/cluster_pilots/v3_precomputed1000`.
Each pilot passes with `exit_code=0`, `stage=completed`, a passing
`precomputed/build_report.json`, and 24 lines in `context_checks.jsonl`.
The jobs apply the uploaded patch to the pinned scratch source. The MetaCentrum
checkout does not need a pull.

| Extractor | Retry PBS job ID |
|---|---|
| ELA | `26524617.pbs-m1.metacentrum.cz` |
| DeepELA | `26524619.pbs-m1.metacentrum.cz` |
| Attention | `26524620.pbs-m1.metacentrum.cz` |

All three retries completed with `exit_code=0` and `stage=completed`.
ELA ran on an NVIDIA L40, DeepELA on an RTX A4000, and attention on a
Quadro RTX 5000. Each build report passed, with 72 raw-versus-bank parity checks
covering 24 folds × three metrics. Each `context_checks.jsonl` has 24 rows
for folds 1–24, each with exactly 1,000 distinct neighbors from other
functions and 105 true evaluations. The pools had 1,092–1,136 eligible rows.
Median fold loading took 10–14 ms from the bank versus 2.1–3.3 s from raw
JSONL. All jobs used source commit `3c2209aa`, the patch with SHA-256
`5ea70ec0…`, identical to the local copy, and the same V3 checkpoint. The
compact audit is
`results/e00/metacentrum_precomputed_context_retries/audit.json`.

For a future corpus, run the builder in the pinned experiment environment:

```bash
python scripts/local/build_context_banks.py SOURCE_BANK NEW_OUTPUT_DIR
python scripts/local/build_context_banks.py ATTENTION_SOURCE_BANK NEW_ATTENTION_OUTPUT_DIR --attention
```

Keep the original context experiment for the feature protocol and attention
checkpoint. Add `--precomputed_context_root NEW_OUTPUT_DIR` to an evaluation
command to select its built bank. The attention builder organizes banks by
checkpoint digest, and the evaluation resolves the matching fold automatically.
