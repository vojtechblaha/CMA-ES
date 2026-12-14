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
dependency caches stay in scratch. The live scheduler and Linux CUDA runtime
still need verification on the first allocated node.
