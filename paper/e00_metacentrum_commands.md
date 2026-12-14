# MetaCentrum commands for the real 1,000-row V3 pilot

The existing `generate_datasets.sh`, `final_train_pfn.sh`, and
`eval_pfn_v2.sh` target the older runtime and larger budgets. This pilot
uses the same experiment entry point with a pinned Python 3.11/CUDA runtime.
It collects 60 generations on one instance of each BBOB function and runs
one post-warm-up decision on each of the 24 held-out functions. Attention
trains a short separate head for each fold. All three extractors use Kendall
for this pilot. The local f1/f8 correctness run already covered all metrics.

Run this in Windows PowerShell from the CMA-ES repository. The weights stay
in a private folder on your own MetaCentrum account. Upload only if your
Prior Labs license permits using this checkpoint there.

```powershell
$server = 'furdav@skirit.metacentrum.cz'
$remoteHome = '/storage/brno2/home/furdav'
$weight = Join-Path $env:APPDATA 'tabpfn/tabpfn-v3-regressor-v3_default.ckpt'
$sha = '311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301'
if ((Get-FileHash -LiteralPath $weight -Algorithm SHA256).Hash -ne $sha) {
    throw 'The local checkpoint differs from the verified V3 checkpoint.'
}
ssh $server "install -d -m 700 $remoteHome/.cache/cmaes-v3-models $remoteHome/CMA-ES/cluster_jobs"
if ($LASTEXITCODE) { throw 'Could not prepare remote directories.' }
scp $weight "${server}:$remoteHome/.cache/cmaes-v3-models/"
if ($LASTEXITCODE) { throw 'Checkpoint upload failed.' }
scp scripts/remote/pbs/jobs/run_v3_context_pilot.sh "${server}:$remoteHome/CMA-ES/cluster_jobs/"
if ($LASTEXITCODE) { throw 'Job script upload failed.' }
ssh $server "chmod 600 $remoteHome/.cache/cmaes-v3-models/tabpfn-v3-regressor-v3_default.ckpt"
```

In your MetaCentrum login shell, submit ELA first.

```bash
cd /storage/brno2/home/furdav/CMA-ES
ela_job=$(qsub -v EXTRACTOR=ela cluster_jobs/run_v3_context_pilot.sh) &&
  printf 'ELA job: %s\n' "$ela_job"
qstat -u "$USER"
```

Each attempt has a separate persistent directory. Inspect it using the
returned job ID. A successful job writes `exit_code=0`, `stage=completed`,
and 24 lines in `context_checks.jsonl`; each line confirms exactly 1,000
real neighbors and the correct held-out exclusion.

```bash
base=/storage/brno2/home/furdav/CMA-ES/results/cluster_pilots/v3_context1000
ls -td "$base"/ela_"$ela_job".*
tail -n 25 "$base"/ela_"$ela_job".*/job.log
cat "$base"/ela_"$ela_job".*/status.txt
wc -l "$base"/ela_"$ela_job".*/context_checks.jsonl
```

After ELA passes, submit the other two extractors from the same directory.

```bash
qsub -v EXTRACTOR=deepela_medium_50d_r10 cluster_jobs/run_v3_context_pilot.sh
qsub -v EXTRACTOR=tabpfn_attention cluster_jobs/run_v3_context_pilot.sh
```

The wrapper saves commands, logs, outputs, installed package versions, and
partial results directly under the persistent experiment directory. It uses
the cached V3 weights and does not receive a token. The live scheduler and
Linux CUDA runtime still need verification on the first allocated node.
