#!/bin/bash
# Replace still-queued sizing_v1 attention (GPU) jobs with smaller requests.
# Run on the MetaCentrum login node: bash resubmit_sizing_gpu.sh
# Running or finished jobs are left alone. Old IDs stay in sizing_v1_jobs.txt;
# replacements are appended to sizing_v1_gpu_resubmit.txt.
set -euo pipefail
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
res=select=1:ncpus=1:ngpus=1:gpu_mem=8gb:mem=8gb:scratch_local=20gb,walltime=01:00:00
while IFS=$'\t' read -r variant function id; do
    [[ "$variant" == tabpfn_attention ]] || continue
    if ! qstat "$id" 2>/dev/null | grep -q ' Q '; then
        echo "f$function $id: not queued, left alone"
        continue
    fi
    qdel "$id"
    new=$(qsub -l "$res" -v "VARIANT=$variant,FUNCTION_ID=$function,INSTANCES_END=1,CORPUS=sizing_v1" \
        run_production_collection.sh)
    printf '%s\t%s\t%s\treplaces %s\n' "$variant" "$function" "$new" "$id" | tee -a sizing_v1_gpu_resubmit.txt
done < sizing_v1_jobs.txt
