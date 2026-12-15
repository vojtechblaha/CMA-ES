#!/bin/bash
# Submit the production-corpus sizing run: 5 functions x 4 variants, instance 1.
# Run on the MetaCentrum login node: bash submit_production_sizing.sh
set -euo pipefail
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
log=sizing_v1_jobs.txt
if [[ -s "$log" ]]; then
    echo "Already submitted; see $log" >&2
    exit 1
fi
gpu=select=1:ncpus=2:ngpus=1:gpu_mem=8gb:mem=16gb:scratch_local=40gb,walltime=04:00:00
for f in 1 8 12 15 21; do
    for v in matched ela deepela_medium_50d_r10 tabpfn_attention; do
        extra=()
        [[ "$v" == tabpfn_attention ]] && extra=(-l "$gpu")
        id=$(qsub "${extra[@]}" -v "VARIANT=$v,FUNCTION_ID=$f,INSTANCES_END=1,CORPUS=sizing_v1" \
            run_production_collection.sh)
        printf '%s\t%s\t%s\n' "$v" "$f" "$id" | tee -a "$log"
    done
done
