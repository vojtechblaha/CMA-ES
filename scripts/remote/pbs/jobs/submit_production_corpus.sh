#!/bin/bash
# Submit the production corpus: one 24-task array job per variant, 20 instances
# per task, run in parallel. Run on the MetaCentrum login node:
#   bash submit_production_corpus.sh [CORPUS]               (default production_v1)
# Resubmit one variant for some functions (retries keep earlier attempts):
#   bash submit_production_corpus.sh CORPUS VARIANT RANGE   (RANGE e.g. 3-24)
#   bash submit_production_corpus.sh CORPUS VARIANT LIST    (LIST e.g. 15,19,23,24)
# Resources come from sizing_v2: at most 3.7 s per generation on one CPU, at
# most 1000 generations, peak RSS 0.5 GB (CPU) and 2.1 GB (attention).
set -euo pipefail
corpus=${1:-production_v1}
variants=(matched ela deepela_medium_50d_r10 tabpfn_attention)
range=1-24
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
log=${corpus}_jobs.txt
if [[ $# -ge 2 ]]; then
    variants=("$2")
    range=${3:?Give the function range, e.g. 3-24}
elif [[ -s "$log" || -e ../results/production_corpus/$corpus ]]; then
    echo "$corpus already submitted; choose a new name" >&2
    exit 1
fi
# 10 CPUs: 2 rounds of 10 instances, worst case about 2.1 h.
cpu=select=1:ncpus=10:mem=8gb:scratch_local=10gb
# 4 CPUs share one GPU: 5 rounds, worst case about 1.7 h before GPU contention.
# torch 2.5.1+cu121 has kernels up to sm_90; each sm_XY admits only its own
# major version, so this excludes Blackwell (sm_100/sm_120) nodes.
gpu='select=1:ncpus=4:ngpus=1:gpu_cap="sm_70,sm_80,sm_90":gpu_mem=8gb:mem=12gb:scratch_local=20gb'
for v in "${variants[@]}"; do
    res=$cpu
    [[ "$v" == tabpfn_attention ]] && res=$gpu
    if [[ "$range" == *-* ]]; then
        id=$(qsub -J "$range" -l "$res" -l walltime=04:00:00 \
            -v "VARIANT=$v,CORPUS=$corpus" run_production_collection.sh)
        printf '%s\t%s\t%s\n' "$v" "$range" "$id" | tee -a "$log"
    else
        for f in ${range//,/ }; do
            id=$(qsub -l "$res" -l walltime=04:00:00 \
                -v "VARIANT=$v,CORPUS=$corpus,FUNCTION_ID=$f" run_production_collection.sh)
            printf '%s\t%s\t%s\n' "$v" "$f" "$id" | tee -a "$log"
        done
    fi
done
