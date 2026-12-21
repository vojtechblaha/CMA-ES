#!/bin/bash
# Usage: bash submit_pfn_training.sh RUN FUNCTIONS [EPOCHS] [WALLTIME] [TARGETS]
#   FUNCTIONS: a range (1-24, array job) or a comma list (5,9)
#   TARGETS:   "+"-joined target:metric pairs, e.g. ranking:kendall (default: the three ranking losses)
set -euo pipefail
run=${1:?Give a run name}
functions=${2:?Give functions, e.g. 1-24 or 5,9}
epochs=${3:-25}
walltime=${4:-05:00:00}
targets=${5:-ranking:kendall+ranking:weighted_kendall+ranking:ndcg}
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
# torch 2.5.1+cu121 has kernels up to sm_90; this excludes Blackwell nodes.
res='select=1:ncpus=2:ngpus=1:gpu_cap="sm_70,sm_80,sm_90":gpu_mem=8gb:mem=4gb:scratch_local=20gb'
log=pfn_${run}_jobs.txt
vars="RUN=$run,EPOCHS=$epochs,TARGETS=$targets"
if [[ "$functions" == *-* ]]; then
    id=$(qsub -J "$functions" -l "$res" -l "walltime=$walltime" -v "$vars" run_pfn_training.sh)
    printf '%s\t%s\n' "$functions" "$id" | tee -a "$log"
else
    for f in ${functions//,/ }; do
        id=$(qsub -l "$res" -l "walltime=$walltime" -v "$vars,FUNCTION_ID=$f" run_pfn_training.sh)
        printf '%s\t%s\n' "$f" "$id" | tee -a "$log"
    done
fi
