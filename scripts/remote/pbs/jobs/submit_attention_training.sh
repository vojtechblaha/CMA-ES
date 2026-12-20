#!/bin/bash
# Submit attention-head training. Run on the MetaCentrum login node:
#   bash submit_attention_training.sh RUN FUNCTIONS [EPOCHS] [WALLTIME]
#   sizing:  bash submit_attention_training.sh sizing 5 1 02:00:00
#   all:     bash submit_attention_training.sh production_v1 1-24 25 HH:MM:SS
# FUNCTIONS is a range (array job) or a comma list (single jobs).
set -euo pipefail
run=${1:?Give a run name}
functions=${2:?Give functions, e.g. 1-24 or 5,9}
epochs=${3:-25}
walltime=${4:-02:00:00}
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
# torch 2.5.1+cu121 has kernels up to sm_90; each sm_XY admits only its own
# major version, so this excludes Blackwell (sm_100/sm_120) nodes.
res='select=1:ncpus=2:ngpus=1:gpu_cap="sm_70,sm_80,sm_90":gpu_mem=8gb:mem=16gb:scratch_local=45gb'
log=attention_${run}_jobs.txt
if [[ "$functions" == *-* ]]; then
    id=$(qsub -J "$functions" -l "$res" -l "walltime=$walltime" -v "RUN=$run,EPOCHS=$epochs" run_attention_training.sh)
    printf '%s\t%s\n' "$functions" "$id" | tee -a "$log"
else
    for f in ${functions//,/ }; do
        id=$(qsub -l "$res" -l "walltime=$walltime" -v "RUN=$run,EPOCHS=$epochs,FUNCTION_ID=$f" run_attention_training.sh)
        printf '%s\t%s\n' "$f" "$id" | tee -a "$log"
    done
fi
