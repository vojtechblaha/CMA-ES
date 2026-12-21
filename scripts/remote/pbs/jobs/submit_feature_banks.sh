#!/bin/bash
# Build the ELA and DeepELA context banks, then verify every held-out fold once
# each build has succeeded. Usage: bash submit_feature_banks.sh [RUN] [BUILD_WALLTIME] [VERIFY_WALLTIME]
set -euo pipefail
run=${1:-production_v1}
build_walltime=${2:-01:00:00}
verify_walltime=${3:-01:00:00}
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
log=feature_banks_${run}_jobs.txt
for variant in ela deepela_medium_50d_r10; do
    build=$(qsub -l "walltime=$build_walltime" -v "RUN=$run,VARIANT=$variant" run_feature_banks.sh)
    verify=$(qsub -J 1-24 -W "depend=afterok:$build" -l "walltime=$verify_walltime" \
        -v "RUN=$run,VARIANT=$variant" run_feature_banks.sh)
    printf '%s\tbuild\t%s\tverify\t%s\n' "$variant" "$build" "$verify" | tee -a "$log"
done
