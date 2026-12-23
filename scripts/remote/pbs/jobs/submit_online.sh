#!/bin/bash
# Usage: bash submit_online.sh RUN FUNCTIONS [INSTANCES] [WALLTIME] [NCPUS] [METHODS]
#   Sizing: bash submit_online.sh sizing 1,8,12,15,21
#   Full:   bash submit_online.sh production_v1 1-24 1-15 04:00:00 8 full
#   FUNCTIONS: a range (1-24, array job) or a comma list (1,8); INSTANCES: a range, default 1-1
#   METHODS:   "+"-joined, see run_online.sh; default one of each kind (one random seed);
#              "full" uses random seeds 1000-1009
set -euo pipefail
run=${1:?Give a run name}
functions=${2:?Give functions, e.g. 1-24 or 1,8}
instances=${3:-1-1}
walltime=${4:-02:00:00}
ncpus=${5:-4}
fixed=fixed_lq_linear+fixed_lq_quadratic+fixed_gp_matern+fixed_rf+fixed_svm_rank
learned=pfn_kendall+pfn_weighted_kendall+pfn_ndcg+greedy_kendall+greedy_weighted_kendall+greedy_ndcg
methods=${6:-$learned+$fixed+cmaes+round_robin+random_1000}
[[ "$methods" != full ]] || methods=$learned+$fixed+cmaes+round_robin$(printf '+random_%s' {1000..1009})
[[ "$instances" =~ ^[0-9]+-[0-9]+$ ]] || { echo "INSTANCES must be a range, e.g. 1-15" >&2; exit 1; }
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
res="select=1:ncpus=$ncpus:mem=$((ncpus / 2 + 2))gb:scratch_local=10gb"
log=online_${run}_jobs.txt
vars="RUN=$run,INSTANCES=$instances,METHODS=$methods"
if [[ "$functions" == *-* ]]; then
    id=$(qsub -J "$functions" -l "$res" -l "walltime=$walltime" -v "$vars" run_online.sh)
    printf '%s\t%s\n' "$functions" "$id" | tee -a "$log"
else
    for f in ${functions//,/ }; do
        id=$(qsub -l "$res" -l "walltime=$walltime" -v "$vars,FUNCTION_ID=$f" run_online.sh)
        printf '%s\t%s\n' "$f" "$id" | tee -a "$log"
    done
fi
