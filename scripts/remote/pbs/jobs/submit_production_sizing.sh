#!/bin/bash
# Submit a production-corpus sizing run: 5 functions x 4 variants, instance 1.
# Run on the MetaCentrum login node: bash submit_production_sizing.sh CORPUS
set -euo pipefail
corpus=${1:?Give a new corpus name, e.g. sizing_v2}
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
log=${corpus}_jobs.txt
if [[ -s "$log" || -e ../results/production_corpus/$corpus ]]; then
    echo "$corpus already submitted; choose a new name" >&2
    exit 1
fi
cpu=select=1:ncpus=1:mem=4gb:scratch_local=10gb,walltime=01:00:00
gpu=select=1:ncpus=1:ngpus=1:gpu_mem=8gb:mem=8gb:scratch_local=20gb,walltime=01:00:00
for f in 1 8 12 15 21; do
    for v in matched ela deepela_medium_50d_r10 tabpfn_attention; do
        res=$cpu
        [[ "$v" == tabpfn_attention ]] && res=$gpu
        id=$(qsub -l "$res" -v "VARIANT=$v,FUNCTION_ID=$f,INSTANCES_END=1,CORPUS=$corpus" \
            run_production_collection.sh)
        printf '%s\t%s\t%s\n' "$v" "$f" "$id" | tee -a "$log"
    done
done
