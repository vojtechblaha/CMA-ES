#!/bin/bash
# Usage: bash submit_pfn_pilot.sh [INDICES] [WALLTIME]
#   INDICES: array range, default 1-8 (see run_pfn_pilot.sh for the meaning)
set -euo pipefail
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
# torch 2.5.1+cu121 has kernels up to sm_90; this excludes Blackwell nodes.
res='select=1:ncpus=2:ngpus=1:gpu_cap="sm_70,sm_80,sm_90":gpu_mem=8gb:mem=5gb:scratch_local=20gb'
id=$(qsub -J "${1:-1-8}" -l "$res" -l "walltime=${2:-03:00:00}" run_pfn_pilot.sh)
printf '%s\t%s\n' "${1:-1-8}" "$id" | tee -a pfn_pilot_jobs.txt
