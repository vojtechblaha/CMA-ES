#!/bin/bash
# Lower the wall time of queued sizing_v1 attention (GPU) jobs to 4 hours.
# Run on the MetaCentrum login node: bash shorten_sizing_gpu_walltime.sh
set -euo pipefail
cd /storage/brno2/home/furdav/CMA-ES/cluster_jobs
while IFS=$'\t' read -r variant function id; do
    [[ "$variant" == tabpfn_attention ]] || continue
    if qalter -l walltime=04:00:00 "$id"; then
        echo "f$function $id: walltime 4h"
    else
        echo "f$function $id: not changed (already running?)" >&2
    fi
done < sizing_v1_jobs.txt
