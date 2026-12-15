#!/bin/bash
# Show status and per-instance timings of every collection attempt in a corpus.
# Usage on MetaCentrum: bash check_production_corpus.sh [CORPUS]   (default sizing_v1)
set -uo pipefail
root=/storage/brno2/home/furdav/CMA-ES/results/production_corpus/${1:-sizing_v1}
qstat -u furdav 2>/dev/null | tail -n +6
for attempt in "$root"/*/f*/attempt_*; do
    [[ -d "$attempt" ]] || continue
    state=$(tr '\n' ' ' < "$attempt/status.txt" 2>/dev/null || echo 'running ')
    times=$(tail -n +2 "$attempt/timings.tsv" 2>/dev/null | tr '\t\n' ': ')
    printf '%s  %s s=%s\n' "${attempt#"$root"/}" "$state" "${times:-none}"
done
