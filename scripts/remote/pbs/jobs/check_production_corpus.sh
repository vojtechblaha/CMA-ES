#!/bin/bash
# Show status and finished instance count of every collection attempt in a corpus.
# Usage on MetaCentrum: bash check_production_corpus.sh [CORPUS]   (default production_v1)
set -uo pipefail
root=/storage/brno2/home/furdav/CMA-ES/results/production_corpus/${1:-production_v1}
qstat -u furdav 2>/dev/null | tail -n +6
for attempt in "$root"/*/f*/attempt_*; do
    [[ -d "$attempt" ]] || continue
    state=$(tr '\n' ' ' < "$attempt/status.txt" 2>/dev/null || echo 'running ')
    done_count=$(cat "$attempt/timings.raw" 2>/dev/null | wc -l)
    printf '%s  %s done=%s\n' "${attempt#"$root"/}" "$state" "$done_count"
done
