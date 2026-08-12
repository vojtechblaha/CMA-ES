#!/bin/bash

set -euo pipefail

PROJECT_HOME="${PROJECT_HOME:-/storage/brno2/home/furdav/CMA-ES}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-full_run_v1_matched_i1_15}"
SIF="${SIF:-pytorch_env.sif}"
OUTPUT="${OUTPUT:-eval_results/paper_summary/pfn_v1_matched_vs_lq_quadratic_groups.csv}"
FULL_OUTPUT_DIR="${FULL_OUTPUT_DIR:-eval_results/fixed_vs_pfn_v1_matched}"

cd "$PROJECT_HOME"

for FUNCTION_ID in $(seq 1 24); do
  INFO_FILE="results/$EVAL_EXPERIMENT/exdata/${EVAL_EXPERIMENT}_bbob_dim5_f${FUNCTION_ID}/bbobexp_f${FUNCTION_ID}.info"
  if [ ! -f "$INFO_FILE" ]; then
    echo "Missing COCO observer metadata: $INFO_FILE" >&2
    exit 1
  fi

  singularity exec "$SIF" python scripts/local/verify_coco_instances.py \
    --function-id "$FUNCTION_ID" \
    --dimension 5 \
    --instances-start 1 \
    --instances-end 15 \
    --info "$INFO_FILE"
done

singularity exec "$SIF" python scripts/local/analyze_pfn_vs_lq_quadratic.py \
  --pfn-exdata "results/$EVAL_EXPERIMENT/exdata" \
  --pfn-experiment "$EVAL_EXPERIMENT" \
  --lq-exdata "results/fixed/fixed_lq_quadratic_top30/exdata" \
  --out "$OUTPUT"

singularity exec "$SIF" python scripts/local/analyze_fixed_vs_pfn.py \
  --fixed-root "results/fixed" \
  --pfn-exdata "results/$EVAL_EXPERIMENT/exdata" \
  --pfn-experiment "$EVAL_EXPERIMENT" \
  --out "$FULL_OUTPUT_DIR"

echo "Wrote $PROJECT_HOME/$OUTPUT"
echo "Wrote complete matched analysis to $PROJECT_HOME/$FULL_OUTPUT_DIR"
