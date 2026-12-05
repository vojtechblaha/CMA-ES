#!/bin/bash
#PBS -N Eval_Uniform_Random
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=20gb
#PBS -l walltime=06:00:00
#PBS -J 1-240

set -euo pipefail

PROJECT_HOME="${PROJECT_HOME:-/storage/brno2/home/furdav/CMA-ES}"
BASE_EXPERIMENT="${BASE_EXPERIMENT:-dynamic_baselines_v1_matched_i1_15}"
SIF="${SIF:-pytorch_env.sif}"
DIMENSION="${DIMENSION:-5}"
INSTANCES_START="${INSTANCES_START:-1}"
INSTANCES_END="${INSTANCES_END:-15}"
OPTIMIZER_SEED="${OPTIMIZER_SEED:-42}"
SELECTOR_SEED_BASE="${SELECTOR_SEED_BASE:-1000}"
MAX_GENERATIONS="${MAX_GENERATIONS:-10000}"
MAX_TRUE_EVALS="${MAX_TRUE_EVALS:-1000}"
POP_SIZE="${POP_SIZE:-10}"

TASK_INDEX=$((PBS_ARRAY_INDEX - 1))
FUNCTION_ID=$((TASK_INDEX % 24 + 1))
SEED_INDEX=$((TASK_INDEX / 24))
SELECTOR_SEED=$((SELECTOR_SEED_BASE + SEED_INDEX))
EVAL_EXPERIMENT="uniform_random_s${SELECTOR_SEED}"
DESTINATION="$PROJECT_HOME/results/$BASE_EXPERIMENT/uniform_random/seed_${SELECTOR_SEED}"

if [[ "$SIF" = /* ]]; then
  SIF_PATH="$SIF"
else
  SIF_PATH="$PROJECT_HOME/$SIF"
fi

cd "$SCRATCHDIR"
export TMPDIR="$SCRATCHDIR"
export PIP_CACHE_DIR="$SCRATCHDIR"

copy_results() {
  if [ ! -d "results/$EVAL_EXPERIMENT" ]; then
    return
  fi

  mkdir -p "$DESTINATION"
  cp -r "results/$EVAL_EXPERIMENT/f"* "$DESTINATION/" 2>/dev/null || true

  if [ -d exdata ]; then
    mkdir -p "$DESTINATION/exdata"
    cp -r exdata/* "$DESTINATION/exdata/" 2>/dev/null || true
  fi
}

trap copy_results EXIT TERM INT

cp -r "$PROJECT_HOME/src" "$PROJECT_HOME/examples" "$PROJECT_HOME/scripts" .
cp "$PROJECT_HOME/pyproject.toml" .

singularity exec "$SIF_PATH" python -m venv --system-site-packages venv_dynamic
singularity exec "$SIF_PATH" venv_dynamic/bin/python -m pip install --no-cache-dir --no-deps \
  coco-experiment==2.8.2 \
  cma==4.4.4 \
  scipy==1.15.3 \
  scikit-learn==1.7.2 \
  joblib==1.5.3 \
  threadpoolctl==3.6.0
singularity exec "$SIF_PATH" venv_dynamic/bin/python -m pip install \
  --no-cache-dir --no-deps --no-build-isolation -e .
singularity exec "$SIF_PATH" venv_dynamic/bin/python -c \
  'import cma, cocoex, numpy, sklearn, torch; print("Runtime dependency preflight passed")'

singularity exec "$SIF_PATH" venv_dynamic/bin/python scripts/local/verify_coco_instances.py \
  --function-id "$FUNCTION_ID" \
  --dimension "$DIMENSION" \
  --instances-start "$INSTANCES_START" \
  --instances-end "$INSTANCES_END"

singularity exec "$SIF_PATH" venv_dynamic/bin/python examples/run_coco_experiment.py \
  --experiment_name "$EVAL_EXPERIMENT" \
  --selection_policy uniform_random \
  --selector_seed "$SELECTOR_SEED" \
  --dimension "$DIMENSION" \
  --instances_start "$INSTANCES_START" \
  --instances_end "$INSTANCES_END" \
  --seed "$OPTIMIZER_SEED" \
  --max_generations "$MAX_GENERATIONS" \
  --max_true_evals "$MAX_TRUE_EVALS" \
  --pop_size "$POP_SIZE" \
  --device cpu \
  --skip_coco_postprocessing \
  --function_id "$FUNCTION_ID"

INFO_FILE="exdata/${EVAL_EXPERIMENT}_bbob_dim${DIMENSION}_f${FUNCTION_ID}/bbobexp_f${FUNCTION_ID}.info"
if [ ! -f "$INFO_FILE" ]; then
  echo "Missing COCO observer metadata: $INFO_FILE" >&2
  exit 1
fi

singularity exec "$SIF_PATH" venv_dynamic/bin/python scripts/local/verify_coco_instances.py \
  --function-id "$FUNCTION_ID" \
  --dimension "$DIMENSION" \
  --instances-start "$INSTANCES_START" \
  --instances-end "$INSTANCES_END" \
  --info "$INFO_FILE"

copy_results
