#!/bin/bash
#PBS -N Eval_PFN_V1_Matched
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=20gb
#PBS -l walltime=06:00:00
#PBS -J 1-24

set -euo pipefail

PROJECT_HOME="${PROJECT_HOME:-/storage/brno2/home/furdav/CMA-ES}"
TRAIN_EXPERIMENT="${TRAIN_EXPERIMENT:-full_run}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-full_run_v1_matched_i1_15}"
SIF="${SIF:-pytorch_env.sif}"
DIMENSION="${DIMENSION:-5}"
INSTANCES_START="${INSTANCES_START:-1}"
INSTANCES_END="${INSTANCES_END:-15}"
SEED="${SEED:-42}"
MAX_GENERATIONS="${MAX_GENERATIONS:-10000}"
MAX_TRUE_EVALS="${MAX_TRUE_EVALS:-1000}"
POP_SIZE="${POP_SIZE:-10}"

cd "$SCRATCHDIR"

export TMPDIR="$SCRATCHDIR"
export PIP_CACHE_DIR="$SCRATCHDIR"

copy_results() {
  if [ ! -d "results/$EVAL_EXPERIMENT" ]; then
    return
  fi

  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT"
  cp -r "results/$EVAL_EXPERIMENT/f"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/" 2>/dev/null || true

  if [ -d "results/$EVAL_EXPERIMENT/cocopp" ]; then
    mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp"
    cp -r "results/$EVAL_EXPERIMENT/cocopp/"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp/" 2>/dev/null || true
  fi

  if [ -d exdata ]; then
    mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata"
    cp -r exdata/* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata/" 2>/dev/null || true
  fi
}

trap copy_results EXIT TERM INT

cp -r "$PROJECT_HOME"/* .

SOURCE_CHECKPOINT="results/$TRAIN_EXPERIMENT/models/decision_model_dim${DIMENSION}_heldout_f${PBS_ARRAY_INDEX}.pt"
TARGET_MODEL_DIR="results/$EVAL_EXPERIMENT/models"
TARGET_CHECKPOINT="$TARGET_MODEL_DIR/decision_model_dim${DIMENSION}_heldout_f${PBS_ARRAY_INDEX}.pt"

if [ ! -f "$SOURCE_CHECKPOINT" ]; then
  echo "Missing v1 checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
fi

mkdir -p "$TARGET_MODEL_DIR"
cp "$SOURCE_CHECKPOINT" "$TARGET_CHECKPOINT"

singularity exec "$SIF" python -m venv --system-site-packages venv_eval_v1_matched
singularity exec "$SIF" venv_eval_v1_matched/bin/pip install --no-cache-dir -e .

singularity exec "$SIF" venv_eval_v1_matched/bin/python scripts/local/verify_coco_instances.py \
  --function-id "$PBS_ARRAY_INDEX" \
  --dimension "$DIMENSION" \
  --instances-start "$INSTANCES_START" \
  --instances-end "$INSTANCES_END"

singularity exec "$SIF" venv_eval_v1_matched/bin/python examples/run_coco_experiment.py \
  --experiment_name "$EVAL_EXPERIMENT" \
  --dimension "$DIMENSION" \
  --instances_start "$INSTANCES_START" \
  --instances_end "$INSTANCES_END" \
  --seed "$SEED" \
  --max_generations "$MAX_GENERATIONS" \
  --max_true_evals "$MAX_TRUE_EVALS" \
  --pop_size "$POP_SIZE" \
  --device cpu \
  --function_id "$PBS_ARRAY_INDEX"

INFO_FILE="exdata/${EVAL_EXPERIMENT}_bbob_dim${DIMENSION}_f${PBS_ARRAY_INDEX}/bbobexp_f${PBS_ARRAY_INDEX}.info"
if [ ! -f "$INFO_FILE" ]; then
  echo "Missing COCO observer metadata: $INFO_FILE" >&2
  exit 1
fi

singularity exec "$SIF" venv_eval_v1_matched/bin/python scripts/local/verify_coco_instances.py \
  --function-id "$PBS_ARRAY_INDEX" \
  --dimension "$DIMENSION" \
  --instances-start "$INSTANCES_START" \
  --instances-end "$INSTANCES_END" \
  --info "$INFO_FILE"

copy_results
