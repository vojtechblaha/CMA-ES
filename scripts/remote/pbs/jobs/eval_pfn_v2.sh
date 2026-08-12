#!/bin/bash
#PBS -N Eval_PFN_Array
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=20gb
#PBS -l walltime=06:00:00
#PBS -J 1-24

set -euo pipefail

PROJECT_HOME="${PROJECT_HOME:-/storage/brno2/home/furdav/CMA-ES}"
TRAIN_EXPERIMENT="${TRAIN_EXPERIMENT:-full_run_v2}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-full_run_v2_eval}"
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

cleanup() {
  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT"
  cp -r "results/$EVAL_EXPERIMENT/f"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/" 2>/dev/null || true

  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp"
  cp -r "results/$EVAL_EXPERIMENT/cocopp/"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp/" 2>/dev/null || true

  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata"
  cp -r exdata/* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata/" 2>/dev/null || true
}

trap cleanup EXIT TERM INT

cp -r "$PROJECT_HOME"/* .

mkdir -p "results/$EVAL_EXPERIMENT"
cp -r "results/$TRAIN_EXPERIMENT/models" "results/$EVAL_EXPERIMENT/models"

CHECKPOINT="results/$EVAL_EXPERIMENT/models/decision_model_dim5_heldout_f${PBS_ARRAY_INDEX}.pt"
if [ ! -f "$CHECKPOINT" ]; then
  echo "Missing checkpoint: $CHECKPOINT"
  exit 1
fi

singularity exec "$SIF" python -m venv --system-site-packages venv_eval
singularity exec "$SIF" venv_eval/bin/pip install --no-cache-dir -e .

singularity exec "$SIF" venv_eval/bin/python examples/run_coco_experiment.py \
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

cleanup
