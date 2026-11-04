#!/bin/bash
#PBS -N Eval_PFN_Array
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=20gb
#PBS -l walltime=06:00:00
#PBS -J 1-24

set -e

# Set these with qsub -v; defaults preserve the original experiment.
PREDICTION_TARGET="${PREDICTION_TARGET:-improvement}"
RANKING_METRIC="${RANKING_METRIC:-kendall}"
EVOLUTION_CONTROL="${EVOLUTION_CONTROL:-top_fraction}"
MODEL_TYPE="${MODEL_TYPE:-custom_pfn}"
FEATURE_EXTRACTOR="${FEATURE_EXTRACTOR:-ela}"
MODE_ARGS=(--prediction_target "$PREDICTION_TARGET" --model_type "$MODEL_TYPE" --feature_extractor "$FEATURE_EXTRACTOR")
if [ "$PREDICTION_TARGET" = "ranking" ]; then
  MODE_ARGS+=(--ranking_metric "$RANKING_METRIC" --evolution_control "$EVOLUTION_CONTROL")
  if [ -n "${EVOLUTION_CONTROL_KWARGS:-}" ]; then
    MODE_ARGS+=(--evolution_control_kwargs "$EVOLUTION_CONTROL_KWARGS")
  fi
fi

set -u

PROJECT_HOME="/storage/brno2/home/furdav/CMA-ES"
TRAIN_EXPERIMENT="${TRAIN_EXPERIMENT:-full_run}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-full_run_phase3}"

cd "$SCRATCHDIR"

export TMPDIR="$SCRATCHDIR"
export PIP_CACHE_DIR="$SCRATCHDIR"

cleanup() {
  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT"
  cp -r "results/$EVAL_EXPERIMENT/f${PBS_ARRAY_INDEX}_"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/" 2>/dev/null || true

  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp"
  cp -r "results/$EVAL_EXPERIMENT/cocopp/"* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/cocopp/" 2>/dev/null || true

  mkdir -p "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata"
  cp -r exdata/* "$PROJECT_HOME/results/$EVAL_EXPERIMENT/exdata/" 2>/dev/null || true
}

trap cleanup EXIT TERM INT

cp -r "$PROJECT_HOME"/* .

mkdir -p "results/$EVAL_EXPERIMENT"
if [ "$MODEL_TYPE" = "tabpfn_v3" ]; then
  # The copied training experiment contains feature/ranking JSONL, not model checkpoints.
  MODE_ARGS+=(--context_experiment "$TRAIN_EXPERIMENT")
else
  cp -r "results/$TRAIN_EXPERIMENT/models" "results/$EVAL_EXPERIMENT/models"

  CHECKPOINT_SUFFIX=""
  if [ "$PREDICTION_TARGET" = "ranking" ]; then
    CHECKPOINT_SUFFIX="_ranking_${RANKING_METRIC}"
  fi
  CHECKPOINT="results/$EVAL_EXPERIMENT/models/decision_model_dim5_heldout_f${PBS_ARRAY_INDEX}${CHECKPOINT_SUFFIX}.pt"
  if [ ! -f "$CHECKPOINT" ]; then
    echo "Missing checkpoint: $CHECKPOINT"
    exit 1
  fi
fi

singularity exec pytorch_env.sif python -m venv --system-site-packages venv_eval
singularity exec pytorch_env.sif venv_eval/bin/pip install --no-cache-dir -e .
if [ "$MODEL_TYPE" = "tabpfn_v3" ]; then
  singularity exec pytorch_env.sif venv_eval/bin/pip install --no-cache-dir -r requirements-tabpfn-v3.txt
  singularity exec pytorch_env.sif venv_eval/bin/pip install --no-cache-dir --no-deps pflacco==1.2.2
  if [ "$FEATURE_EXTRACTOR" = "deepela_medium_50d_r10" ]; then
    singularity exec pytorch_env.sif venv_eval/bin/python landscape_analysis/scripts/install_deepela_unified.py
  fi
fi

singularity exec pytorch_env.sif venv_eval/bin/python examples/run_coco_experiment.py \
  "${MODE_ARGS[@]}" \
  --experiment_name "$EVAL_EXPERIMENT" \
  --dimension 5 \
  --instances_start 1 \
  --instances_end 15 \
  --seed 42 \
  --max_generations 10000 \
  --max_true_evals 1000 \
  --pop_size 10 \
  --device cpu \
  --function_id "$PBS_ARRAY_INDEX"

cleanup
