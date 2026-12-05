#!/bin/bash
#PBS -N Train_PFN_Array
#PBS -l select=1:ncpus=4:ngpus=1:mem=64gb:scratch_local=60gb:gpu_cap=compute_80
#PBS -q gpu
#PBS -l walltime=24:00:00
# Run parallel training for all 24 functions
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
EXPERIMENT="${EXPERIMENT:-full_run}"

cd $SCRATCHDIR

export TMPDIR=$SCRATCHDIR
export PIP_CACHE_DIR=$SCRATCHDIR

cp -r /storage/brno2/home/furdav/CMA-ES/* .

# Create venv and install
singularity exec pytorch_env.sif python -m venv --system-site-packages venv_gpu
singularity exec pytorch_env.sif venv_gpu/bin/pip install --no-cache-dir -e .
if [ "$MODEL_TYPE" = "tabpfn_v3" ]; then
  singularity exec pytorch_env.sif venv_gpu/bin/pip install --no-cache-dir -r requirements-tabpfn-v3.txt
  singularity exec pytorch_env.sif venv_gpu/bin/pip install --no-cache-dir --no-deps pflacco==1.2.2
fi

# Run the full 25-epoch training loop!
singularity exec --nv pytorch_env.sif venv_gpu/bin/python examples/run_coco_experiment.py \
  "${MODE_ARGS[@]}" \
  --experiment_name "$EXPERIMENT" \
  --dimension 5 \
  --seed 42 \
  --train_epochs 25 \
  --train_hidden_dim 128 \
  --train_max_records 0 \
  --train_shuffle_buffer 10000 \
  --train_steps_per_epoch 10000 \
  --device cuda \
  --train_decision_model \
  --function_id $PBS_ARRAY_INDEX

# Copy only this array task's artifacts; copying all pre-existing checkpoints
# could overwrite another task's newly trained fold with a stale scratch copy.
DESTINATION="/storage/brno2/home/furdav/CMA-ES/results/${EXPERIMENT}"
if [ "$MODEL_TYPE" = "tabpfn_v3" ] && [ "$FEATURE_EXTRACTOR" = "tabpfn_attention" ]; then
  CHECKPOINT="results/${EXPERIMENT}/models/attention_dim5_heldout_f${PBS_ARRAY_INDEX}.pt"
  ENCODER_HASH=$(sha256sum "$CHECKPOINT" | cut -d ' ' -f 1)
  mkdir -p "$DESTINATION/models" "$DESTINATION/attention_context"
  cp "$CHECKPOINT" "$DESTINATION/models/"
  cp -r "results/${EXPERIMENT}/attention_context/$ENCODER_HASH" "$DESTINATION/attention_context/"
elif [ "$MODEL_TYPE" = "custom_pfn" ]; then
  CHECKPOINT_SUFFIX=""
  if [ "$PREDICTION_TARGET" = "ranking" ]; then
    CHECKPOINT_SUFFIX="_ranking_${RANKING_METRIC}"
  fi
  mkdir -p "$DESTINATION/models"
  cp "results/${EXPERIMENT}/models/decision_model_dim5_heldout_f${PBS_ARRAY_INDEX}${CHECKPOINT_SUFFIX}.pt" "$DESTINATION/models/"
fi
