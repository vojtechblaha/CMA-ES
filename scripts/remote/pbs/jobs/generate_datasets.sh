#!/bin/bash
#PBS -N CMAES_Dataset_Gen
#PBS -l select=1:ncpus=2:mem=8gb:scratch_local=20gb
#PBS -l walltime=24:00:00
# Spawns 24 parallel jobs for the 24 functions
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

# 1. Load standard Python module
module add python310-modules-gcc

# 2. Move to the fast SSD and copy your code from brno2
cd $SCRATCHDIR
cp -r /storage/brno2/home/furdav/CMA-ES/* .

# 3. Install uv for lightning-fast setup
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# 4. Install the project using your Makefile
make install

# 5. Activate the newly created environment
source .venv/bin/activate

# 6. Install CPU PyTorch
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

if [ "$MODEL_TYPE" = "tabpfn_v3" ]; then
  uv pip install -r requirements-tabpfn-v3.txt
  uv pip install --no-deps pflacco==1.2.2
  if [ "$FEATURE_EXTRACTOR" = "deepela_medium_50d_r10" ]; then
    python landscape_analysis/scripts/install_deepela_unified.py
  fi
fi

# 7. Run the full pipeline!
# $PBS_ARRAY_INDEX automatically injects 1 through 24
python examples/run_coco_experiment.py \
  "${MODE_ARGS[@]}" \
  --experiment_name "$EXPERIMENT" \
  --dimension 5 \
  --instances_start 1 \
  --instances_end 20 \
  --seed 42 \
  --max_generations 1000 \
  --max_true_evals 10000 \
  --pop_size 10 \
  --generate_dataset \
  --function_id $PBS_ARRAY_INDEX

# 8. Copy only this function's runs; other array tasks own the other functions.
DESTINATION="/storage/brno2/home/furdav/CMA-ES/results/$EXPERIMENT"
mkdir -p "$DESTINATION"
for RUN_DIR in results/"$EXPERIMENT"/f"${PBS_ARRAY_INDEX}"_i*_d5_s42; do
  if [ -d "$RUN_DIR" ]; then
    cp -r "$RUN_DIR" "$DESTINATION/"
  fi
done
