#!/bin/bash
#PBS -N attention_training
#PBS -l select=1:ncpus=2:ngpus=1:gpu_cap="sm_70,sm_80,sm_90":gpu_mem=8gb:mem=16gb:scratch_local=45gb
#PBS -l walltime=02:00:00

# Train the learned attention head for one held-out function on the audited
# production corpus, then encode every other function's context records with it.
# All 24 folds:  qsub -J 1-24 -v RUN=production_v1 run_attention_training.sh
# One fold:      qsub -v RUN=sizing,FUNCTION_ID=1,EPOCHS=1 run_attention_training.sh
# Output: results/attention_heads/<RUN>/f<N>/attempt_<jobid>.*/ with models/ and
# attention_context/<checkpoint sha256>/, ready for build_context_banks.py --attention.

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
corpus=$project/results/production_corpus/${CORPUS:-production_v1}/tabpfn_attention
run=${RUN:-production_v1}
epochs=${EPOCHS:-25}
fold=${PBS_ARRAY_INDEX:-${FUNCTION_ID:?Set FUNCTION_ID outside an array job}}
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

base="$project/results/attention_heads/$run/f$fold"
mkdir -p "$base"
out=$(mktemp -d "$base/attempt_${PBS_JOBID}.XXXXXX")
echo "Persistent output: $out"
cp -- "$0" "$out/job.sh"
exec > "$out/job.log" 2>&1
stage=setup
trap 'rc=$?; printf "exit_code=%s\nstage=%s\n" "$rc" "$stage" > "$out/status.txt"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'run=%s\nheld_out_function=%s\nepochs=%s\ncorpus=%s\n' "$run" "$fold" "$epochs" "$corpus" > "$out/request.txt"

export TABPFN_NO_BROWSER=1
export TABPFN_MODEL_CACHE_DIR="$SCRATCHDIR/tabpfn-models"
export HF_HOME="$SCRATCHDIR/hf-cache" XDG_CACHE_HOME="$SCRATCHDIR/cache" TMPDIR="$SCRATCHDIR"
unset TABPFN_TOKEN
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv-python"
export OPENBLAS_CORETYPE=Haswell
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
token_file=/storage/brno2/home/furdav/.config/cmaes-v3/token
if [[ ! -f "$token_file" || -L "$token_file" || ! -O "$token_file" || $(stat -c '%a' "$token_file") != 600 ]]; then
    echo 'Run bash ~/setup_v3_access.sh on MetaCentrum before submitting.' >&2
    exit 1
fi
mkdir -p "$TABPFN_MODEL_CACHE_DIR"
nvidia-smi > "$out/nvidia-smi.txt"
lscpu > "$out/lscpu.txt"

stage=source
mkdir "$SCRATCHDIR/source"
if git -C "$project" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$project" archive --format=tar "$commit" | tar -xf - -C "$SCRATCHDIR/source"
else
    git -C "$SCRATCHDIR/source" init --quiet
    git -C "$SCRATCHDIR/source" fetch --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
    git -C "$SCRATCHDIR/source" checkout --detach "$commit"
fi
printf '%s\n' "$commit" > "$out/source_commit.txt"
cd "$SCRATCHDIR/source"

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip install --python "$py" --no-deps pflacco==1.2.2
"$uv" pip freeze --python "$py" > "$out/packages.txt"

stage=download_and_cuda_preflight
TABPFN_TOKEN=$(<"$token_file") "$py" - <<'PY'
import numpy as np
import torch
from pfn_cmaes.landscape_features import new_tabpfn_v3
assert torch.version.cuda and torch.cuda.is_available()
print(torch.__version__, torch.cuda.get_device_name())
x = np.arange(24, dtype=float).reshape(12, 2)
model = new_tabpfn_v3(device="cuda", seed=42, n_estimators=2)
model.fit(x, np.sin(x[:, 0]))
assert np.isfinite(model.predict(x[:2] + 0.5)).all()
PY
weight=tabpfn-v3-regressor-v3_default.ckpt
(
    cd "$TABPFN_MODEL_CACHE_DIR"
    printf '%s  %s\n' 311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301 "$weight" | sha256sum -c -
    sha256sum "$weight" > "$out/model.sha256"
)

# Copy the completed attempt of every function to local scratch: each epoch
# reads every token file, which is too slow from network storage.
stage=copy_inputs
bank="$SCRATCHDIR/out/bank"
mkdir -p "$bank"
for f in {1..24}; do
    found=
    for attempt in "$corpus/f$f"/attempt_*; do
        if grep -qx 'exit_code=0' "$attempt/status.txt" && grep -qx 'stage=completed' "$attempt/status.txt"; then
            [[ -z "$found" ]] || { echo "f$f: more than one completed attempt" >&2; exit 1; }
            found=$attempt
        fi
    done
    [[ -n "$found" ]] || { echo "f$f: no completed attempt" >&2; exit 1; }
    printf '%s\n' "$found" >> "$out/inputs.txt"
    cp -r "$found/artifacts/collect/." "$bank/"
done
test "$(ls -d "$bank"/f*_i*_d5_s42 | wc -l)" -eq 480

stage=training
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
cmd=("$py" "$PWD/examples/run_coco_experiment.py" --output_dir "$SCRATCHDIR/out" --experiment_name bank
     --function_id "$fold" --dimension 5 --seed 42 --pop_size 10 --model_type tabpfn_v3
     --prediction_target ranking --feature_extractor tabpfn_attention --evolution_control top_fraction
     --device cuda --landscape_project_dir "$PWD/landscape_analysis" --no_coco_postprocessing
     --train_decision_model --train_epochs "$epochs" --train_batch_size 32 --train_lr 0.001
     --train_hidden_dim 128 --train_steps_per_epoch 10000 --attention_features 64)
printf '%q ' "${cmd[@]}" > "$out/commands.sh"
timer=()
[[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb.txt")
start=$SECONDS
# Timestamp each line so epoch time and context encoding time can be separated.
PYTHONUNBUFFERED=1 "${timer[@]}" "${cmd[@]}" 2>&1 |
    while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "$line"; done > "$out/train.log"
echo "$((SECONDS - start))" > "$out/train_seconds.txt"

stage=save
cp -r "$bank/models" "$bank/attention_context" "$out/"
(cd "$out" && sha256sum models/*.pt > models.sha256)
stage=completed
