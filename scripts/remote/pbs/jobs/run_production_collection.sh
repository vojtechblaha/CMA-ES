#!/bin/bash
#PBS -N production_collection
#PBS -l select=1:ncpus=10:mem=8gb:scratch_local=10gb
#PBS -l walltime=03:00:00

# One task collects one BBOB function for one corpus variant, running one
# instance per allocated CPU. Submit the full corpus with
# submit_production_corpus.sh; it sets resources per variant.
# Single function, for example a sizing run:
#   qsub -v VARIANT=ela,FUNCTION_ID=8,INSTANCES_END=1 run_production_collection.sh
# Variants:
#   matched: ranking labels plus matched improvement utilities (custom PFN)
#   ela | deepela_medium_50d_r10: ranking labels plus landscape features
#   tabpfn_attention: ranking labels plus frozen V3 tokens; needs a GPU
# All variants run the same CMA-ES trajectories; the audit checks this.

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
variant=${VARIANT:-matched}
corpus=${CORPUS:-production_v1}
instances_end=${INSTANCES_END:-20}
max_generations=${MAX_GENERATIONS:-1000}
function_id=${PBS_ARRAY_INDEX:-${FUNCTION_ID:?Set FUNCTION_ID outside an array job}}
case "$variant" in
    matched|ela|deepela_medium_50d_r10|tabpfn_attention) ;;
    *) echo "Invalid VARIANT: $variant" >&2; exit 2 ;;
esac
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern;
# pflacco then fails to find the DeepELA checkpoint. Use a bracket-free link.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s
# nproc follows OMP_NUM_THREADS (set to 1 below), so take the PBS allocation.
parallel=${PBS_NCPUS:-${NCPUS:-${OMP_NUM_THREADS:-1}}}

base="$project/results/production_corpus/$corpus/$variant/f$function_id"
mkdir -p "$base"
out=$(mktemp -d "$base/attempt_${PBS_JOBID}.XXXXXX")
echo "Persistent output: $out"
cp -- "$0" "$out/job.sh"
exec > "$out/job.log" 2>&1
stage=setup
trap 'rc=$?; printf "exit_code=%s\nstage=%s\n" "$rc" "$stage" > "$out/status.txt"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'variant=%s\ncorpus=%s\nfunction_id=%s\ninstances=1-%s\nmax_generations=%s\n' \
    "$variant" "$corpus" "$function_id" "$instances_end" "$max_generations" > "$out/request.txt"

export TABPFN_NO_BROWSER=1
export TABPFN_MODEL_CACHE_DIR="$SCRATCHDIR/tabpfn-models"
export HF_HOME="$SCRATCHDIR/hf-cache" XDG_CACHE_HOME="$SCRATCHDIR/cache" TMPDIR="$SCRATCHDIR"
unset TABPFN_TOKEN
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv-python"
# Use the same floating-point kernels on every node. With default dispatch,
# AVX-512 nodes and older nodes produced different CMA-ES trajectories
# (sizing_v1). AVX2 kernels reproduce the older nodes' results everywhere.
grep -qw avx2 /proc/cpuinfo || { echo 'Node lacks AVX2' >&2; exit 1; }
export OPENBLAS_CORETYPE=Haswell
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
device=cpu
if [[ "$variant" == tabpfn_attention ]]; then
    device=cuda
    token_file=/storage/brno2/home/furdav/.config/cmaes-v3/token
    if [[ ! -f "$token_file" || -L "$token_file" || ! -O "$token_file" || $(stat -c '%a' "$token_file") != 600 ]]; then
        echo 'Run bash ~/setup_v3_access.sh on MetaCentrum before submitting.' >&2
        exit 1
    fi
    mkdir -p "$TABPFN_MODEL_CACHE_DIR"
    nvidia-smi > "$out/nvidia-smi.txt"
fi
lscpu > "$out/lscpu.txt"

stage=source
mkdir "$SCRATCHDIR/source"
if git -C "$project" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$project" archive --format=tar "$commit" | tar -xf - -C "$SCRATCHDIR/source"
    printf 'existing clone: %s\n' "$project" > "$out/source_origin.txt"
else
    git -C "$SCRATCHDIR/source" init --quiet
    git -C "$SCRATCHDIR/source" fetch --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
    git -C "$SCRATCHDIR/source" checkout --detach "$commit"
    printf '%s\n' 'GitHub: vojtechblaha/CMA-ES' > "$out/source_origin.txt"
fi
printf '%s\n' "$commit" > "$out/source_commit.txt"
cd "$SCRATCHDIR/source"

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" --version > "$out/uv_version.txt"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
torch_index=https://download.pytorch.org/whl/cpu
[[ "$device" == cuda ]] && torch_index=https://download.pytorch.org/whl/cu121
"$uv" pip install --python "$py" --index-url "$torch_index" torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip install --python "$py" --no-deps pflacco==1.2.2
if [[ "$variant" == deepela_medium_50d_r10 ]]; then
    "$py" landscape_analysis/scripts/install_deepela_unified.py
fi
"$uv" pip freeze --python "$py" > "$out/packages.txt"

if [[ "$variant" == tabpfn_attention ]]; then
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
fi

args=(--output_dir "$out/artifacts" --experiment_name collect --dimension 5 --seed 42 --pop_size 10
      --function_id "$function_id" --prediction_target ranking --evolution_control top_fraction
      --generate_dataset --max_generations "$max_generations" --max_true_evals $((10 * max_generations))
      --device "$device" --no_coco_postprocessing)
if [[ "$variant" == matched ]]; then
    args+=(--model_type custom_pfn --collect_improvement_labels)
else
    args+=(--model_type tabpfn_v3 --feature_extractor "$variant" --landscape_project_dir "$PWD/landscape_analysis")
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
entry="$PWD/examples/run_coco_experiment.py"
cd "$out"
stage=collection
gpu_monitor=
if [[ "$device" == cuda ]]; then
    nvidia-smi --query-gpu=memory.used --format=csv -l 30 > gpu_mem.csv &
    gpu_monitor=$!
    disown
fi
# Instances are independent: run one per allocated CPU.
echo "parallel=$parallel" >> request.txt
run_instance() {
    local i=$1 start=$SECONDS
    local cmd=("$py" "$entry" "${args[@]}" --instances_start "$i" --instances_end "$i")
    local timer=()
    [[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "rss_i$i.txt")
    "${timer[@]}" "${cmd[@]}" > "collect_i$i.log" 2>&1
    test -s "artifacts/collect/f${function_id}_i${i}_d5_s42/dataset.jsonl"
    printf '%s\t%s\t%s\n' "$i" $((SECONDS - start)) "$(tail -1 "rss_i$i.txt" 2>/dev/null)" >> timings.raw
}
for ((i = 1; i <= instances_end; i++)); do
    printf '%q ' "$py" "$entry" "${args[@]}" --instances_start "$i" --instances_end "$i" >> commands.sh
    printf '\n' >> commands.sh
    while (( $(jobs -rp | wc -l) >= parallel )); do wait -n || true; done
    run_instance "$i" &
done
wait
[[ -n "$gpu_monitor" ]] && kill "$gpu_monitor" 2>/dev/null || true
{ printf 'instance\tseconds\tmax_rss_kb\n'; sort -n timings.raw; } > timings.tsv
# A failed instance writes no timing row.
(( $(wc -l < timings.raw) == instances_end )) || { echo 'Some instances failed' >&2; exit 1; }
du -sb artifacts > artifacts_bytes.txt
stage=completed
