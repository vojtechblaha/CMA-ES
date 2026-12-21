#!/bin/bash
#PBS -N attention_banks
#PBS -l select=1:ncpus=1:mem=8gb:scratch_local=10gb
#PBS -l walltime=02:00:00

# Build and verify the precomputed V3 context bank of one attention fold from
# its completed run_attention_training.sh attempt. Submit all folds with:
#   qsub -J 1-24 run_attention_banks.sh        (or -v FUNCTION_ID=N for one)
# Output: results/context_banks/<RUN>/attention/f<N>/attempt_<jobid>.*/precomputed/
#         attention_context/<checkpoint sha256>/context_bank_v1.npz + build_report.json

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
run=${RUN:-production_v1}
fold=${PBS_ARRAY_INDEX:-${FUNCTION_ID:?Set FUNCTION_ID outside an array job}}
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

base="$project/results/context_banks/$run/attention/f$fold"
mkdir -p "$base"
out=$(mktemp -d "$base/attempt_${PBS_JOBID}.XXXXXX")
cp -- "$0" "$out/job.sh"
exec > "$out/job.log" 2>&1
stage=setup
trap 'rc=$?; printf "exit_code=%s\nstage=%s\n" "$rc" "$stage" > "$out/status.txt"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 TMPDIR="$SCRATCHDIR"
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv-python"
export OPENBLAS_CORETYPE=Haswell
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"

stage=inputs
found=
for attempt in "$project/results/attention_heads/$run/f$fold"/attempt_*; do
    if grep -qx 'exit_code=0' "$attempt/status.txt" && grep -qx 'stage=completed' "$attempt/status.txt"; then
        [[ -z "$found" ]] || { echo "f$fold: more than one completed head attempt" >&2; exit 1; }
        found=$attempt
    fi
done
[[ -n "$found" ]] || { echo "f$fold: no completed head attempt" >&2; exit 1; }
(cd "$found" && sha256sum -c models.sha256)
printf 'run=%s\nheld_out_function=%s\nhead_attempt=%s\n' "$run" "$fold" "$found" > "$out/request.txt"
# The builder needs one root holding models/ and attention_context/; link, do not copy.
src="$SCRATCHDIR/bank_source"
mkdir "$src"
ln -s "$found/models" "$src/models"
ln -s "$found/attention_context" "$src/attention_context"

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
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip freeze --python "$py" > "$out/packages.txt"

stage=build_and_verify
cmd=("$py" scripts/local/build_context_banks.py "$src" "$out/precomputed" --attention --verify)
printf '%q ' "${cmd[@]}" > "$out/commands.sh"
timer=()
[[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb.txt")
start=$SECONDS
"${timer[@]}" "${cmd[@]}" > "$out/build.log" 2>&1
echo "$((SECONDS - start))" > "$out/build_seconds.txt"
grep -q '"status": "passed"' "$out/precomputed/build_report.json"
stage=completed
