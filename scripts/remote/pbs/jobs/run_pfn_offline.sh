#!/bin/bash
#PBS -N pfn_offline
#PBS -l select=1:ncpus=8:mem=10gb:scratch_local=20gb
#PBS -l walltime=01:30:00

# Offline held-out evaluation of the 72 custom-PFN ranking checkpoints (E03) against
# SBS, the per-state oracle, a constant predictor and GREEDY. CPU inference only.
# Stage scripts/local/analyze_pfn_offline.py into cluster_jobs/pfn_offline/ first.
# Submit: qsub run_pfn_offline.sh    (optional -v RUN=...,CORPUS=...)
# Output: results/pfn_offline/<RUN>/attempt_<jobid>.*/ (pfn_offline.json, states.npz)

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=52daba44304607e9be6de843f21771472b656508
run=${RUN:-production_v2}
data_run=${CORPUS:-production_v1}
corpus=$project/results/production_corpus/$data_run/matched
models=$project/results/pfn_training/$run
greedy=$project/results/greedy/$data_run
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"

base=$project/results/pfn_offline/$run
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
printf 'run=%s\ncorpus=%s\nmodels=%s\n' "$run" "$corpus" "$models" > "$out/request.txt"
lscpu > "$out/lscpu.txt"

# Prints the only completed attempt in a folder; none or several is an error.
completed_attempt() {
    local attempt found=
    for attempt in "$1"/attempt_*; do
        if grep -qx 'exit_code=0' "$attempt/status.txt" && grep -qx 'stage=completed' "$attempt/status.txt"; then
            [[ -z "$found" ]] || { echo "$1: more than one completed attempt" >&2; return 1; }
            found=$attempt
        fi
    done
    [[ -n "$found" ]] || { echo "$1: no completed attempt" >&2; return 1; }
    printf '%s\n' "$found"
}

stage=copy_inputs
mkdir "$SCRATCHDIR/corpus" "$SCRATCHDIR/models"
for f in {1..24}; do
    data=$(completed_attempt "$corpus/f$f")
    trained=$(completed_attempt "$models/f$f")
    printf '%s\n%s\n' "$data" "$trained" >> "$out/inputs.txt"
    cp -r "$data/artifacts/collect/." "$SCRATCHDIR/corpus/"
    (cd "$trained" && sha256sum -c --quiet models.sha256)
    cat "$trained/models.sha256" >> "$out/models.sha256"
    cp "$trained/models/"*.pt "$SCRATCHDIR/models/"
done
test "$(ls -d "$SCRATCHDIR/corpus"/f*_i*_d5_s42 | wc -l)" -eq 480
test "$(ls "$SCRATCHDIR/models"/*.pt | wc -l)" -eq 72
greedy_report=$(completed_attempt "$greedy")/greedy.json
printf '%s\n' "$greedy_report" >> "$out/inputs.txt"

stage=source
git -C "$SCRATCHDIR" init --quiet source
git -C "$SCRATCHDIR/source" fetch --quiet --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
git -C "$SCRATCHDIR/source" checkout --quiet --detach "$commit"
cd "$SCRATCHDIR/source"
printf '%s\n' "$commit" > "$out/source_commit.txt"
# Newer than the pinned commit: the code the models were trained with, then the evaluation script.
overlay=$project/cluster_jobs/pfn_pilot_overlay
(cd "$overlay" && find . -type f | sort | xargs sha256sum) > "$out/overlay.sha256"
cp -r "$overlay/." .
cp "$project/cluster_jobs/pfn_offline/analyze_pfn_offline.py" scripts/local/
sha256sum scripts/local/analyze_pfn_offline.py > "$out/analyzer.sha256"

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip freeze --python "$py" > "$out/packages.txt"

stage=analysis
timer=()
[[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb.txt")
start=$SECONDS
"${timer[@]}" "$py" scripts/local/analyze_pfn_offline.py --corpus-root "$SCRATCHDIR/corpus" \
    --models-root "$SCRATCHDIR/models" --greedy "$greedy_report" --output-dir "$out" \
    --workers "${PBS_NCPUS:-${NCPUS:-1}}" > "$out/analysis.log" 2>&1
echo "$((SECONDS - start))" > "$out/seconds.txt"
stage=completed
