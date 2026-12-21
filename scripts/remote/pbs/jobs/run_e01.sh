#!/bin/bash
#PBS -N e01_opportunity
#PBS -l select=1:ncpus=1:mem=4gb:scratch_local=20gb
#PBS -l walltime=02:00:00

# E01 portfolio opportunity on the audited production corpus. Trajectories and
# ranking labels are identical across variants (audit), so one variant is read.
# Stage scripts/local/analyze_portfolio_opportunity.py into cluster_jobs/e01/ first.
# Submit: qsub run_e01.sh    (optional -v RUN=...,VARIANT=...)
# Output: results/e01/<RUN>/attempt_<jobid>.*/ with report.json, summary.csv,
#         per_function.csv and portfolio_opportunity.{png,pdf}

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
run=${RUN:-production_v1}
variant=${VARIANT:-deepela_medium_50d_r10}
corpus=$project/results/production_corpus/$run/$variant
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"

base=$project/results/e01/$run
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
printf 'run=%s\nvariant=%s\n' "$run" "$variant" > "$out/request.txt"

stage=copy_inputs
src="$SCRATCHDIR/corpus"
mkdir "$src"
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
    cp -r "$found/artifacts/collect/." "$src/"
done
test "$(ls -d "$src"/f*_i*_d5_s42 | wc -l)" -eq 480

# A real Git checkout: the analyzer records the commit and a clean-tree check.
stage=source
git -C "$SCRATCHDIR" init --quiet source
git -C "$SCRATCHDIR/source" fetch --quiet --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
git -C "$SCRATCHDIR/source" checkout --quiet --detach "$commit"
cd "$SCRATCHDIR/source"
# The pinned analyzer mis-orders tied objective values in its history check;
# overlay the fixed script (report.json then shows git_dirty=true and its sha256).
cp "$project/cluster_jobs/e01/analyze_portfolio_opportunity.py" scripts/local/
sha256sum scripts/local/analyze_portfolio_opportunity.py > "$out/analyzer.sha256"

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
"${timer[@]}" "$py" scripts/local/analyze_portfolio_opportunity.py \
    --corpus-root "$src" --output-dir "$SCRATCHDIR/e01" > "$out/analysis.log" 2>&1
echo "$((SECONDS - start))" > "$out/seconds.txt"
cp "$SCRATCHDIR/e01/"* "$out/"
stage=completed
