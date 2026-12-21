#!/bin/bash
#PBS -N feature_banks
#PBS -l select=1:ncpus=1:mem=4gb:scratch_local=20gb

# Build the precomputed V3 context bank of one feature variant (ela or
# deepela_medium_50d_r10) from the audited production corpus, then verify it
# fold by fold. Submit both steps with submit_feature_banks.sh:
#   build  (no array index): bank from all 480 runs -> .../<VARIANT>/build/attempt_*/precomputed/
#   verify (array index = held-out fold): raw loader versus that bank for all
#          three ranking losses -> .../<VARIANT>/verify/f<N>/attempt_*/parity.json

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=48607c37ee826b939b4b941cc30158a5c90009af
run=${RUN:-production_v1}
variant=${VARIANT:?Set VARIANT to ela or deepela_medium_50d_r10}
corpus=$project/results/production_corpus/$run/$variant
banks=$project/results/context_banks/$run/$variant
fold=${PBS_ARRAY_INDEX:-${FUNCTION_ID:-}}
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

if [[ -z "$fold" ]]; then base=$banks/build; else base=$banks/verify/f$fold; fi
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
printf 'run=%s\nvariant=%s\nheld_out_function=%s\n' "$run" "$variant" "${fold:-all}" > "$out/request.txt"

completed_attempt() {  # the single completed attempt under $1
    local found= attempt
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
if [[ -n "$fold" ]]; then
    build=$(completed_attempt "$banks/build")
    printf 'bank=%s\n' "$build/precomputed" >> "$out/request.txt"
fi
src="$SCRATCHDIR/bank_source"
mkdir "$src"
for f in {1..24}; do
    found=$(completed_attempt "$corpus/f$f")
    printf '%s\n' "$found" >> "$out/inputs.txt"
    cp -r "$found/artifacts/collect/." "$src/"
done
test "$(ls -d "$src"/f*_i*_d5_s42 | wc -l)" -eq 480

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

timer=()
[[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb.txt")
start=$SECONDS
if [[ -z "$fold" ]]; then
    stage=build
    cmd=("$py" scripts/local/build_context_banks.py "$src" "$out/precomputed")
    printf '%q ' "${cmd[@]}" > "$out/commands.sh"
    "${timer[@]}" "${cmd[@]}" > "$out/build.log" 2>&1
    grep -q '"status": "passed"' "$out/precomputed/build_report.json"
else
    stage=verify
    # Same parity check as build_context_banks.py --verify, for one held-out fold.
    "${timer[@]}" "$py" - "$src" "$build/precomputed" "$fold" "$out/parity.json" > "$out/verify.log" 2>&1 <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts/local")
from build_context_banks import verify
src, bank, fold, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
report = json.loads((bank / "build_report.json").read_text(encoding="utf-8"))
(entry,) = report["banks"]
checks = verify(src, bank / entry["path"], entry["metadata"], [fold])
out.write_text(json.dumps({"bank_sha256": entry["sha256"], "checks": checks}, indent=2) + "\n", encoding="utf-8")
print(f"f{fold}: {len(checks)} parity checks passed")
PY
fi
echo "$((SECONDS - start))" > "$out/seconds.txt"
stage=completed
