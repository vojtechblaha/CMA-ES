#!/bin/bash
#PBS -N online_eval

# Online CMA-ES runs of every selector on one BBOB function (E02 baselines, GREEDY, E03 PFN).
# Submit with submit_online.sh. Methods run in parallel, one CPU each.
# METHODS ("+"-joined): cmaes, fixed_<surrogate>, round_robin, random_<seed>, greedy_<metric>,
#   pfn_<metric>. GREEDY windows come from the offline report, PFN models from MODELS; both are
#   the ones selected or trained without this function.
# Changed code comes from cluster_jobs/online_overlay/.
# Output: results/online/<RUN>/f<N>/attempt_<jobid>.*/ with <method>.tar.gz (generation logs, run
#   summaries, COCO exdata), <method>.log and usage.tsv (method, wall s, CPU s, peak RSS kB)

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=52daba44304607e9be6de843f21771472b656508
run=${RUN:?Submit with submit_online.sh}
fold=${PBS_ARRAY_INDEX:-${FUNCTION_ID:?Set FUNCTION_ID outside an array job}}
instances=${INSTANCES:?}
methods=${METHODS:?}
budget=${BUDGET:-1000}
models=$project/results/pfn_training/${MODELS:-production_v2}/f$fold
greedy=$project/results/greedy/production_v1
cpus=${PBS_NCPUS:-${NCPUS:-1}}
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

base=$project/results/online/$run/f$fold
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
printf 'run=%s\nfunction=%s\ninstances=%s\nbudget=%s\nmethods=%s\nmodels=%s\ncpus=%s\n' \
    "$run" "$fold" "$instances" "$budget" "$methods" "$models" "$cpus" > "$out/request.txt"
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
mkdir "$SCRATCHDIR/models" "$SCRATCHDIR/runs"
trained=$(completed_attempt "$models")
(cd "$trained" && sha256sum -c --quiet models.sha256)
cp "$trained/models/"*.pt "$SCRATCHDIR/models/"
greedy_report=$(completed_attempt "$greedy")/greedy.json
printf '%s\n%s\n' "$trained" "$greedy_report" > "$out/inputs.txt"

stage=source
git -C "$SCRATCHDIR" init --quiet source
git -C "$SCRATCHDIR/source" fetch --quiet --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
git -C "$SCRATCHDIR/source" checkout --quiet --detach "$commit"
cd "$SCRATCHDIR/source"
printf '%s\n' "$commit" > "$out/source_commit.txt"
# Committed changes newer than the pinned commit; their hashes are recorded with the results.
overlay=$project/cluster_jobs/online_overlay
(cd "$overlay" && find . -type f | sort | xargs sha256sum) > "$out/overlay.sha256"
cp -r "$overlay/." .

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip freeze --python "$py" > "$out/packages.txt"

stage=runs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$py" - "$greedy_report" "$fold" > "$out/greedy_windows.tsv" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1], encoding="utf-8"))["per_function"]:
    if row["function_id"] == int(sys.argv[2]):
        print(row["metric"], row["chosen_k"], sep="\t")
PY
test "$(wc -l < "$out/greedy_windows.tsv")" -eq 3

run_method() {
    set -euo pipefail
    local method=$1 control=top_fraction metric=kendall window options=()
    case $method in
        cmaes) control=all options=(--fixed_surrogate lq_linear) ;;  # every point is truly evaluated
        fixed_*) options=(--fixed_surrogate "${method#fixed_}") ;;
        round_robin) options=(--selection_policy round_robin) ;;
        random_*) options=(--selection_policy uniform_random --selector_seed "${method#random_}") ;;
        greedy_*)
            metric=${method#greedy_}
            window=$(awk -v m="$metric" '$1 == m {print $2}' "$out/greedy_windows.tsv")
            options=(--selection_policy greedy --greedy_window "${window:?No window for $metric}")
            ;;
        pfn_*) metric=${method#pfn_} ;;
        *) echo "Unknown method: $method" >&2; return 1 ;;
    esac
    # Own folder per method: COCO writes exdata/ into the working directory.
    local folder=$SCRATCHDIR/runs/$method
    mkdir -p "$folder/$method"
    cd "$folder"
    [[ $method != pfn_* ]] || ln -s "$SCRATCHDIR/models" "$method/models"
    local cmd=("$py" "$SCRATCHDIR/source/examples/run_coco_experiment.py" --output_dir . --experiment_name "$method"
        --prediction_target ranking --ranking_metric "$metric" --evolution_control "$control"
        --function_id "$fold" --dimension 5 --instances_start "${instances%-*}" --instances_end "${instances#*-}"
        --seed 42 --sigma0 2 --pop_size 10 --warmup_true_evals 100 --max_generations 10000
        --max_true_evals "$budget" --device cpu --no_coco_postprocessing "${options[@]}")
    printf '%q ' "${cmd[@]}" > command.txt
    local timer=()
    [[ ! -x /usr/bin/time ]] || timer=(/usr/bin/time -f '%e\t%U\t%M' -o usage.txt)
    "${timer[@]}" "${cmd[@]}" > "$out/$method.log" 2>&1
    test "$(grep -c '^run=' "$out/$method.log")" -eq $((${instances#*-} - ${instances%-*} + 1))
    [[ ! -f usage.txt ]] || printf '%s\t%s\n' "$method" "$(cat usage.txt)" >> "$out/usage.tsv"
    tar czf "$out/$method.tar.gz" --exclude=models .
}
export -f run_method
export SCRATCHDIR out py fold instances budget
start=$SECONDS
# xargs runs every method and exits nonzero if any of them failed.
tr '+' '\n' <<< "$methods" | xargs -P "$cpus" -I{} bash -c 'run_method "$1"' _ {}
echo "$((SECONDS - start))" > "$out/seconds.txt"
test "$(ls "$out"/*.tar.gz | wc -l)" -eq "$(tr '+' '\n' <<< "$methods" | sort -u | wc -l)"
stage=completed
