#!/bin/bash
#PBS -N pfn_training

# Train custom-PFN selectors for one held-out function (E03 ranking, E04 matched
# improvement) on the audited matched corpus, which holds ranking and improvement
# labels for identical states. Submit with submit_pfn_training.sh (sets the
# gpu_cap filter, which a #PBS header cannot express).
# TARGETS: target:metric pairs joined by "+", default the three ranking losses;
#          e.g. "improvement_bce:kendall+improvement_mse:kendall" for E04.
# Inputs: scaled inputs plus recent surrogate losses, the design selected by the E03 pilot
#         (run_pfn_pilot.sh). Runs before it (production_v1) used raw inputs.
# Output: results/pfn_training/<RUN>/f<N>/attempt_<jobid>.*/ with models/*.pt,
#         train_<target>_<metric>.log (timestamped) and seconds per target.

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=52daba44304607e9be6de843f21771472b656508
run=${RUN:-production_v1}
corpus=$project/results/production_corpus/${CORPUS:-production_v1}/matched
epochs=${EPOCHS:-25}
targets=${TARGETS:-ranking:kendall+ranking:weighted_kendall+ranking:ndcg}
fold=${PBS_ARRAY_INDEX:-${FUNCTION_ID:?Set FUNCTION_ID outside an array job}}
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

base=$project/results/pfn_training/$run/f$fold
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
printf 'run=%s\nheld_out_function=%s\nepochs=%s\ntargets=%s\ncorpus=%s\n' \
    "$run" "$fold" "$epochs" "$targets" "$corpus" > "$out/request.txt"
nvidia-smi > "$out/nvidia-smi.txt"
lscpu > "$out/lscpu.txt"

stage=copy_inputs
root="$SCRATCHDIR/out/corpus"
mkdir -p "$root"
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
    cp -r "$found/artifacts/collect/." "$root/"
done
test "$(ls -d "$root"/f*_i*_d5_s42 | wc -l)" -eq 480

stage=source
git -C "$SCRATCHDIR" init --quiet source
git -C "$SCRATCHDIR/source" fetch --quiet --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
git -C "$SCRATCHDIR/source" checkout --quiet --detach "$commit"
printf '%s\n' "$commit" > "$out/source_commit.txt"
cd "$SCRATCHDIR/source"
# Committed changes newer than the pinned commit: the exact code the pilot ran. Required,
# because the pinned commit lacks the input options; hashes are recorded with the results.
overlay=$project/cluster_jobs/pfn_pilot_overlay
(cd "$overlay" && find . -type f | sort | xargs sha256sum) > "$out/overlay.sha256"
cp -r "$overlay/." .

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip freeze --python "$py" > "$out/packages.txt"
"$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'

stage=training
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out/models"
for spec in ${targets//+/ }; do
    target=${spec%%:*} metric=${spec##*:}
    cmd=("$py" examples/run_coco_experiment.py --output_dir "$SCRATCHDIR/out" --experiment_name corpus
         --prediction_target "$target" --ranking_metric "$metric" --evolution_control top_fraction
         --train_decision_model --function_id "$fold" --dimension 5 --seed 42
         --train_epochs "$epochs" --train_batch_size 32 --train_lr 0.001 --train_weight_decay 0.00001
         --train_hidden_dim 128 --train_shuffle_buffer 10000 --train_steps_per_epoch 10000 --device cuda
         --pfn_scale_inputs --pfn_recent_losses)
    [[ "${CACHE:-1}" == 1 ]] && cmd+=(--train_cache_samples)
    printf '%q ' "${cmd[@]}" >> "$out/commands.sh"
    printf '\n' >> "$out/commands.sh"
    timer=()
    [[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb_${target}_${metric}.txt")
    start=$SECONDS
    PYTHONUNBUFFERED=1 "${timer[@]}" "${cmd[@]}" 2>&1 |
        while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "$line"; done > "$out/train_${target}_${metric}.log"
    printf '%s\t%s\t%s\n' "$target" "$metric" "$((SECONDS - start))" >> "$out/seconds.tsv"
    cp "$root/models/"*.pt "$out/models/"
done
(cd "$out" && sha256sum models/*.pt > models.sha256)
stage=completed
