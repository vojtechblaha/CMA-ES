#!/bin/bash
#PBS -N pfn_pilot

# E03 input-design pilot: four PFN input variants x two development splits, Kendall loss.
# Array index 1-8 = (raw, scaled, recent, both) x (A, B). Each model is trained without its
# split's five functions (scripts/local/analyze_pfn_pilot.py) and scored on them.
# Submit with submit_pfn_pilot.sh. Changed code comes from cluster_jobs/pfn_pilot_overlay/.
# Output: results/pfn_pilot/<RUN>/<variant>_<split>/attempt_<jobid>.*/ (states.npz, models/, train.log)

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=52daba44304607e9be6de843f21771472b656508
run=${RUN:-production_v1}
corpus=$project/results/production_corpus/${CORPUS:-production_v1}/matched
epochs=${EPOCHS:-25}
index=${PBS_ARRAY_INDEX:?Submit as an array job}
variants=(raw scaled recent both)
variant=${variants[$(((index - 1) / 2))]}
if ((index % 2)); then split=A; development=" 3 8 12 17 22 "; else split=B; development=" 2 7 11 16 21 "; fi
flags=()
[[ "$variant" == scaled || "$variant" == both ]] && flags+=(--pfn_scale_inputs)
[[ "$variant" == recent || "$variant" == both ]] && flags+=(--pfn_recent_losses)
held_out=${development# }
held_out=${held_out%% *}  # only labels the checkpoint; the whole split is absent from training
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"
# Array-job scratch paths contain "[N]", which glob() reads as a pattern.
scratch_link=$(mktemp -d /tmp/cmaes.XXXXXX)
ln -s "$SCRATCHDIR" "$scratch_link/s"
SCRATCHDIR=$scratch_link/s

base=$project/results/pfn_pilot/$run/${variant}_$split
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
printf 'run=%s\nvariant=%s\nsplit=%s\ndevelopment=%s\nepochs=%s\ncorpus=%s\n' \
    "$run" "$variant" "$split" "$development" "$epochs" "$corpus" > "$out/request.txt"
nvidia-smi > "$out/nvidia-smi.txt"
lscpu > "$out/lscpu.txt"

stage=copy_inputs
root="$SCRATCHDIR/out/corpus"
validation="$SCRATCHDIR/validation"
mkdir -p "$root" "$validation"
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
    if [[ "$development" == *" $f "* ]]; then target=$validation; else target=$root; fi
    cp -r "$found/artifacts/collect/." "$target/"
done
test "$(ls -d "$root"/f*_i*_d5_s42 | wc -l)" -eq 380
test "$(ls -d "$validation"/f*_i*_d5_s42 | wc -l)" -eq 100

stage=source
git -C "$SCRATCHDIR" init --quiet source
git -C "$SCRATCHDIR/source" fetch --quiet --depth 1 https://github.com/vojtechblaha/CMA-ES.git "$commit"
git -C "$SCRATCHDIR/source" checkout --quiet --detach "$commit"
printf '%s\n' "$commit" > "$out/source_commit.txt"
cd "$SCRATCHDIR/source"
# Committed changes newer than the pinned commit; their hashes are recorded with the results.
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
cmd=("$py" examples/run_coco_experiment.py --output_dir "$SCRATCHDIR/out" --experiment_name corpus
     --prediction_target ranking --ranking_metric kendall --evolution_control top_fraction
     --train_decision_model --function_id "$held_out" --dimension 5 --seed 42
     --train_epochs "$epochs" --train_batch_size 32 --train_lr 0.001 --train_weight_decay 0.00001
     --train_hidden_dim 128 --train_shuffle_buffer 10000 --train_steps_per_epoch 10000
     --train_cache_samples --device cuda "${flags[@]}")
printf '%q ' "${cmd[@]}" > "$out/commands.sh"
timer=()
[[ -x /usr/bin/time ]] && timer=(/usr/bin/time -f '%M' -o "$out/max_rss_kb.txt")
start=$SECONDS
PYTHONUNBUFFERED=1 "${timer[@]}" "${cmd[@]}" 2>&1 |
    while IFS= read -r line; do printf '%(%F %T)T %s\n' -1 "$line"; done > "$out/train.log"
printf 'training\t%s\n' "$((SECONDS - start))" > "$out/seconds.tsv"
cp "$root/models/"*.pt "$out/models/"
(cd "$out" && sha256sum models/*.pt > models.sha256)

stage=scoring
start=$SECONDS
"$py" scripts/local/analyze_pfn_pilot.py score --corpus-root "$validation" --checkpoint "$root/models/"*.pt \
    --split "$split" --output "$out/states.npz" --device cuda > "$out/score.log" 2>&1
printf 'scoring\t%s\n' "$((SECONDS - start))" >> "$out/seconds.tsv"
stage=completed
