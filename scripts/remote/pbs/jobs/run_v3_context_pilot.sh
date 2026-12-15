#!/bin/bash
#PBS -N V3_context_pilot
#PBS -l select=1:ncpus=4:ngpus=1:gpu_mem=8gb:mem=24gb:scratch_local=30gb
#PBS -l walltime=04:00:00

set -euo pipefail
umask 077
project=/storage/brno2/home/furdav/CMA-ES
commit=3c2209aa11f8001f54b0feeb1b5d070d1f205a09
extractor=${EXTRACTOR:-ela}
bank_pilot=${BANK_PILOT:-0}
case "$extractor" in
    ela|deepela_medium_50d_r10|tabpfn_attention) ;;
    *) echo "Invalid EXTRACTOR: $extractor" >&2; exit 2 ;;
esac
: "${SCRATCHDIR:?Run on a PBS compute node}"
: "${PBS_JOBID:?Run on a PBS compute node}"

base="$project/results/cluster_pilots/v3_context1000"
if [[ "$bank_pilot" == 1 ]]; then
    case "$extractor" in
        ela) prior="$base/ela_26519930.pbs-m1.metacentrum.cz.oPGF6r" ;;
        deepela_medium_50d_r10) prior="$base/deepela_medium_50d_r10_26520473.pbs-m1.metacentrum.cz.NCVerN" ;;
        tabpfn_attention) prior="$base/tabpfn_attention_26520474.pbs-m1.metacentrum.cz.Q6Nz0U" ;;
    esac
    base="$project/results/cluster_pilots/v3_precomputed1000"
fi
mkdir -p "$base"
out=$(mktemp -d "$base/${extractor}_${PBS_JOBID}.XXXXXX")
echo "Persistent output: $out"
cp -- "$0" "$out/job.sh"
exec > "$out/job.log" 2>&1
stage=setup
trap 'rc=$?; printf "exit_code=%s\nstage=%s\n" "$rc" "$stage" > "$out/status.txt"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

export TABPFN_NO_BROWSER=1
export TABPFN_MODEL_CACHE_DIR="$SCRATCHDIR/tabpfn-models"
export HF_HOME="$SCRATCHDIR/hf-cache" XDG_CACHE_HOME="$SCRATCHDIR/cache" TMPDIR="$SCRATCHDIR"
unset TABPFN_TOKEN
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
export UV_CACHE_DIR="$SCRATCHDIR/uv-cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv-python"
token_file=/storage/brno2/home/furdav/.config/cmaes-v3/token
if [[ ! -f "$token_file" || -L "$token_file" || ! -O "$token_file" || $(stat -c '%a' "$token_file") != 600 ]]; then
    echo 'Run bash ~/setup_v3_access.sh on MetaCentrum before submitting.' >&2
    exit 1
fi
mkdir -p "$TABPFN_MODEL_CACHE_DIR"
nvidia-smi > "$out/nvidia-smi.txt"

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
if [[ "$bank_pilot" == 1 ]]; then
    stage=bank_source_patch
    # PBS can set HOME to a different storage volume on each compute node.
    cp -- "$project/cluster_jobs/cmaes-context-bank.patch" "$out/source.patch"
    git apply --check "$out/source.patch"
    git apply "$out/source.patch"
    (cd "$out" && sha256sum source.patch > source_patch.sha256)
fi

stage=runtime_install
curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SCRATCHDIR/bin" sh
uv="$SCRATCHDIR/bin/uv"
"$uv" --version > "$out/uv_version.txt"
"$uv" venv --python 3.11 "$SCRATCHDIR/venv"
py="$SCRATCHDIR/venv/bin/python"
"$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 torchvision==0.20.1
"$uv" pip install --python "$py" -r requirements-tabpfn-v3.txt -e .
"$uv" pip install --python "$py" --no-deps pflacco==1.2.2
if [[ "$extractor" == deepela_medium_50d_r10 ]]; then
    "$py" landscape_analysis/scripts/install_deepela_unified.py
fi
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

common=(--output_dir "$out/artifacts" --dimension 5 --instances_start 1 --instances_end 1
        --seed 42 --pop_size 10 --model_type tabpfn_v3 --prediction_target ranking
        --feature_extractor "$extractor" --evolution_control top_fraction --device cuda
        --landscape_project_dir "$PWD/landscape_analysis" --no_coco_postprocessing)
run() {
    local name=$1
    shift
    printf '%q ' "$py" "$entry" "${common[@]}" "$@" >> "$out/commands.sh"
    printf '\n' >> "$out/commands.sh"
    "$py" "$entry" "${common[@]}" "$@" > "$out/$name.log" 2>&1
}

# Keep COCO observer files on persistent storage too.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
entry="$PWD/examples/run_coco_experiment.py"
context_args=(--context_experiment bank)
if [[ "$bank_pilot" == 1 ]]; then
    stage=precomputed_bank_build
    grep -qx 'exit_code=0' "$prior/status.txt"
    grep -qx 'stage=completed' "$prior/status.txt"
    bank_args=(--verify)
    if [[ "$extractor" == tabpfn_attention ]]; then
        bank_args+=(--attention)
    fi
    printf '%q ' "$py" "$PWD/scripts/local/build_context_banks.py" "$prior/artifacts/bank" \
        "$out/precomputed" "${bank_args[@]}" >> "$out/commands.sh"
    printf '\n' >> "$out/commands.sh"
    "$py" "$PWD/scripts/local/build_context_banks.py" "$prior/artifacts/bank" "$out/precomputed" \
        "${bank_args[@]}" > "$out/bank_build.log" 2>&1
    context_args=(--context_experiment "$prior/artifacts/bank" --precomputed_context_root "$out/precomputed")
else
    cd "$out"
    stage=collection
    for f in {1..24}; do
        run "collect_f$f" --experiment_name bank --function_id "$f" \
            --generate_dataset --max_generations 60 --max_true_evals 600
    done
    stage=training
    if [[ "$extractor" == tabpfn_attention ]]; then
        for f in {1..24}; do
            run "train_f$f" --experiment_name bank --function_id "$f" --train_decision_model \
                --train_epochs 1 --train_steps_per_epoch 1 --train_batch_size 2 --attention_features 64
        done
    fi
fi

cd "$out"
stage=evaluation
for f in {1..24}; do
    run "evaluate_f$f" --experiment_name online_kendall "${context_args[@]}" \
        --function_id "$f" --ranking_metric kendall --context_size 1000 --tabpfn_estimators 2 \
        --warmup_true_evals 100 --max_generations 11 --max_true_evals 105
    "$py" - "$f" <<'PY'
import json
import math
import sys
from pathlib import Path

f = int(sys.argv[1])
d = Path("artifacts/online_kendall") / f"f{f}_i1_d5_s42"
rows = [json.loads(s) for s in (d / "generation_logs.jsonl").read_text().splitlines()]
assert len(rows) == 11 and [r["num_true_evals"] for r in rows] == [10] * 10 + [5]
assert all(r["metadata"]["decision_metadata"].get("warmup") for r in rows[:10])
decision = rows[-1]["metadata"]["decision_metadata"]
neighbors = decision["context_records"]
assert decision["context_count"] == len(neighbors) == 1000
assert decision["excluded_function"] == f and all(r["function_id"] != f for r in neighbors)
assert len({(r["run_id"], r["generation_index"]) for r in neighbors}) == 1000
loss = decision["predicted_distances"]
assert len(loss) == 5 and all(math.isfinite(x) for x in loss.values())
assert rows[-1]["surrogate_name"] == min(loss, key=loss.get)
with Path("context_checks.jsonl").open("a", encoding="utf-8") as file:
    file.write(json.dumps({"held_out": f, "context_count": 1000,
                           "pool_size": decision["context_pool_size"], "true_evals": 105}) + "\n")
PY
done
stage=completed
