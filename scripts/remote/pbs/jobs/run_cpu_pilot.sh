#!/bin/bash
#PBS -N Ranking_CPU_Pilot
#PBS -l select=1:ncpus=2:mem=16gb:scratch_local=10gb
#PBS -l walltime=01:00:00

# One bounded E00 matched-target + E01 job. SOURCE_DIR is an isolated Git
# snapshot; OUTPUT_DIR is a newly created persistent destination.
set -euo pipefail
: "${SOURCE_DIR:?Set SOURCE_DIR to the staged Git snapshot}"
: "${SOURCE_COMMIT:?Set SOURCE_COMMIT to its full commit hash}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a fresh persistent directory}"
: "${SIF_PATH:?Set SIF_PATH to the existing research container}"
: "${SCRATCHDIR:?Run this script as a PBS compute job}"

[[ -d "$OUTPUT_DIR" && -r "$SIF_PATH" && -d "$SOURCE_DIR/.git" ]]
[[ "$(git -C "$SOURCE_DIR" rev-parse HEAD)" == "$SOURCE_COMMIT" ]]
[[ -z "$(git -C "$SOURCE_DIR" status --porcelain)" ]]
[[ ! -e "$OUTPUT_DIR/matched" && ! -e "$OUTPUT_DIR/e01" && ! -e "$OUTPUT_DIR/job_status.json" ]]
(set -o noclobber; : > "$OUTPUT_DIR/.started")

stage=setup
finish() {
    result=$?
    trap - EXIT INT TERM
    set +e
    copy_failed=0
    for folder in matched e01; do
        if [[ -d "$SCRATCHDIR/$folder" ]]; then
            cp -a "$SCRATCHDIR/$folder" "$OUTPUT_DIR/" || copy_failed=1
        fi
    done
    if [[ "$result" -eq 0 && "$copy_failed" -ne 0 ]]; then result=74; fi
    python3 - "$OUTPUT_DIR/job_status.json" "$result" "$stage" "$SOURCE_COMMIT" <<'PY'
import json, os, socket, sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "exit_code": int(sys.argv[2]), "last_stage": sys.argv[3], "source_commit": sys.argv[4],
    "pbs_job_id": os.environ.get("PBS_JOBID"), "hostname": socket.gethostname(),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "requested_resources": {"cpus": 2, "ram_gb": 16, "scratch_gb": 10, "wall_hours": 1},
}, indent=2) + "\n")
PY
    status_result=$?
    if [[ "$result" -eq 0 && "$status_result" -ne 0 ]]; then result=74; fi
    exit "$result"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export SINGULARITYENV_CMAES_SOURCE_COMMIT="$SOURCE_COMMIT"
export SINGULARITYENV_CMAES_SOURCE_DIRTY=0
export TMPDIR="$SCRATCHDIR" PIP_CACHE_DIR="$SCRATCHDIR/pip-cache"

mkdir "$SCRATCHDIR/source"
cp -a "$SOURCE_DIR/." "$SCRATCHDIR/source/"
cd "$SCRATCHDIR/source"
git rev-parse HEAD > "$OUTPUT_DIR/source_commit.txt"
git status --porcelain > "$OUTPUT_DIR/source_status.txt"
uname -a > "$OUTPUT_DIR/uname.txt"
lscpu > "$OUTPUT_DIR/cpu.txt"
sha256sum "$SIF_PATH" > "$OUTPUT_DIR/container.sha256"

# The old container has torch 2.1.2. A clean venv prevents it leaking into this
# pilot, whose project minimum is torch 2.5.1. Keep all installs on the compute node.
stage=runtime_install
singularity exec "$SIF_PATH" python -m venv "$SCRATCHDIR/venv"
pilot_python="$SCRATCHDIR/venv/bin/python"
singularity exec "$SIF_PATH" "$pilot_python" -m pip install --no-cache-dir pip==25.3
singularity exec "$SIF_PATH" "$pilot_python" -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
singularity exec "$SIF_PATH" "$pilot_python" -m pip install --no-cache-dir -r requirements-cpu-pilot.txt
singularity exec "$SIF_PATH" "$pilot_python" -m pip install --no-deps --no-build-isolation -e .
singularity exec "$SIF_PATH" "$pilot_python" -m pip freeze > "$OUTPUT_DIR/runtime-freeze.txt"
singularity exec "$SIF_PATH" "$pilot_python" -c \
    'import cma, cocoex, numpy, sklearn, torch, matplotlib; assert torch.__version__.startswith("2.5.1"); print("CPU runtime preflight passed")'

stage=matched_controls
singularity exec "$SIF_PATH" "$pilot_python" scripts/local/run_matched_controls_pilot.py \
    --output-dir "$SCRATCHDIR/matched"

stage=portfolio_opportunity
singularity exec "$SIF_PATH" "$pilot_python" -m pytest -q tests/test_provenance.py tests/test_portfolio_opportunity.py
singularity exec "$SIF_PATH" "$pilot_python" scripts/local/analyze_portfolio_opportunity.py \
    --corpus-root "$SCRATCHDIR/matched/artifacts/e00_matched_train" \
    --output-dir "$SCRATCHDIR/e01"
stage=completed
