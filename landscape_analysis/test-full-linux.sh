#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

DEVICE="${DEVICE:-cuda}"
DIMENSION="${DIMENSION:-5}"
POINTS_PER_DIM="${POINTS_PER_DIM:-20}"
SEED="${SEED:-42}"
DEEPELA_HEAD_MODE="${DEEPELA_HEAD_MODE:-cartesian}"
ELA_N_JOBS="${ELA_N_JOBS:-}"
OVERWRITE_DATASETS="${OVERWRITE_DATASETS:-0}"

if [[ ! -x venv/bin/python3 ]]; then
  echo "ERROR: Missing venv/bin/python3. Run ./install-unified-linux.sh first." >&2
  exit 1
fi

VENV_PY="$PWD/venv/bin/python3"

if [[ "$DEVICE" == "cuda" ]]; then
  "$VENV_PY" - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: DEVICE=cuda but torch.cuda.is_available() is False")
print("GPU:", torch.cuda.get_device_name(0))
PY
fi

args=(main_full_integration_test.py
  --device "$DEVICE"
  --dimension "$DIMENSION"
  --points-per-dim "$POINTS_PER_DIM"
  --seed "$SEED"
  --function-ids 1 5 18
  --deepela-head-mode "$DEEPELA_HEAD_MODE")

if [[ -n "$ELA_N_JOBS" ]]; then args+=(--ela-n-jobs "$ELA_N_JOBS"); fi
if [[ "$OVERWRITE_DATASETS" == "1" ]]; then args+=(--overwrite-datasets); fi

exec "$VENV_PY" "${args[@]}"
