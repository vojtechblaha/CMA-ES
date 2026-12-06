#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

TORCH_FLAVOR="${TORCH_FLAVOR:-cu130}"   # cu130 | cpu
RECREATE="${RECREATE:-0}"

step() {
  echo
  echo "=================================================="
  echo "$1"
  echo "=================================================="
}

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

step "[1/10] Checking host prerequisites"
command -v python3 >/dev/null 2>&1 || fail "python3 was not found in PATH."
command -v git >/dev/null 2>&1 || fail "git is required (used to install the DeepELA extension)."

python3 - <<'PY'
import struct, sys
print(sys.executable)
print(sys.version)
assert sys.version_info[:2] == (3, 11), f"CPython 3.11 is required, found {sys.version.split()[0]}"
assert struct.calcsize("P") * 8 == 64, "64-bit Python is required"
PY

# This cluster exposes pip through the host interpreter as `python3 -m pip`.
python3 -m pip --version >/dev/null 2>&1 || fail "python3 -m pip is required on the host."

if [[ "$TORCH_FLAVOR" == "cu130" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA driver:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  else
    echo "WARNING: nvidia-smi was not found. CUDA PyTorch will still be installed; the final verifier will decide whether CUDA is usable."
  fi
fi

if [[ "$RECREATE" == "1" && -d venv ]]; then
  echo "Removing existing venv ..."
  rm -rf venv
fi

if [[ ! -x venv/bin/python3 ]]; then
  step "[2/10] Creating venv"
  # --without-pip is intentional: some HPC Python builds do not ship ensurepip.
  python3 -m venv --without-pip venv
else
  step "[2/10] Reusing existing venv"
  echo "Set RECREATE=1 for a clean reinstall."
fi

VENV_PY="$PWD/venv/bin/python3"
[[ -x "$VENV_PY" ]] || fail "venv/bin/python3 was not created."

# Install/bootstrap pip into the target venv using the host pip. This works even
# when the selected Python build has neither ensurepip nor pip inside the venv.
step "[3/10] Bootstrapping/updating pip tooling in venv"
python3 -m pip --python "$VENV_PY" install --upgrade pip setuptools wheel packaging

# From here on, do not activate the venv. Some HPC Python builds create
# minimal venvs without bin/activate. Execute the target interpreter directly.
"$VENV_PY" - <<'PY'
import struct, sys
print("venv python:", sys.executable)
assert sys.version_info[:2] == (3, 11)
assert struct.calcsize("P") * 8 == 64
PY
"$VENV_PY" -m pip --version

step "[4/10] Installing PyTorch"
case "$TORCH_FLAVOR" in
  cu130)
    "$VENV_PY" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.0+cu130'
    ;;
  cpu)
    "$VENV_PY" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.0'
    ;;
  *)
    fail "TORCH_FLAVOR must be 'cu130' or 'cpu' (got '$TORCH_FLAVOR')."
    ;;
esac

step "[5/10] Installing unified project dependencies"
"$VENV_PY" -m pip install -r requirements-unified.txt

step "[6/10] Installing pflacco 1.2.2"
"$VENV_PY" -m pip install --no-deps 'pflacco==1.2.2'

step "[7/10] Installing DeepELA extension"
"$VENV_PY" scripts/install_deepela_unified.py

step "[8/10] Installing CMA-ES-ADA editable package"
"$VENV_PY" -m pip install -e . --no-deps

step "[9/10] Verifying imports and registered approaches"
"$VENV_PY" scripts/verify_unified_environment.py

step "[10/10] Verifying requested device"
if [[ "$TORCH_FLAVOR" == "cu130" ]]; then
  "$VENV_PY" - <<'PY'
import torch
print("torch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA build was installed but torch.cuda.is_available() is False")
print("GPU:", torch.cuda.get_device_name(0))
PY
else
  "$VENV_PY" - <<'PY'
import torch
print("torch:", torch.__version__)
print("CPU installation OK")
PY
fi

chmod +x install-unified-linux.sh test-full-linux.sh 2>/dev/null || true

echo
echo "=================================================="
echo "Installation completed successfully"
echo "=================================================="
echo "Run project commands with:"
echo "  venv/bin/python3 ..."
echo "Activation is optional and not required by these scripts."
echo
echo "Full fail-fast integration test (functions 1, 5, 18):"
echo "  ./test-full-linux.sh"
