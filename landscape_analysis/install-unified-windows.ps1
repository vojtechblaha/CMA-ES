param(
  [ValidateSet("cu130", "cpu")]
  [string]$Torch = "cu130",
  [switch]$Recreate
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Run-Step {
  param(
    [Parameter(Mandatory=$true)][string]$Name,
    [Parameter(Mandatory=$true)][scriptblock]$Command
  )
  Write-Host ""
  Write-Host "=================================================="
  Write-Host $Name
  Write-Host "=================================================="
  & $Command
  if ($LASTEXITCODE -ne 0) {
    throw "$Name failed with exit code $LASTEXITCODE"
  }
}

Write-Host "CMA-ES-ADA unified Windows installer"
Write-Host "Project: $PSScriptRoot"
Write-Host "Virtual environment: venv"
Write-Host "PyTorch flavor: $Torch"

# Intentionally use the Python command from the current PowerShell session.
# This avoids the Windows py launcher and all registry/path auto-detection.
Run-Step "[1/9] Checking Python 3.11 x64" {
  python -c "import sys,struct; print(sys.executable); print(sys.version); assert sys.version_info[:2] == (3,11), 'Python 3.11 is required'; assert struct.calcsize('P')*8 == 64, '64-bit Python is required'"
}

if ($Recreate -and (Test-Path -LiteralPath "venv")) {
  Write-Host "Removing existing venv ..."
  Remove-Item -LiteralPath "venv" -Recurse -Force
}

if (-not (Test-Path -LiteralPath "venv\Scripts\python.exe")) {
  Run-Step "[2/9] Creating venv" {
    python -m venv venv
  }
} else {
  Write-Host ""
  Write-Host "[2/9] Existing venv found; reusing it. Use -Recreate for a clean install."
}

$PY = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PY)) {
  throw "venv was not created correctly: $PY is missing"
}

Run-Step "[3/9] Updating pip tooling" {
  & $PY -m pip install --upgrade pip setuptools wheel packaging
}

if ($Torch -eq "cu130") {
  Run-Step "[4/9] Installing PyTorch CUDA 13.0" {
    & $PY -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.0+cu130"
  }
} else {
  Run-Step "[4/9] Installing CPU PyTorch" {
    & $PY -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0"
  }
}

Run-Step "[5/9] Installing unified project dependencies" {
  & $PY -m pip install -r requirements-unified.txt
}

# pflacco 1.2.2 declares old scipy/pandas/sklearn upper bounds.  We install the
# runtime stack explicitly above and then install pflacco itself without asking
# pip to replace that stack.
Run-Step "[6/9] Installing pflacco 1.2.2" {
  & $PY -m pip install --no-deps "pflacco==1.2.2"
}

Run-Step "[7/9] Installing DeepELA extension" {
  & $PY scripts\install_deepela_unified.py
}

Run-Step "[8/9] Installing CMA-ES-ADA editable package" {
  & $PY -m pip install -e . --no-deps
}

Run-Step "[9/9] Verifying the unified environment" {
  & $PY scripts\verify_unified_environment.py
}

Write-Host ""
Write-Host "=================================================="
Write-Host "Installation completed successfully"
Write-Host "=================================================="
Write-Host "Activate with:"
Write-Host "  .\venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Then you can run, for example:"
Write-Host "  python main_generate_dataset.py --help"
Write-Host "  python main_probe.py --help"
Write-Host "  python main_run_matrix.py --help"
