param(
    [ValidateSet("cuda", "cpu")]
    [string]$Device = "cuda",
    [int]$Dimension = 5,
    [int]$PointsPerDim = 20,
    [int]$Seed = 42,
    [int]$ElaNJobs = 0,
    [switch]$OverwriteDatasets,
    [ValidateSet("cartesian", "paired")]
    [string]$DeepElaHeadMode = "cartesian"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Missing venv\Scripts\python.exe. Run .\install-unified-windows.ps1 -Torch cu130 first."
}

$argsList = @(
    "main_full_integration_test.py",
    "--device", $Device,
    "--dimension", "$Dimension",
    "--points-per-dim", "$PointsPerDim",
    "--seed", "$Seed",
    "--function-ids", "1", "5", "18",
    "--deepela-head-mode", $DeepElaHeadMode
)
if ($ElaNJobs -gt 0) { $argsList += @("--ela-n-jobs", "$ElaNJobs") }
if ($OverwriteDatasets) { $argsList += "--overwrite-datasets" }

& $Python @argsList
if ($LASTEXITCODE -ne 0) {
    throw "FULL INTEGRATION TEST FAILED with exit code $LASTEXITCODE"
}
