$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $Root
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Expected Python virtual environment at $VenvPy"
    exit 1
}

$env:PYTHONPATH = $RepoRoot
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
if (-not $env:LOCALAPPDATA) { $env:LOCALAPPDATA = $env:TEMP }

$FrontendDist = Join-Path $Root "frontend\dist"
if (-not (Test-Path $FrontendDist)) {
    Write-Host "Building M8 frontend dist..."
    Push-Location (Join-Path $Root "frontend")
    npm run build
    Pop-Location
}

Write-Host "Starting M8 Standalone ALPR Server on http://127.0.0.1:8778 ..."
& $VenvPy -m uvicorn m8_standalone.api.app:app --host 127.0.0.1 --port 8778 --log-level info
