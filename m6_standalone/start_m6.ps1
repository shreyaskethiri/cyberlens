<#
.SYNOPSIS
    Launch Standalone M6 — Detail Restoration Backend & Workbench UI cleanly on port 8776 (Vite dev optional on 5176).
    strictly isolated from M5 (8775) and main Workbench (5173).
#>
param(
    [switch]$DevMode
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $VenvPython = "python"
}

$env:PYTHONPATH = $ProjectRoot
Write-Host "Starting Standalone M6 Detail Restoration Workbench on http://127.0.0.1:8776 ..." -ForegroundColor Cyan

$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "m6_standalone.api.app:app", "--host", "127.0.0.1", "--port", "8776" `
    -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Hidden

Set-Content -Path (Join-Path $PSScriptRoot "m6_backend.pid") -Value $BackendProc.Id

if ($DevMode) {
    $FrontendDir = Join-Path $PSScriptRoot "frontend"
    Write-Host "Starting M6 Vite Dev Server on http://127.0.0.1:5176 ..." -ForegroundColor Cyan
    $UiProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev" `
        -WorkingDirectory $FrontendDir -PassThru -WindowStyle Hidden
    Set-Content -Path (Join-Path $PSScriptRoot "m6_frontend.pid") -Value $UiProc.Id
    Write-Host "M6 Dev UI ready: http://127.0.0.1:5176  (API: http://127.0.0.1:8776)" -ForegroundColor Green
} else {
    Write-Host "M6 Workbench ready: http://127.0.0.1:8776" -ForegroundColor Green
}
