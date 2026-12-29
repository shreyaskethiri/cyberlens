param(
    [int]$BackendPort = 8775,
    [int]$UiDevPort = 5175,
    [switch]$DevFrontend,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$M5Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $M5Root
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PidDir = Join-Path $M5Root "workspace_data"
New-Item -ItemType Directory -Force -Path $PidDir | Out-Null

$env:PYTHONPATH = $RepoRoot
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"

# Ensure frontend production bundle exists when serving single-port mode
$DistIndex = Join-Path $M5Root "frontend\dist\index.html"
if (-not $DevFrontend -and -not (Test-Path $DistIndex)) {
    Write-Host "Building M5 React frontend production bundle..." -ForegroundColor Cyan
    Push-Location (Join-Path $M5Root "frontend")
    npm run build
    Pop-Location
}

Write-Host "Starting M5 Standalone FastAPI backend on http://127.0.0.1:$BackendPort ..." -ForegroundColor Cyan
$BackendLog = Join-Path $PidDir "m5_backend.log"
$BackendErr = Join-Path $PidDir "m5_backend.err.log"
$BackendProc = Start-Process -FilePath $Python `
    -ArgumentList "-m", "uvicorn", "m5_standalone.api.app:app", "--host", "127.0.0.1", "--port", "$BackendPort" `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $BackendLog `
    -RedirectStandardError $BackendErr `
    -PassThru

$Pids = @{ backend_pid = $BackendProc.Id; backend_port = $BackendPort }

if ($DevFrontend) {
    Write-Host "Starting Vite Dev UI on http://127.0.0.1:$UiDevPort ..." -ForegroundColor Cyan
    $UiProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "$UiDevPort" `
        -WorkingDirectory (Join-Path $M5Root "frontend") `
        -PassThru
    $Pids.frontend_pid = $UiProc.Id
    $Pids.frontend_port = $UiDevPort
}

$Pids | ConvertTo-Json | Set-Content (Join-Path $PidDir "m5_pids.json") -Encoding UTF8

# Wait for health check
$Url = "http://127.0.0.1:$BackendPort/api/health"
$Ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri $Url -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $Ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $Ready) {
    Write-Warning "M5 backend did not report healthy within 15s. Check $BackendErr"
} else {
    $TargetUi = if ($DevFrontend) { "http://127.0.0.1:$UiDevPort/" } else { "http://127.0.0.1:$BackendPort/" }
    Write-Host "M5 Standalone Ready -> $TargetUi" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $TargetUi
    }
}
