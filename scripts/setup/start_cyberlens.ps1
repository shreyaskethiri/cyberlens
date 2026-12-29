# CYBERLENS 04_START_CYBERLENS.ps1 -- Safe Application Launcher
[CmdletBinding(PositionalBinding=$false)]
param(
    [int]$Port = 8765,
    [switch]$NoBrowser,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$UnusedArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$WorkspaceDir = Join-Path $ProjectRoot "forensic_workbench\workspace"
$LogsDir = Join-Path $WorkspaceDir "logs"
$PidFile = Join-Path $WorkspaceDir "cyberlens_server.pid"
$Url = "http://127.0.0.1:$Port"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Host "[FAIL] Virtual environment missing at $VenvPy. Run 02_INSTALL.bat first." -ForegroundColor Red
    exit 1
}

# Check if CYBERLENS is already running cleanly on target port
try {
    $ov = Invoke-WebRequest -Uri "$Url/api/workbench/overview" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    if ($ov.StatusCode -eq 200) {
        Write-Host "[INFO] CYBERLENS is already running at $Url" -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $Url }
        exit 0
    }
} catch {
    # Not running yet
}

# Check essential model presence
$reqModel = Join-Path $ProjectRoot "m7_standalone\models\onnx\yolox_nano.onnx"
if (-not (Test-Path -LiteralPath $reqModel)) {
    Write-Host "[WARN] Core AI checkpoints not installed yet (missing yolox_nano.onnx). Run 03_SETUP_MODELS.bat!" -ForegroundColor Yellow
}

$env:PYTHONPATH = $ProjectRoot
$env:LOCALAPPDATA = $env:TEMP
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
$env:OPENVINO_TELEMETRY_OPTOUT = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

$StdOutLog = Join-Path $LogsDir "server_stdout.log"
$StdErrLog = Join-Path $LogsDir "server_stderr.log"

Write-Host "[STEP] Starting CYBERLENS server on $Url ..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $VenvPy `
    -ArgumentList "-m", "uvicorn", "forensic_workbench.backend.main:app", "--host", "127.0.0.1", "--port", "$Port", "--no-access-log" `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $StdOutLog `
    -RedirectStandardError $StdErrLog `
    -PassThru `
    -WindowStyle Hidden

Set-Content -LiteralPath $PidFile -Value "$($proc.Id)" -Encoding ASCII

$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($proc.HasExited) {
        Write-Host "[FAIL] CYBERLENS server exited early (code $($proc.ExitCode)). Check log: $StdErrLog" -ForegroundColor Red
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        exit 1
    }
    try {
        $resp = Invoke-WebRequest -Uri "$Url/api/workbench/overview" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($resp.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $ready) {
    Write-Host "[FAIL] CYBERLENS did not become healthy within 30s. Check logs: $StdErrLog" -ForegroundColor Red
    exit 1
}

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "  [READY] CYBERLENS PS-09 is running!" -ForegroundColor Green
Write-Host "  Web UI URL:  $Url" -ForegroundColor Green
Write-Host "  Server PID:  $($proc.Id)" -ForegroundColor Green
Write-Host "  Server Logs: $LogsDir" -ForegroundColor Green
Write-Host "  To stop:     Run 05_STOP_CYBERLENS.bat" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green

if (-not $NoBrowser) {
    Start-Process $Url
}
exit 0
