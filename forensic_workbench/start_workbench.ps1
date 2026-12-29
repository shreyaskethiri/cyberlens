param(
    [switch]$DevMode,
    [switch]$BuildFrontend,
    [int]$BackendPort = 8765,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$WorkbenchRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $WorkbenchRoot
Set-Location -LiteralPath $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Required project Python environment not found at $PythonExe"
}

$env:PYTHONPATH = $ProjectRoot
if (-not $env:JWT_SECRET) {
    $env:JWT_SECRET = ""
}
if (-not $env:TSA_PROVIDER) {
    $env:TSA_PROVIDER = "SIMULATED"
}

$FrontendDir = Join-Path $WorkbenchRoot "frontend"
$DistDir = Join-Path $FrontendDir "dist"

if ($BuildFrontend -or (-not $DevMode -and -not (Test-Path $DistDir))) {
    Write-Host "[PS-09 Workbench] Installing/building frontend bundle..."
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        npm --prefix $FrontendDir install --no-audit --no-fund
    }
    npm --prefix $FrontendDir run build
}

if ($DevMode) {
    Write-Host "[PS-09 Workbench] Starting FastAPI backend on http://127.0.0.1:$BackendPort ..."
    $backendProc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "forensic_workbench.backend.main:app", "--host", "127.0.0.1", "--port", "$BackendPort" -PassThru -NoNewWindow
    try {
        Write-Host "[PS-09 Workbench] Starting Vite dev server on http://127.0.0.1:$FrontendPort ..."
        npm --prefix $FrontendDir run dev -- --host 127.0.0.1 --port $FrontendPort
    } finally {
        if ($backendProc -and -not $backendProc.HasExited) {
            Stop-Process -Id $backendProc.Id -Force
        }
    }
} else {
    Write-Host "[PS-09 Workbench] Launching integrated server at http://127.0.0.1:$BackendPort ..."
    & $PythonExe -m uvicorn forensic_workbench.backend.main:app --host 127.0.0.1 --port $BackendPort
}
