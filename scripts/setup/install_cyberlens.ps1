# CYBERLENS 02_INSTALL.ps1 -- Portable Reproducible Installation (Handles Paths With Spaces)
param(
    [switch]$RebuildFrontend,
    [switch]$UpgradeDeps
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$WorkspaceDir = Join-Path $ProjectRoot "forensic_workbench\workspace"
$LogsDir = Join-Path $WorkspaceDir "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$LogFile = Join-Path $LogsDir ("install_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")

function Log-Line {
    param([string]$Msg, [string]$Color = "White")
    $ts = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $Msg"
    Write-Host $Msg -ForegroundColor $Color
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

Log-Line "==========================================================" "Cyan"
Log-Line "  CYBERLENS PS-09 -- Clean Installation" "Cyan"
Log-Line "  Target directory: $ProjectRoot"
Log-Line "  Install log:      $LogFile"
Log-Line "==========================================================" "Cyan"

# 1. Locate compatible Python 3.11 / 3.12
$SysPy = $null
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    try {
        $p312 = & $pyLauncher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p312) { $SysPy = $p312.Trim() }
    } catch {}
}
if (-not $SysPy) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $SysPy = $cmdPy.Source }
}
if (-not $SysPy) {
    Log-Line "[FAIL] Python 3.11/3.12 not found in PATH." "Red"
    exit 1
}
$verOut = & $SysPy --version 2>&1
Log-Line "[INFO] Using base Python: $verOut ($SysPy)"

# 2. Create fresh virtual environment if not present
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPy)) {
    Log-Line "[STEP] Creating fresh virtual environment at .venv ..." "Yellow"
    & $SysPy -m venv "$VenvDir"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPy)) {
        Log-Line "[FAIL] Failed to create Python virtual environment." "Red"
        exit 1
    }
} else {
    Log-Line "[SKIP] Virtual environment already exists at .venv" "Green"
}

# 3. Install Python runtime + CPU AI dependencies
$MarkerFile = Join-Path $VenvDir ".cyberlens_installed_ok"
$ReqAi = Join-Path $ProjectRoot "requirements-ai.txt"
if ($UpgradeDeps -or -not (Test-Path -LiteralPath $MarkerFile)) {
    Log-Line "[STEP] Upgrading pip/setuptools/wheel..." "Yellow"
    & $VenvPy -m pip install --upgrade pip setuptools wheel 2>&1 | Tee-Object -FilePath $LogFile -Append | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Log-Line "[FAIL] pip bootstrap failed. See $LogFile" "Red"
        exit 1
    }
    Log-Line "[STEP] Installing CYBERLENS Python + CPU AI dependencies (requirements-ai.txt)..." "Yellow"
    & $VenvPy -m pip install -r "$ReqAi" 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        Log-Line "[FAIL] Dependency installation failed. Inspect $LogFile" "Red"
        exit 1
    }
    Set-Content -LiteralPath $MarkerFile -Value (Get-Date -Format "o") -Encoding UTF8
    Log-Line "[PASS] Python & AI runtime packages installed cleanly." "Green"
} else {
    Log-Line "[SKIP] Dependencies already marked installed (pass --upgrade to reinstall)." "Green"
}

# 4. Frontend bundle check / optional rebuild
$FrontendDir = Join-Path $ProjectRoot "forensic_workbench\frontend"
$DistIndex = Join-Path $FrontendDir "dist\index.html"
if ($RebuildFrontend -or -not (Test-Path -LiteralPath $DistIndex)) {
    $npm = Get-Command npm -ErrorAction SilentlyContinue
    if (-not $npm) {
        Log-Line "[FAIL] Frontend build missing and npm/Node.js not available." "Red"
        exit 1
    }
    Log-Line "[STEP] Installing frontend dependencies (npm ci) and building production bundle..." "Yellow"
    Push-Location -LiteralPath $FrontendDir
    try {
        if (Test-Path -LiteralPath (Join-Path $FrontendDir "package-lock.json")) {
            & $npm.Source ci --no-audit --no-fund 2>&1 | Tee-Object -FilePath $LogFile -Append
        } else {
            & $npm.Source install --no-audit --no-fund 2>&1 | Tee-Object -FilePath $LogFile -Append
        }
        if ($LASTEXITCODE -ne 0) { throw "npm install/ci failed" }
        & $npm.Source run build 2>&1 | Tee-Object -FilePath $LogFile -Append
        if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
    } finally {
        Pop-Location
    }
    Log-Line "[PASS] Frontend bundle built cleanly." "Green"
} else {
    Log-Line "[PASS] Pre-built production UI bundle verified (dist/index.html present)." "Green"
}

# 5. Initialize clean workspace directories & fresh local configuration
foreach ($sub in @("cases", "proxies", "artifacts", "frames", "temp", "logs")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $WorkspaceDir $sub) | Out-Null
}
$EnvFile = Join-Path $ProjectRoot ".env"
$EnvEx = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path -LiteralPath $EnvFile) -and (Test-Path -LiteralPath $EnvEx)) {
    Copy-Item -LiteralPath $EnvEx -Destination $EnvFile
    Log-Line "[INIT] Created initial .env from .env.example." "Green"
}

# 6. Validate backend config + generate unique first-run local signing/JWT dev secret + fresh SQLite DBs
Log-Line "[STEP] Initializing fresh SQLite stores and local development credentials..." "Yellow"
$env:PYTHONPATH = $ProjectRoot
$env:LOCALAPPDATA = $env:TEMP
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
& $VenvPy -c "import forensic_workbench.backend.config as cfg; import forensic_workbench.backend.results_store; import forensic_workbench.backend.job_manager; print('[PASS] Initialized workspace & DB cleanly:', cfg.WORKSPACE_DIR)" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) {
    Log-Line "[FAIL] Backend initialization check failed. Inspect $LogFile" "Red"
    exit 1
}

Log-Line ""
Log-Line "==========================================================" "Green"
Log-Line "  [SUCCESS] CYBERLENS Installation Complete!" "Green"
Log-Line "  Next step: Run 03_SETUP_MODELS.bat" "Green"
Log-Line "==========================================================" "Green"
exit 0
