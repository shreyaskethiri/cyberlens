# CYBERLENS 01_CHECK_SYSTEM.ps1 -- Non-Admin Windows Prerequisite Verification
param([int]$Port = 8765)

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$FailCount = 0

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  CYBERLENS PS-09 -- System Readiness Check" -ForegroundColor Cyan
Write-Host "  Project Directory: $ProjectRoot"
Write-Host "=========================================================="

# 1. Windows OS Check
$os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
if ($os) {
    Write-Host "[PASS] Windows detected: $($os.Caption) ($($os.Version))"
} else {
    Write-Host "[INFO] Windows version check unavailable"
}

# 2. Memory & Free Disk Check
if ($os) {
    $ramGb = [math]::Round(($os.TotalVisibleMemorySize / 1MB), 1)
    if ($ramGb -ge 15) { Write-Host "[PASS] System RAM: $ramGb GB (>= 16 GB recommended)" }
    elseif ($ramGb -ge 7.5) { Write-Host "[WARN] System RAM: $ramGb GB (8 GB minimum; large videos may need smaller stride)" }
    else { Write-Host "[FAIL] System RAM too low: $ramGb GB (< 8 GB)"; $FailCount++ }
}
try {
    $driveRoot = [System.IO.Path]::GetPathRoot($ProjectRoot).TrimEnd("\")
    $disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$driveRoot'" -ErrorAction Stop
    $freeGb = [math]::Round($disk.FreeSpace / 1GB, 2)
    if ($freeGb -ge 6.0) { Write-Host "[PASS] Free space on $driveRoot`: $freeGb GB (>= 6 GB recommended)" }
    else { Write-Host "[WARN] Low disk space on $driveRoot`: $freeGb GB (recommend >= 6 GB for venv + models)" }
} catch {
    Write-Host "[INFO] Disk free space check skipped"
}

# 3. Python Check (3.11 or 3.12 recommended)
$venvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$pyCmd = $null
if (Test-Path -LiteralPath $venvPy) {
    $pyCmd = $venvPy
    $pyVer = & $venvPy --version 2>&1
    Write-Host "[PASS] Existing project venv detected: $pyVer ($venvPy)"
} else {
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if ($sysPy) {
        $pyVer = & $sysPy.Source --version 2>&1
        if ($pyVer -match "Python (3\.11|3\.12)\.") {
            Write-Host "[PASS] Compatible system Python detected: $pyVer ($($sysPy.Source))"
        } elseif ($pyVer -match "Python 3\.(\d+)") {
            Write-Host "[WARN] System Python $pyVer detected (Python 3.12.x is verified recommended)"
        } else {
            Write-Host "[FAIL] Incompatible Python: $pyVer (Requires Python 3.11 or 3.12)"; $FailCount++
        }
    } else {
        Write-Host "[MISSING] Python 3.12 not found in PATH. Install Python 3.12 (64-bit) from python.org."
        $FailCount++
    }
}

# 4. Node.js & npm + Bundled Frontend Check
$distHtml = Join-Path $ProjectRoot "forensic_workbench\frontend\dist\index.html"
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
$npmCmd = Get-Command npm -ErrorAction SilentlyContinue
if ($nodeCmd -and $npmCmd) {
    $nVer = & $nodeCmd.Source --version 2>&1
    Write-Host "[PASS] Node.js detected: $nVer (developer rebuild supported)"
} else {
    Write-Host "[INFO] Node.js not found -- optional for normal use because pre-built UI bundle is included"
}
if (Test-Path -LiteralPath $distHtml) {
    Write-Host "[PASS] Pre-built frontend bundle present: $distHtml"
} elseif (-not ($nodeCmd -and $npmCmd)) {
    Write-Host "[FAIL] Missing frontend bundle and Node.js is not installed"; $FailCount++
} else {
    Write-Host "[INFO] Frontend bundle will be built during 02_INSTALL.bat"
}

# 5. FFmpeg & FFprobe
$ffm = Get-Command ffmpeg -ErrorAction SilentlyContinue
$ffp = Get-Command ffprobe -ErrorAction SilentlyContinue
if ($ffm -and $ffp) {
    $ffLine = (& $ffm.Source -version 2>&1 | Select-Object -First 1)
    Write-Host "[PASS] FFmpeg & FFprobe detected: $ffLine"
} else {
    Write-Host "[WARN] FFmpeg/FFprobe not found in PATH (PyAV handles internal MP4 I/O, but system FFmpeg is recommended for proxies)"
}

# 6. Core Model Presence Check
$coreModels = @(
    @{ Name = "M7 Object Detector (yolox_nano.onnx)"; Rel = "m7_standalone\models\onnx\yolox_nano.onnx" },
    @{ Name = "M8 Plate Detector (yolov9_t384_plate.onnx)"; Rel = "m8_standalone\models\onnx\yolov9_t384_plate.onnx" },
    @{ Name = "M8 Plate OCR (ch_PP-OCRv4_rec_infer.onnx)"; Rel = "m8_standalone\models\onnx\ch_PP-OCRv4_rec_infer.onnx" },
    @{ Name = "M9 Face Detector (face_detection_yunet_2023mar.onnx)"; Rel = "m9_standalone\models\onnx\face_detection_yunet_2023mar.onnx" },
    @{ Name = "M10 Vehicle Re-ID (osnet_ain_x1_0_vehicle_reid.xml)"; Rel = "m10_standalone\models\openvino\osnet_ain_x1_0_vehicle_reid.xml" }
)
$missingCore = 0
foreach ($cm in $coreModels) {
    $p = Join-Path $ProjectRoot $cm.Rel
    if (Test-Path -LiteralPath $p) {
        Write-Host "[PASS] Model installed: $($cm.Name)"
    } else {
        Write-Host "[MISSING] Core model not yet installed: $($cm.Name)"
        $missingCore++
    }
}
if ($missingCore -gt 0) {
    Write-Host "[INFO] Model setup is required -- run 03_SETUP_MODELS.bat after 02_INSTALL.bat."
}

# 7. Port Check
try {
    $conn = Test-NetConnection -ComputerName 127.0.0.1 -Port $Port -WarningAction SilentlyContinue
    if ($conn.TcpTestSucceeded) {
        Write-Host "[INFO] Port $Port is currently in use (check if CYBERLENS is already running)"
    } else {
        Write-Host "[PASS] Port $Port is available"
    }
} catch {
    Write-Host "[INFO] Port check skipped"
}

if ($FailCount -gt 0) {
    Write-Host "`n[SUMMARY] System check found $FailCount critical issue(s) to fix before 02_INSTALL.bat." -ForegroundColor Red
    exit 1
}
Write-Host "`n[SUMMARY] System check completed cleanly. Proceed to 02_INSTALL.bat." -ForegroundColor Green
exit 0
