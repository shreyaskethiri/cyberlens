<#
.SYNOPSIS
    Stop Standalone M6 backend/frontend processes cleanly using PID files without affecting M5 (8775) or Workbench (5173).
#>
$ErrorActionPreference = "SilentlyContinue"
foreach ($pidName in @("m6_backend.pid", "m6_frontend.pid")) {
    $pidFile = Join-Path $PSScriptRoot $pidName
    if (Test-Path $pidFile) {
        $targetPid = Get-Content $pidFile | Select-Object -First 1
        if ($targetPid) {
            Stop-Process -Id ([int]$targetPid) -Force
            Write-Host "Stopped M6 process $targetPid ($pidName)" -ForegroundColor Yellow
        }
        Remove-Item $pidFile -Force
    }
}
