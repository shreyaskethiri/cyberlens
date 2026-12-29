$ErrorActionPreference = "SilentlyContinue"
$M5Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $M5Root "workspace_data\m5_pids.json"

if (Test-Path $PidFile) {
    $info = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($prop in @("backend_pid", "frontend_pid")) {
        $pidVal = $info.$prop
        if ($pidVal) {
            Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped $prop ($pidVal)"
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Fallback port cleanup strictly on M5 ports 8775 and 5175
foreach ($port in @(8775, 5175)) {
    Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.OwningProcess -gt 0) {
            Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}
Write-Host "M5 Standalone services stopped." -ForegroundColor Green
