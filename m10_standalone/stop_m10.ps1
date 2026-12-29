$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Root "workspace\m10_server.pid"

if (Test-Path $PidFile) {
    $pidVal = Get-Content $PidFile | Select-Object -First 1
    if ($pidVal) {
        Stop-Process -Id ([int]$pidVal) -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped M10 server (PID: $pidVal)"
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "No M10 server PID file found."
}
