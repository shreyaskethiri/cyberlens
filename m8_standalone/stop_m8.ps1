$ErrorActionPreference = "SilentlyContinue"
$procs = Get-NetTCPConnection -LocalPort 8778 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($p in $procs) {
    if ($p -gt 0) {
        Stop-Process -Id $p -Force
        Write-Host "Stopped M8 process PID=$p on port 8778"
    }
}
