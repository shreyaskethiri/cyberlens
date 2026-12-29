$ErrorActionPreference = "SilentlyContinue"
$procs = Get-NetTCPConnection -LocalPort 8777 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($p in $procs) {
    if ($p -gt 0) {
        Stop-Process -Id $p -Force
        Write-Host "Stopped M7 process PID=$p on port 8777"
    }
}
