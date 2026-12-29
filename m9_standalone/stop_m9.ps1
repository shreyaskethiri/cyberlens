$Port = 8779
$Conns = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
if ($Conns) {
    $Pids = $Conns | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($P in $Pids) {
        if ($P -gt 0) {
            Stop-Process -Id $P -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped process $P listening on port $Port"
        }
    }
} else {
    Write-Host "No process listening on port $Port"
}
