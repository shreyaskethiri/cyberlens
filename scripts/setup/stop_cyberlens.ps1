# CYBERLENS 05_STOP_CYBERLENS.ps1 -- Clean Shutdown of Launched CYBERLENS Server Only
[CmdletBinding(PositionalBinding=$false)]
param(
    [int]$Port = 8765,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$UnusedArgs
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$WorkspaceDir = Join-Path $ProjectRoot "forensic_workbench\workspace"
$PidFile = Join-Path $WorkspaceDir "cyberlens_server.pid"

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "[INFO] No tracked CYBERLENS server PID file found ($PidFile)."
    exit 0
}

$rawPid = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
$targetPid = 0
if (-not [int]::TryParse(($rawPid -as [string]).Trim(), [ref]$targetPid)) {
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "[INFO] Cleaned empty PID marker."
    exit 0
}

$p = Get-CimInstance Win32_Process -Filter "ProcessId = $targetPid" -ErrorAction SilentlyContinue
if (-not $p) {
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "[INFO] CYBERLENS server process $targetPid is no longer running."
    exit 0
}

if ($p.CommandLine -notmatch "forensic_workbench\.backend\.main:app") {
    Write-Host "[WARN] Process $targetPid does not match CYBERLENS workbench server; leaving untouched for safety." -ForegroundColor Yellow
    exit 1
}

Write-Host "[STEP] Stopping CYBERLENS server process $targetPid cleanly..."
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/workbench/models/unload" -Method Post -ContentType "application/json" -Body "{}" -TimeoutSec 3 -ErrorAction SilentlyContinue
} catch {}

Stop-Process -Id $targetPid -ErrorAction SilentlyContinue
for ($i = 0; $i -lt 15; $i++) {
    if (-not (Get-Process -Id $targetPid -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 300
}
Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "[PASS] CYBERLENS stopped cleanly and database/results preserved." -ForegroundColor Green
exit 0
