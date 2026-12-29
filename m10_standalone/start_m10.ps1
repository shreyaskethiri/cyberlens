$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $Root
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PidFile = Join-Path $Root "workspace\m10_server.pid"

New-Item -ItemType Directory -Force -Path (Join-Path $Root "workspace") | Out-Null

$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
$env:LOCALAPPDATA = $env:TEMP
$env:PYTHONPATH = $ProjectRoot

Write-Host "Starting PS-09 Standalone M10 Multi-Camera Re-ID Server on http://127.0.0.1:8780 ..."
$proc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "m10_standalone.api.app:app", "--host", "127.0.0.1", "--port", "8780" -WorkingDirectory $ProjectRoot -PassThru -WindowStyle Hidden
$proc.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Host "M10 server started (PID: $($proc.Id))"
