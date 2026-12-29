# PS-09 M1–M9 Integrated Startup & Operations Guide

## 1. Launch Integrated Forensic Workbench (M1–M9 UI + API)

The unified Forensic Workbench serves all M0–M9 controls, End-to-End Workflows A–F, and the 29-Model Cache Hub at `http://127.0.0.1:8765`:

```powershell
Set-Location "Z:\CCTV ANALYSIS PROJECT"
& .\forensic_workbench\start_workbench.ps1
```

Optional flags:
- `-BuildFrontend`: Forces a fresh `tsc -b && vite build` before launching.
- `-DevMode`: Runs FastAPI on `127.0.0.1:8765` and Vite HMR dev server on `http://127.0.0.1:5173`.

## 2. Launch Core Forensic API (`/api/v1/*` + `/api/v1/integrated/*`)

```powershell
Set-Location "Z:\CCTV ANALYSIS PROJECT"
$env:JWT_SECRET = "<your-min-32-char-secret>"
$env:TSA_PROVIDER = "SIMULATED"   # local dev only; configure RFC3161 TSA for production
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
& .\.venv-fixes\Scripts\python.exe -m uvicorn cctv_forensics.api.app:app --host 127.0.0.1 --port 8000
```

## 3. Reproducible Integrated Verification & Benchmark Commands

```powershell
$env:LOCALAPPDATA = $env:TEMP
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"

# End-to-end Workflows A-F, Stage 3 fixes, Model Hub, Core & Workbench API tests:
& .\.venv-fixes\Scripts\python.exe -m pytest tests/integration_m1_m9 -v

# Re-run Workflows A-F benchmark & generate demo outputs:
& .\.venv-fixes\Scripts\python.exe -m tests.integration_m1_m9.benchmark_m1_m9
```
