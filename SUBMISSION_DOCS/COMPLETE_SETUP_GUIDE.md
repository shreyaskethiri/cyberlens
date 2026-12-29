# Complete Setup & Execution Guide (`COMPLETE_SETUP_GUIDE.md`)

This guide documents the exact verified setup and launch procedure for CyberLens (`PS-09`) on Windows 11 (`64-bit`) using the separated working copy at `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`.

> [!IMPORTANT]
> **Original Source Preservation:** Keep `C:\Users\shreyas reddy\Desktop\CYBERLENS_DISTRIBUTION` untouched as the archival distribution master. Always run setup, installations, server processes, and tests inside `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`.

---

## 1. Verified Laptop Environment & Hardware Requirements

| Requirement | Verified Value on Target Laptop | Notes |
|---|---|---|
| Operating System | Windows 11 (`64-bit`) | Verified via `scripts\setup\check_system.ps1` |
| System RAM | `15.8 GB` | Exceeds CPU inference baseline (`8 GB` minimum recommended) |
| Disk Space (`D:\`) | `D:\` (`~149–150 GB` free); working project uses `~2.03 GB` | Located on `D:\` to preserve tighter `C:\` free space (`~25 GB`) |
| Python Interpreter | `D:\Python312\python.exe` (`Python 3.12.10` `64-bit`) | Isolated virtualenv at `D:\CYBERLENS_WORK\CYBERLENS_PROJECT\.venv` |
| Node.js Runtime | `v24.15.0` | Required only if rebuilding `forensic_workbench/frontend` |
| Media Toolchain | `ffmpeg` & `ffprobe` | Must be discoverable on `PATH` (or via `FFMPEG_PATH`/`FFPROBE_PATH`) |
| Network Port | `127.0.0.1:8765` | Localhost-bound Unified Workbench UI & FastAPI server |

---

## 2. Step-by-Step Installation & Configuration

### Step 1 — System Prerequisite Check
Open PowerShell or Command Prompt in `D:\CYBERLENS_WORK\CYBERLENS_PROJECT` and run:
```bat
01_CHECK_SYSTEM.bat
```
*(Under the hood, executes `scripts\setup\check_system.ps1`, ASCII/UTF-8 BOM compatible with Windows PowerShell 5.1.)*
**Expected Output:** Exit code `0` and `[SUMMARY] System check completed cleanly. Proceed to 02_INSTALL.bat.`

### Step 2 — Python Virtual Environment & Dependencies
`D:\Python312` (`Python 3.12.10` 64-bit) powers `.venv`:
```powershell
D:\Python312\python.exe -m venv D:\CYBERLENS_WORK\CYBERLENS_PROJECT\.venv
D:\CYBERLENS_WORK\CYBERLENS_PROJECT\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
*(Or via `02_INSTALL.bat` once Python 3.12 is active on PATH.)*
Key installed packages verified in `.venv`: `torch-2.15.0+cpu`, `torchvision-0.29.2+cpu`, `av-19.1.0`, `openvino-2026.5.1`, `onnxruntime-1.32.0`, `faiss-cpu-1.16.1`, `opencv-python-5.1.0.95`, `fastapi-0.168.1`, `pytest-9.2.0`, `pymupdf-2.2`.

### Step 3 — Environment Configuration (`.env`)
Ensure `D:\CYBERLENS_WORK\CYBERLENS_PROJECT\.env` defines local runtime configuration (no secrets committed to docs):
```ini
CCTV_ENV=development
TSA_PROVIDER=SIMULATED
OPENVINO_TELEMETRY_OPT_OUT=1
JWT_SECRET=<generated-local-random-secret>
```
> [!NOTE]
> `TSA_PROVIDER=SIMULATED` enables offline forensic workflow execution without external internet connectivity or host OpenSSL. Evidence signatures cleanly disclose `TIMESTAMP_NOT_INDEPENDENT` in M2 custody output.

### Step 4 — AI Model Setup & Checksum Verification (Category A)
Copy and SHA-256 verify all 16 bundled Category A models from the offline distribution folder:
```powershell
.\.venv\Scripts\python.exe scripts\setup\setup_models.py --models-dir "C:\Users\shreyas reddy\Desktop\CYBERLENS_DISTRIBUTION\CYBERLENS_AI_MODELS"
```
**Expected Output:** `16/16` required Category A files copied & checksum-verified (`Required Missing: 0`, `Optional Missing: 19` for excluded Category B/C files).

### Step 5 — Frontend Build (Already Built; Rebuild Only After UI Edits)
The Vite/React frontend (`forensic_workbench/frontend/dist/index.html`) is already built. To rebuild manually:
```powershell
cd D:\CYBERLENS_WORK\CYBERLENS_PROJECT\forensic_workbench\frontend
npm install --no-audit --no-fund
npm run build
```

---

## 3. Daily Launch, Verification & Shutdown Commands

Run all commands from `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`:

| Action | Batch / Command | Behavior |
|---|---|---|
| **Start CyberLens** | `04_START_CYBERLENS.bat` *(or `powershell -File scripts\setup\start_cyberlens.ps1`)* | Starts unified FastAPI + Vite UI server on `http://127.0.0.1:8765` and opens default browser (pass `-NoBrowser` in PowerShell to run headless). |
| **Stop CyberLens** | `05_STOP_CYBERLENS.bat` *(or `powershell -File scripts\setup\stop_cyberlens.ps1`)* | Cleanly terminates the background CyberLens server PID and frees port `8765`. |
| **Verify Installation & Smoke Test** | `06_VERIFY_INSTALLATION.bat` *(or `.\.venv\Scripts\python.exe scripts\setup\verify_installation.py`)* | Runs end-to-end runtime verification across H.264/H.265 ingestion, M5/M7/M8/M9, and M10 endpoints (`[SUCCESS] ALL PORTABILITY & RUNTIME VERIFICATION CHECKS PASSED!`). |
| **Run Integration Fixes Test** | `.\.venv\Scripts\python.exe -m pytest forensic_workbench\tests\test_audit_fixes_and_m10_export.py -v` | Runs the 3 post-fix integration tests covering M2 recompute, M10 hub/sync/collector, and exports (`3 passed`). |

---

## 4. Troubleshooting Common Laptop Issues

- **PowerShell 5.1 String Parse Error on `.ps1`:** Resolved permanently by converting all `scripts/setup/*.ps1` files to UTF-8 with BOM and ASCII dashes (`--`).
- **Port `8765` Already in Use:** Run `05_STOP_CYBERLENS.bat` before starting a new instance.
- **`CATEGORY_B` Model Error in M10 (`HTTP 400`):** Expected offline safeguard — select the installed Category A OSNet model (`osnet_x1_0_vehicle_reid_512d.onnx`), which is pre-installed and active. Category B SigLIP2 weights are unbundled and intentionally disabled in the UI.
- **`M2` Shows `TIMESTAMP_NOT_INDEPENDENT`:** Expected under `TSA_PROVIDER=SIMULATED` without an external RFC 3161 authority or OpenSSL binary; packet hash integrity (`independent_recompute_ok: true`) remains strictly enforced.
- **M5 Optional `bm3d` Failures in Unit Tests:** `bm3d` is not part of `requirements*.txt`; use RetinexFormer, AOD-Net, or FastDVDnet ONNX presets instead.
