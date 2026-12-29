# PS-09 FORENSIC WORKBENCH

Interactive, read-only/isolated cyber-forensic visual inspection and execution workbench for **PS-09 CCTV Footage Enhancement Platform** (`Z:\CCTV ANALYSIS PROJECT`).

> **LOCAL PROTOTYPE — NOT FORENSICALLY CERTIFIED**  
> Source videos are opened read-only and never modified. All workbench sessions, extracted frames, viewing proxies, artifacts, logs, and annotations are written strictly under `forensic_workbench/workspace/`. Protected core modules (`cctv_forensics/`, `m4_standalone/`, existing tests, plans, and historical reports) are never altered by the workbench.

---

## 1. Architecture & Directory Structure

```text
Frontend (React + TypeScript + Vite)
    |
Workbench Local API (FastAPI bound strictly to 127.0.0.1:8765)
    |
Isolated Module Adapters (forensic_workbench/adapters/*)
    |
Existing Core CLI / Read-Only Artifact Readers / Supported Python APIs
    |
Protected Core Implementation (M0–M4 — Untouched)
```

```text
forensic_workbench/
  backend/      FastAPI app, configuration, Pydantic schemas, isolated workspace state store
  adapters/     Isolated adapters for M0, M1, M2, M3, M4 (P0-P13), media proxies, reports, preservation checks
  frontend/     Dark cyber-forensic UI (React 18 + TypeScript + Vite)
  workspace/    Local demo sessions, viewing proxies, extracted PNGs, derived artifacts, logs, annotations
  tests/        Workbench API, adapter execution, UI build, and preservation verification tests
  docs/         CAPABILITY_INVENTORY.md, PROTECTED_BASELINE_SHA256.json, WORKBENCH_IMPLEMENTATION_REPORT.md
  start_workbench.ps1
```

---

## 2. Technology Stack & Dependencies

- **Backend:** Python 3.12 (`.venv-fixes`), FastAPI, Uvicorn, Pydantic v2, OpenCV 5.0.0, NumPy 2.2.4, SQLAlchemy, FFmpeg / FFprobe 9.0.1 (reused from existing environment without editing root lockfiles).
- **Frontend:** React 18, TypeScript 5, Vite 5, Lucide Icons (dependencies isolated inside `forensic_workbench/frontend/package.json`).

---

## 3. Installation & Native Windows Startup Instructions

All commands below use **Normal PowerShell (non-administrator)** from `Z:\CCTV ANALYSIS PROJECT`. No Administrator privileges, Linux, Docker, or WSL are required.

### Option A — One-Command Built Launch (Recommended, Normal PowerShell)

```powershell
Set-Location -LiteralPath 'Z:\CCTV ANALYSIS PROJECT'
.\forensic_workbench\start_workbench.ps1
```

- **Frontend & Backend URL:** `http://127.0.0.1:8765`

### Option B — Live Hot-Reload Dev Mode (Normal PowerShell)

```powershell
Set-Location -LiteralPath 'Z:\CCTV ANALYSIS PROJECT'
.\forensic_workbench\start_workbench.ps1 -DevMode
```

- **Frontend URL (Vite):** `http://127.0.0.1:5173`
- **Backend URL (FastAPI):** `http://127.0.0.1:8765`

### Manual Step-by-Step Installation & Startup (Normal PowerShell)

```powershell
Set-Location -LiteralPath 'Z:\CCTV ANALYSIS PROJECT'

# 1. Install frontend dependencies cleanly inside forensic_workbench/frontend
npm --prefix forensic_workbench\frontend install

# 2. Build production static bundle
npm --prefix forensic_workbench\frontend run build

# 3. Start backend + built UI server on localhost
$env:PYTHONPATH = '.'
$env:JWT_SECRET = 'workbench-local-dev-secret-minimum-32-chars'
$env:TSA_PROVIDER = 'SIMULATED'
.\.venv-fixes\Scripts\python.exe -m uvicorn forensic_workbench.backend.main:app --host 127.0.0.1 --port 8765
```

---

## 4. Available Module Operations & Supported Inputs

- **Evidence Explorer:** Local file import (read-only), SHA-256 hashing, FFprobe inspection, labelled H.264/yuv420p viewing proxy creation, built-in synthetic test clip generation, and quick specimen catalog for `vendor_samples/`, `cctv_forensics/tests/fixtures/`, and owner Downloads directories (`h265(mp4)`, `avi`, `h265elem`, `h264 raw`) when accessible from the host session.
- **M0 — Foundation:** Host Python, FFmpeg, FFprobe, Tesseract, OpenSSL checks, package versions, docs inventory, production security posture check.
- **M1 — Evidence Ingestion:** Content-based format classification, FFprobe stream inspection, packet/PTS timeline visualization (`observed` vs `derived/assumed`), continuity anomaly checks, optional isolated disposable FFV1 MKV working-copy intake. Fail-closed `UNSUPPORTED` reporting on proprietary containers (`DXA`, `DynaColor`, `VVF`, `AJP`, `VGZ`), `RAW_HEVC`, or malformed headers.
- **M2 — Integrity & Provenance:** Disposable development custody bundle creation + `standalone_verifier` B-09 check + `independent_recompute.py` subprocess verification, Merkle/chain inspection, custody timeline, existing bundle verification.
- **M3 — Enhancement Engine:** Live registry discovery (`registry._ops`), Math Cards, parameter controls, single-operation preview/execution, ordered DAG pipeline execution with intermediate outputs, before/after comparison slider & pixel difference heatmap, `LEAD` tier enforcement.
- **M4 — Geometric Restoration (P0–P13):** Dynamic roadmap & status reader; P1 interactive geometry transform & reference renderer; P2 SIFT/ORB keypoint/match/inlier visualizer & alignment error (with ORB flagged `REJECTED IN P2.5`); P3 read-only 72-pair Songdo failure viewer (`NO-GO`); P4 live reliability classifier & frozen 2,400-case matrix; P5 OSD/moving mask overlay, duplicate/gap/cut detector; P6 static-reference stabilization + trajectory plots; P7 interlace field separation & comb score; P8/P9/P10–P13 status & blocker views.
- **Complete MP4 job (M1–M4):** In the P6 tab, import a local H.264/H.265 MP4, choose H.264/H.265 playback, and run **Process Complete Imported MP4**. The background job performs isolated M1 intake, M2 bundle verification, conservative M4 alignment, optional M3 CLAHE/gamma, and saves a playable MP4, lossless FFV1, frame ledger, source bundle and signed provenance in `forensic_workbench/workspace/full_video_jobs/<job-id>/`. Poll the job status in the same tab. A stopped server marks an unfinished job `INTERRUPTED`; start a new job to retry while retaining the earlier artifacts for review.
- **Optional subject ROI:** Supply `x,y,width,height` in the complete MP4 job to produce a separate sparse lossless FFV1 locked-crop sequence and signed per-frame subject decisions/transforms. Low-texture, ambiguous, occluded or otherwise unreliable frames do not receive a manufactured crop. This is a translation-only development capability; the formal P8 suitable-footage accuracy gate is still open.

---

## 5. Known Limitations & Source Protection Guarantees

- **Non-certified local prototype:** Any signing inside workbench demos uses ephemeral development Ed25519 keys & `SIMULATED` timestamps.
- **Source protection:** The full-video job hashes the imported source before and after processing, stores its own copy in isolated local storage, and never overwrites the source. The workbench's older protected-code SHA-256 baseline predates authorized M1/M2 changes; it remains historical evidence. A separate current snapshot pins the observed differences, without implying independent review of those changes.
- **Prototype limits:** The workbench uses local simulated WORM, an ephemeral local signer, and simulated time. The result is `TIMESTAMP_NOT_INDEPENDENT`, never a genuine trusted timestamp. This path handles progressive, single-video-stream H.264/H.265 MP4. Sources above 8 bits require explicit opt-in for a labelled gray8 derivative; they are refused by default. Playback has no audio. Unreliable geometry is rejected without silently applying a warp. Formal M4 P3/P5 acceptance remains NO-GO.
- **Troubleshooting:** If viewing an exotic CCTV codec directly in browser fails, switch the Forensic Media Viewer to **9. Frame-by-Frame** mode to decode exact frames via OpenCV/FFmpeg. If external `C:\Users\BDethan\Downloads\*` paths report unreachable, ensure you launched PowerShell natively in your Windows desktop session.
