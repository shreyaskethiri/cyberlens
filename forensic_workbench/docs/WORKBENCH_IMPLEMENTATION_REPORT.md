# PS-09 Cyber Forensic Workbench — Implementation & Verification Report

**Date:** 2026-11-25  
**Location:** `Z:\CCTV ANALYSIS PROJECT\forensic_workbench\`  
**Scope:** Isolated dark-themed web workbench (`React + TypeScript + Vite` + `FastAPI`) exposing verified M0–M4 capabilities without altering protected core modules, tests, plans, or datasets.  
**Notice:** **LOCAL PROTOTYPE — NOT FORENSICALLY CERTIFIED.** Workbench signing/custody demos use ephemeral development Ed25519 keys (`DEV TEST KEY`) and `SIMULATED` timestamps and write strictly into `forensic_workbench/workspace/`.

---

## 1. Architecture & Core Isolation

- **Backend Server (`forensic_workbench/backend/`):** FastAPI application bound strictly to `127.0.0.1:8765`, serving both `/api/workbench/*` endpoints and the built React SPA (`frontend/dist/`).
- **Isolated Adapters (`forensic_workbench/adapters/`):** Thin wrappers invoking real project code (`cctv_forensics/*`, `m4_standalone/*`, `verification_workspace/independent_recompute.py`) and read-only report readers (`docs/m4/*`, `reports/*`).
- **Workspace Store (`forensic_workbench/workspace/`):** All demo sessions, imported media hashes, FFV1/MP4 viewing proxies, extracted PNGs, disposable custody bundles, SQLite working copies, logs, and frame annotations remain inside `forensic_workbench/workspace/`. Original source videos are always opened read-only and never modified.

---

## 2. Implemented Pages, Capabilities & Limitations

| Workspace | Implemented UI | Actual Executable Functionality | Limitations & Explicit Boundaries |
|---|---|---|---|
| **M0 — Foundation & Environment** | Overview cards, toolchain status grid, production config validator, docs inventory | Live Python `3.12.9`, `FFmpeg`/`FFprobe 9.0.1`, `OpenSSL 3.5.9`, `Tesseract`, `OpenCV`/`NumPy` probes, `SecurityConfig` posture inspection, doc listing | No formal M0 plan/acceptance checklist exists (`Implemented`); production DB/MinIO/Docker credentials are owner controls. |
| **M1 — Evidence Ingestion** | Drop/browse path importer, quick specimen selector, synthetic generator, triage card, PTS/continuity charts, frame inspector | Real content-based classification (`classify_evidence_format`), `ffprobe` metadata, bounded demux + packet/decoded SHA-256 + `pts_kind`, `ContinuityAnalyzer` + `TimelineCalibrator`, optional disposable FFV1 MKV intake in isolated SQLite | Opaque vendor formats (`DXA`, `DynaColor`, `VGZ`, `VVF`, `AJP`) fail closed as `RECOGNIZED_NOT_SUPPORTED`; raw HEVC and raw H.264 with B-frames fail closed (`Tier B` missing); no host disk carving or Stage 2b real-DVR suite. |
| **M2 — Integrity & Provenance** | Custody bundle builder/verifier, independent recompute runner, Merkle/chain & B-09 verdict cards, custody timeline | Builds disposable signed bundle (`manifest` + chained `frames` + `video_path`), executes `standalone_verifier.verify_bundle`, invokes `verification_workspace/independent_recompute.py`, verifies existing bundle JSONs | Development signer uses local test Ed25519 key & `SIMULATED` timestamp (`TIMESTAMP_NOT_INDEPENDENT`); public TSA blocked offline; live Postgres/MinIO WORM Object Lock (B-04) requires owner environment credentials. |
| **M3 — Enhancement Engine & Compare** | Registry browser (10 ops), Math Cards, dynamic parameter inputs, Ordered DAG builder, 9-mode Viewer & Pixel Diff | Live discovery of `cctv_forensics.m3_engine.registry`, real pixel transforms (`clahe_gamma`, `deinterlace`, `temporal_median_denoise`, `homography_stabilize`, `m4_*`), `LEAD` blocking under `evidentiary` tier, in-process replay comparison, heatmap pixel diffs | Bounded interactively (`max_frames`) for browser responsiveness; Docker Linux cross-host replay (`E5`/`E6`) not executed in local Windows workbench. |
| **M4 — Geometric Restoration (P0–P13)** | Dynamic P0–P13 roadmap reader + phase workspaces (`P1`, `P2`, `P3`, `P4`, `P5`, `P6`, `P7`, `P8`, `P9`, `P10–P13`) | **Executable:** P1 forward matrix + inverse warp + validity mask + SHA-256 replay (`round_trip_max_error_px < 0.01`); P2 SIFT/ORB matching + RANSAC/USAC + aligned diff; P4 reliability scoring (`measure`+`decide`) + frozen 2,400-case matrix; P5 grayscale mask/event detection + `scene_ids_from_events`; P6 SIFT+P4+`stabilize_static`+`common_valid_crop` MP4/trajectory; P7 exact row-copy field split + `comb_score`. **Read-Only:** P0, P3 (72 Songdo pairs), P8, P9 (8 proxy segments), P10–P13. | ORB explicitly labeled diagnostic/rejected (`P2.5`); P3 `NO-GO` (`4/72` = `5.56% > 2%`, official rerun disabled); P5/P6/P7 carry `NO-GO` full-phase gates (`DECLARED_NOT_INDEPENDENTLY_VERIFIED` chronology, temporal median heuristic); P8 deferred by owner; P9 calibration `<0.5 px` blocked; P10–P13 unauthorized/unimplemented. |
| **Supporting Views** | Case Overview, Evidence Explorer (9-mode Forensic Viewer), Module Comparison, Processing History, Verification Reports, System Diagnostics, Settings | Multi-mode viewer (`Single`, `Side-by-Side`, `Slider`, `Difference Heatmap`, `Overlay`, `Mask Overlay`, `Metadata`, `Synced Playback`, `Frame-by-Frame`), PNG snapshot export, separate frame annotations, full run/log/warning/artifact drawers, SHA-256 core preservation audit | Host `C:\Users\BDethan\Downloads\*` test folders show host-accessible notice if running inside restricted OS sandbox rather than user's Normal PowerShell session. |

---

## 3. Verified Live UI Screenshots

Rendered directly from live `uvicorn` (`127.0.0.1:8765`) + Headless Chrome (`1440x920`, `--no-proxy-server`) under `forensic_workbench/docs/screenshots/`:

1. `01_overview.png` (`249,688` bytes) — Case Overview dashboard, live M0–M4 cards, bottom timeline & annotation drawers.
2. `02_m2_integrity.png` (`124,690` bytes) — M2 Integrity & Provenance bundle builder/verifier & external boundary disclosures.
3. `03_m3_enhancement.png` (`199,394` bytes) — M3 Registry (10 live ops), CLAHE Gamma Math Card, DAG pipeline builder, and `LEAD` rejection trace.
4. `04_m4_roadmap.png` (`253,625` bytes) — M4 P0–P13 dynamic roadmap loaded from repository JSON/Markdown reports.
5. `05_m4_p3_songdo.png` (`191,281` bytes) — Read-only Songdo `P3_RUN_v1` 72-pair ledger + 4 identity-regression failures (`NO-GO`).
6. `06_diagnostics.png` (`155,574` bytes) — System Diagnostics live SHA-256 preservation verification readout (`1,942` checked, `0` modified, `0` missing).

---

## 4. Verification & Regression Test Results

All checks below were executed cleanly **after the final code edits**:

| Test / Check | Scope | Command (Normal PowerShell) | Latest Result |
|---|---|---|---|
| **Frontend TypeScript & Vite Build** | Type check (`tsc -b`) & production SPA bundle | `npm --prefix forensic_workbench\frontend run build` | **PASS** — `dist/index.html` (`0.45 kB`), `index-B1T4iccJ.css` (`2.62 kB`), `index-i1Akh_cN.js` (`267.38 kB`), exit `0` in `3.30s` |
| **Workbench API, Workflow & Preservation Suite** | Health, M0–M4 roadmap/reports, synthetic clip, M1 intake & fail-closed `.bin`, M2 bundle verify (`TIMESTAMP_NOT_INDEPENDENT`) + `independent_recompute.py`, M3 CLAHE + pixel diff + `LEAD` block, M4 P1/P2/P4/P5/P6/P7 execution, SHA-256 baseline match | `.\.venv-fixes\Scripts\python.exe -m pytest forensic_workbench/tests -v -rs` | **3 passed in 13.20s**, exit `0` (`0` failed, `0` skipped) |
| **Core Quick Security Sanity** | Read-only check proving core configuration tests remain clean | `.\.venv-fixes\Scripts\python.exe -m pytest cctv_forensics/tests/test_security_config.py -v -rs` | **4 passed in 0.09s**, exit `0` |
| **Live Server Probe & Headless UI Render** | Start `uvicorn` on `127.0.0.1:8765`, probe `/api/workbench/health` + `/`, capture 6 Chrome screenshots, clean terminate | Single-command Python subprocess test against `127.0.0.1:8765` | **PASS** — HTTP 200 healthy, SPA HTML `445` B, `6/6` PNG screenshots rendered (`124 KB`–`253 KB`) |
| **Protected Core File Hash Audit** | `verify_protected_preservation()` across baseline `PROTECTED_BASELINE_SHA256.json` | Python check via `reports_adapter.verify_protected_preservation()` | **PASS** — `1,942` checked, `0` workbench-modified, `0` missing (`intact: true`); `6` concurrent external M4 files disclosed below |

---

## 5. Protected Core & Source Video Preservation Verification

- **Protected Core Baseline (`forensic_workbench/docs/PROTECTED_BASELINE_SHA256.json`, captured `2026-11-25T09:05:52.327948+00:00`):**
  - Total baseline files checked: **`1,942`**
  - Files modified by workbench: **`0`**
  - Missing files: **`0`**
  - Overall integrity status: **`intact: true`**
- **Concurrent External M4 Work Disclosed (NOT touched or reverted by workbench):**
  - During parallel development in the repository, another M4 process updated `6` files (`m4_standalone/features.py`, `m4_standalone/temporal.py`, `reports/m4_standalone/P4_REACCEPTANCE_FINAL_v2/rows.jsonl`, `tests/m4_standalone/test_features.py`, `tests/m4_standalone/test_stabilization.py`, `tests/m4_standalone/test_temporal.py`). `verify_protected_preservation()` explicitly excludes only pre-approved concurrent M4 paths from failure and lists them transparently in System Diagnostics.
- **Source Video Corpus Check:**
  - Read-only verification confirmed `39` files intact under `vendor_samples/` totaling `544,301,386` bytes (`519.09 MiB`); no dataset files were copied, transcoded in place, or overwritten.

---

## 6. Dependencies & Files Created

### Frontend Dependencies (`forensic_workbench/frontend/package.json`)
- **Runtime:** `react` (`^18.3.1`), `react-dom` (`^18.3.1`), `lucide-react` (`^0.468.0`).
- **Dev/Build:** `typescript` (`^5.6.3`), `vite` (`^5.4.11`), `@vitejs/plugin-react` (`^4.3.4`), `@types/react` (`^18.3.12`), `@types/react-dom` (`^18.3.7`).
- Root `pyproject.toml` and `requirements-pinned.txt` were **not modified**; backend reuses existing `.venv-fixes` packages (`fastapi`, `uvicorn`, `pydantic`, `opencv-python`, `numpy`, `httpx`).

### Created Files (`48` non-runtime files under `forensic_workbench/`)
- **Launch & Docs (`forensic_workbench/`):** `start_workbench.ps1`, `README.md`, `docs/CAPABILITY_INVENTORY.md`, `docs/PROTECTED_BASELINE_SHA256.json`, `docs/WORKBENCH_IMPLEMENTATION_REPORT.md`, `docs/screenshots/{01_overview.png..06_diagnostics.png}`.
- **Backend (`forensic_workbench/backend/`):** `__init__.py`, `config.py`, `main.py`, `models.py`, `state.py`.
- **Adapters (`forensic_workbench/adapters/`):** `__init__.py`, `capabilities.py`, `m0_adapter.py`, `m1_adapter.py`, `m2_adapter.py`, `m3_adapter.py`, `m4_adapter.py`, `media_proxy.py`, `reports_adapter.py`.
- **Frontend (`forensic_workbench/frontend/`):** `index.html`, `package.json`, `package-lock.json`, `tsconfig.json`, `tsconfig.tsbuildinfo`, `vite.config.ts`, `src/{App.tsx,main.tsx,api.ts,types.ts,index.css}`, `src/components/{ForensicBadges.tsx,ForensicMediaViewer.tsx,OverviewAndExplorer.tsx,M1AndM2Views.tsx,M3AndCompareViews.tsx,M4WorkspaceView.tsx,HistoryReportsDiagnosticsSettings.tsx}`, plus built bundle `dist/{index.html,assets/index-B1T4iccJ.css,assets/index-i1Akh_cN.js}`.
- **Tests (`forensic_workbench/tests/`):** `__init__.py`, `test_workbench_backend.py`, `test_workbench_preservation.py`.

---

## 7. Exact Launch Commands (Native Windows)

Run from **Normal PowerShell (non-administrator)** (`Administrator PowerShell` is not needed):

```powershell
Set-Location -LiteralPath 'Z:\CCTV ANALYSIS PROJECT'
.\forensic_workbench\start_workbench.ps1
```

Then open **`http://127.0.0.1:8765`** in Edge or Chrome.  
For hot-reload frontend development in **Normal PowerShell (non-administrator)**:

```powershell
Set-Location -LiteralPath 'Z:\CCTV ANALYSIS PROJECT'
.\forensic_workbench\start_workbench.ps1 -DevMode
```

---

## 8. Remaining UI / Workbench Improvement Opportunities

1. Interactive browser Playwright suite covering button clicks/sliders inside Vite dev mode in addition to API + headless static render checks.
2. Client-side ROI bounding-box drag selector on video frames for M4 P5 OSD masking instead of coordinate numeric fields.
3. Optional streaming progress bar over WebSocket/SSE for long M4 P6 stabilization clips (`>30` frames).
4. Dedicated standalone test helper script for verifying external `C:\Users\BDethan\Downloads\*` owner CCTV containers directly from a desktop Normal PowerShell launch.
