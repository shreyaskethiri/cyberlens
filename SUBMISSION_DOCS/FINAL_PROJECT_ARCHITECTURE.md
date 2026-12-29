# FINAL_PROJECT_ARCHITECTURE.md

**System:** CyberLens (PS-09) Unified CCTV Forensics & Analysis System  
**Primary Runtime Entry Point:** `forensic_workbench.backend.main:app` (`127.0.0.1:8765`)

---

## 1. Architectural Overview

CyberLens operates as a local-first, offline-capable digital video forensics workstation designed for Windows 11 CPU environments (`PyTorch CPU`, `ONNX Runtime`, `OpenVINO`, `FAISS CPU`, `OpenCV`, `PyAV`, `FFmpeg`).

```text
+-----------------------------------------------------------------------------+
|                        Web UI (React + TypeScript + Vite)                   |
|   forensic_workbench/frontend/dist  (served by FastAPI StaticFiles at /)    |
|  - Analysis (Automatic Unified Goal & Manual Tool Rack M4-M9)               |
|  - Cases & Consolidated Case Summary Export (JSON / MD / HTML)              |
|  - Multi-Camera Vehicle Re-ID (M10: Cameras, Clock, Sync Anchors, Route)    |
|  - Shared Viewer (Split/Slider/Diff, ROI, Snapshot PNG, Frame Annotations)  |
|  - Reports, Custody M1/M2 Integrity, Unified M5-M10 Model Registry          |
+--------------------------------------+--------------------------------------+
                                       | REST JSON + FileResponse
                                       v
+-----------------------------------------------------------------------------+
|             Unified FastAPI Backend (:8765) - forensic_workbench             |
|  backend/main.py  |  backend/m10_routes.py  |  backend/job_manager.py       |
|                                                                             |
|  Persistent Stores (forensic_workbench/workspace/):                         |
|   - workbench_state.json       (Sessions, Evidence, Annotations, Context)   |
|   - workbench_results.db       (Fingerprinted results & artifact lineage)   |
|   - workbench_jobs.db          (Background jobs & monotonic progress)       |
|   - m10_workbench/m10_cases.db (Cameras, clocks, sync anchors, Re-ID FAISS) |
|   - integrated_m1_m9.db        (SQLAlchemy Workflows A-F DB)                |
+--------------------------------------+--------------------------------------+
                                       | In-process Python Adapters
        +------------------------------+------------------------------+
        |                              |                              |
        v                              v                              v
+---------------+            +-------------------+          +-------------------+
|  M0-M4 Core   |            |   M5-M9 Modules   |          |    M10 Module     |
| cctv_forensics|            | m5..m9_standalone |          |  m10_standalone   |
| m4_standalone |            |  UnifiedModelHub  |          |  Extractor+FAISS  |
|  M2 Recompute |            |  GoalCoordinator  |          |  ClockSynchronizer|
+---------------+            +-------------------+          +-------------------+
```

---

## 2. Core Design Principles & Forensic Safeguards

1. **Read-Only Source Preservation:** Original evidence files are opened read-only and dual-hashed (`SHA-256` / `SHA3-256`). Derived artifacts, viewing proxies (`workspace/proxies`), lossless intermediates (`FFV1 .mkv`), and signed custody bundles reside strictly inside the isolated workspace.
2. **Tiered Evidentiary vs. Investigative Lead Separation:**
   - **Evidentiary (`D0`/`D1`):** Deterministic pixel math, container triage, geometric warping/deinterlacing, conservative spatial ops, and packet/frame integrity checks.
   - **Lead (`D2` / AI):** Generative face restoration (`GFPGAN`), neural low-light/dehaze (`Retinexformer`, `AOD-Net`), neural super-resolution (`SwinIR`, `RealESRGAN`), and `M10` cross-camera vehicle candidate links are explicitly watermarked/tagged as investigative leads requiring human confirmation.
3. **Strict Non-Biometric Boundary:** Person/face biometric recognition (`facial ID` / `person Re-ID`) is explicitly disabled across `M9`, `M10`, and `model_hub.py` (`is_biometric_identity: false`).
4. **M11–M13 Scope Boundary:** Plugin interfaces exist in `cctv_forensics/plugins/{interfaces,stubs}.py` as `NotImplementedError` stubs only; the Consolidated Case Summary Export enforces a prominent banner stating it is a technical dossier and **not** a BSA 2023 Section 63 court certificate.

---

## 3. Coexisting Auxiliary Entrypoints (Preserved)

- **`cctv_forensics/api/app.py` (`/api/v1/*`):** JWT-authenticated core REST API backed by SQLAlchemy (`forensics.db`); shares core `m1`–`m4` & `integrated` libraries in-process rather than running under `04_START_CYBERLENS.bat`.
- **`m5_standalone` – `m10_standalone` APIs (`:8775`–`:8780`):** Individual standalone development FastAPI apps preserved intact while Workbench integrates their Python engines directly in-process.
