# Official Demonstration Guide (`DEMONSTRATION_GUIDE.md`)

**Target Audience:** Tamil Nadu Police Technical Evaluation Panel & Project Submission Video Recording  
**Application Entry Point:** Unified Forensic Workbench (`http://127.0.0.1:8765`) from `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`

---

## 1. Honest Disclosure Regarding Pre-Existing Demonstration Video

> [!IMPORTANT]
> **Video Analysis Finding (Stage / Phase 7):** A thorough recursive inspection of `C:\Users\shreyas reddy\Desktop\CYBERLENS_DISTRIBUTION` confirmed that **zero recorded demonstration videos (`.mp4`/`.avi`/`.mkv` screen recordings) were included** in the original shared bundle. All `.mp4` files inside `sample_media/` are short **synthetic input test fixtures** designed for automated/manual processing rather than walkthrough recordings.  
> Consequently, this guide defines the **verified live demonstration sequence** so you can record a genuine, repeatable submission video directly from the unified CyberLens workbench on this laptop.

---

## 2. Pre-Demo Preparation (5 Minutes Before Recording)

1. Open Command Prompt or PowerShell in `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`.
2. Verify system readiness:
   ```bat
   01_CHECK_SYSTEM.bat
   ```
3. Launch the unified application:
   ```bat
   04_START_CYBERLENS.bat
   ```
   Wait until `http://127.0.0.1:8765` loads in your browser and the top status bar reports **HEALTHY** (`Python 3.12.10`, `FFmpeg OK`).
4. Confirm synthetic sample files are ready in `D:\CYBERLENS_WORK\CYBERLENS_PROJECT\sample_media\`:
   - `sample_01_h264_indian_plate.mp4` — H.264 synthetic clip with an Indian license plate (automatic detection + OCR + M2 verification).
   - `sample_02_h265_motion.mp4` — H.265/HEVC clip demonstrating codec normalization & M5/M6 manual enhancement.
   - `sample_03_lowlight_cctv.mp4` — Low-light clip for M5 RetinexFormer ONNX enhancement.
   - `sample_04_negative_empty.mp4` — Negative control clip proving zero false-positive hallucination (`NO_CANDIDATE_FOUND`).
   - `sample_05_multi_cam_b.mp4` — Secondary camera clip for M10 multi-camera clock sync, sync anchors, and person bookmarks.

---

## 3. Step-by-Step Live Demonstration Script (Recommended 6–8 Minute Flow)

| Scene | UI Screen / Action | Exact Steps to Perform | Verified Output to Highlight to Reviewers |
|---|---|---|---|
| **Scene 1: System Health & Architecture** | **Diagnostics / Model Hub** | Open Settings/Diagnostics and Model Hub (`M5–M10`). | Show `33` registered models across `M5 (6)`, `M6 (10)`, `M7 (4)`, `M8 (6)`, `M9 (4)`, `M10 (3)`, `16` Category A offline files active, CPU/OpenVINO ready, and `9` bundled engineering reports. |
| **Scene 2: Session & Evidence Intake (M1 + M2)** | **Evidence & Custody Tab** | Create/open a case session -> Import `sample_01_h264_indian_plate.mp4` -> Click **M1 Intake** & **M2 Verify + Recompute**. | M1 reports `SUPPORTED` (`accepted: true`). M2 runs `independent_packet_recompute.py`, shows `recompute_ok: true` (`0` packet mismatches), and honestly discloses `TIMESTAMP_NOT_INDEPENDENT` under offline `SIMULATED` TSA. |
| **Scene 3: Automatic Forensic Pipeline (M3 + M7/M8/M9)** | **Automatic / Goal Workspace** | Select `sample_01_h264_indian_plate.mp4` and run **Unified Goal** (`unified_goal`). Then repeat quickly on `sample_04_negative_empty.mp4`. | On `sample_01`: shows `SUCCEEDED`, `plates: READABLE_CANDIDATE` (`2` plate observations), `objects_people: NO_CANDIDATE_FOUND`, `faces: NO_CANDIDATE_FOUND` with full Decision Trace. On `sample_04`: proves scientific honesty with `NO_CANDIDATE_FOUND` across branches (no fabricated boxes). |
| **Scene 4: Manual Enhancement & Restoration (M4 -> M5 -> M6)** | **Manual Workspace** | Select `sample_02_h265_motion.mp4` (or `sample_03_lowlight_cctv.mp4`) -> Use **Preview Frame** (`single_frame` scope at current playhead) -> Run **M4 Diagnostics / Stabilize** (`P5`/`P7`) -> Run **M5 RetinexFormer ONNX -> M6 Super-Resolution FFV1 Chain**. | Single-frame preview updates immediately at the exact frame; M4 reports interlace/comb & motion telemetry; M5 & chained M6 jobs reach `SUCCEEDED` producing lossless FFV1 restoration output. |
| **Scene 5: Multi-Camera Synchronization & Re-ID (M10)** | **Multi-Camera Workspace** | Open M10 workspace with `sample_01` + `sample_05` -> Adjust camera clock offset -> Add a **Sync Anchor** and a **Person Bookmark** -> Show Model Selector (`OSNet Category A` enabled; unbundled `Category B` visibly disabled). | Shows cross-camera timeline controls, `1` sync anchor, `1` person bookmark, and `runtime_used: "openvino"` executing locally (explain that Category B SigLIP2 is safely guarded offline, and `sample_01`/`sample_05` are plate crops rather than full vehicle bodies — full Re-ID car matching is validated in `m10_standalone` tests). |
| **Scene 6: Frame Annotations & Consolidated Report** | **Viewer + Export Tab** | Pause on the plate frame -> Add an investigator **Frame Annotation** -> Click annotation to jump frame -> Click **Export Case Summary (`HTML` / `MD` / `JSON`)**. | Opens clean standalone HTML forensic report containing M1–M10 findings, recompute results, annotations, and explicit notice that it is a **technical working summary** (distinct from a statutory BSA 2023 Section 63 certificate). |
| **Scene 7: Clean Shutdown** | **Terminal / Batch Script** | Run `05_STOP_CYBERLENS.bat`. | Cleanly stops background FastAPI/Uvicorn server PID and releases port `8765`. |

---

## 4. What NOT to Claim or Demonstrate Live

- **Do NOT demonstrate M11–M13** as live tools — disclose them upfront as unimplemented `NotImplementedError` roadmap stubs.
- **Do NOT claim Category B or Category C models** are installed — demonstrate only verified Category A models (`16/16` files).
- **Do NOT present the HTML/JSON Case Summary Export as a court-admissible BSA 2023 Section 63 Certificate** — highlight the built-in UI/JSON safeguard distinguishing it (`official_bsa_sec_63_certificate: false`) and the simulated offline timestamp disclosure.
- **Optional `bm3d` denoiser & external PostgreSQL/MinIO/OpenSSL:** Keep offline desktop SQLite + Category A ONNX active; do not run optional third-party `bm3d` tests during the live walkthrough.
