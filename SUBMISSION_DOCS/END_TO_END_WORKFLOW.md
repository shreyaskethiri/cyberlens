# End-to-End Forensic Workflow (`END_TO_END_WORKFLOW.md`)

This document describes the complete, verified end-to-end execution workflow in the unified CyberLens (`PS-09`) Forensic Workbench running at `D:\CYBERLENS_WORK\CYBERLENS_PROJECT`.

---

## 1. High-Level Processing Sequence

```
  [0] System Launch (04_START_CYBERLENS.bat -> M0 Config & FastAPI :8765)
         |
         v
  [1] Session & Evidence Intake (POST /api/workbench/sessions, evidence import)
         |
         v
  [2] M1 Forensic Intake & Container Triage (SUPPORTED / PARTIAL / UNSUPPORTED + H.264/H.265/container check)
         |
         v
  [3] M2 Evidence Integrity, Custody Manifest & Independent Packet Recompute
         |   - Generates SHA-256 hashes & custody bundle
         |   - Runs scripts/independent_packet_recompute.py (--bundle / --video)
         |   - Signs timestamp (TSA_PROVIDER=SIMULATED in offline mode)
         v
  [4] Processing Path Selection (M3 Orchestration)
         |
         +---> [4A] Automatic Unified Goal (unified_goal -> M7 + M8 + M9)
         |       - M7: Vehicle/Person detection & tracking (RT-DETR/YOLOv8/ByteTrack)
         |       - M8: Indian license plate detection & CRNN OCR -> READABLE_CANDIDATE / NO_CANDIDATE_FOUND
         |       - M9: SCRFD face detection -> candidate frames / NO_CANDIDATE_FOUND
         |       - Produces consolidated Decision Trace & cropped artifacts
         |
         +---> [4B] Manual Enhancement & Restoration Chain (M4 -> M5 -> M6)
         |       - M4: Geometry/alignment (P2 register, P5 temporal, P7 interlace/comb, full stabilization)
         |       - M5: Low-light/dehaze/denoise (RetinexFormer/AOD-Net/FastDVDnet via Category A .onnx)
         |       - M6: Super-resolution & lossless FFV1 artifact chaining
         |       - Preview single-frame scope (start_frame=end_frame=curF) or batch job execution
         v
  [5] M10 Multi-Camera Correlation & Vehicle Re-Identification
         |   - Reuses precomputed M7 tracks, unified_goal, m8_find_plates & m8_m9 results
         |   - Applies camera clock offsets, recording-start timestamps & sync anchors
         |   - Extracts OSNet/FAISS embeddings on verified vehicle tracks + person bookmarks
         |   - Enforces Category-B offline model availability guard (HTTP 400 if unbundled)
         v
  [6] Non-Destructive Frame Annotations (SharedViewerAndTimeline)
         |   - Investigator adds time-coded notes at playhead, jumps to frame, or deletes annotations
         v
  [7] Consolidated M1-M10 Case Summary Export (JSON / Markdown / HTML)
             - Aggregates M1 intake, M2 integrity & recompute, M3-M9 jobs, M10 correlation, annotations
             - Explicitly marked: official_bsa_sec_63_certificate = false (non-certificate working report)
```

---

## 2. Step-by-Step Data & Persistence Contracts

1. **Workspace & Database Initialization (`forensic_workbench/backend/main.py`, `state.py`):**
   - On startup, FastAPI mounts the React `dist/` bundle and initializes SQLite (`workbench_results.db` inside `forensic_workbench/workspace/`).
   - Sessions store registered evidence items, job histories, `m2_verify_bundle` outputs, non-destructive `annotations`, and M10 workspace links.
2. **Evidence Triage (`M1` via `cctv_forensics`):**
   - Probes codec, container, frame count, and stream integrity via `ffprobe`/PyAV without altering the source bitstream.
3. **Integrity & Chain of Custody (`M2` + `m2_adapter.py`):**
   - Computes packet-level and file-level hashes, writes an immutable custody bundle, and runs `scripts/independent_packet_recompute.py` to independently confirm `packet_mismatch_count == 0`.
   - Under `TSA_PROVIDER=SIMULATED`, returns `TIMESTAMP_NOT_INDEPENDENT` cleanly while preserving packet recompute verification (`recompute_ok: true`).
4. **Orchestrated vs. Manual Video Analysis (`M3`–`M9`):**
   - **Automatic Goal (`unified_goal`):** Runs M7 object/person detection, M8 number plate detection/OCR, and M9 face detection with an explicit decision trace explaining why branches return `READABLE_CANDIDATE` vs `NO_CANDIDATE_FOUND` (e.g., negative control `sample_04_negative_empty.mp4` yields `NO_CANDIDATE_FOUND`).
   - **Manual Workspace:** Single-frame previews route through `Preview Frame` to the specific M4/M5/M6/M7/M8/M9 handler with `start_frame = end_frame = currentFrame`; full jobs chain lossless intermediate FFV1 outputs from M5 into M6 without generation loss.
5. **Multi-Camera Re-ID (`M10` + `m10_adapter.py` + `m10_routes.py`):**
   - Imports session evidence and pulls prior `unified_goal`, `objects_people_result`, `m8_result`, `plates_result`, `m8_find_plates`, and `m8_m9_find_faces_and_plates` detections.
   - Synchronizes camera clocks cleanly using `FFPROBE_PATH` / `shutil.which("ffprobe")` (no hardcoded developer drive letters).
   - Runs installed Category A ONNX Re-ID (`osnet_x1_0_vehicle_reid_512d.onnx` via OpenVINO/ONNX Runtime) and FAISS similarity search; blocks unavailable Category B weights with a clear HTTP 400 message and disabled UI selector.
6. **Audit-Safe Case Reporting (`case_summary_adapter.py`):**
   - Exports a self-contained case dossier in **JSON** (machine-readable), **Markdown**, or **HTML** (XSS-escaped) summarizing M1–M10 findings alongside non-destructive investigator annotations, while explicitly stating that it is **not** a statutory Bharatiya Sakshya Adhiniyam (BSA) 2023 Section 63 certificate.
