# PS-09 Integrated M1–M9 Technical Contract

**Document Status:** Implemented & Verified (Strict M1–M9 Scope; M10–M13 Excluded)  
**Target Environment:** Native Windows (Intel Core i7-12th Gen CPU/iGPU, 16 GB RAM, No Mandatory CUDA/Docker/Linux)  
**Primary Authoritative Entrypoints:**
- Core Package: [cctv_forensics/integrated/](file:///z:/CCTV%20ANALYSIS%20PROJECT/cctv_forensics/integrated/__init__.py)
- Core FastAPI Router: [cctv_forensics/api/routes/integrated.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/cctv_forensics/api/routes/integrated.py) (`/api/v1/integrated/*`)
- Unified Workbench Adapter: [forensic_workbench/adapters/m5_m9_adapter.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/forensic_workbench/adapters/m5_m9_adapter.py)
- Workbench FastAPI Backend: [forensic_workbench/backend/main.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/forensic_workbench/backend/main.py)

---

## 1. Authoritative Data Contracts

Defined in [contracts.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/cctv_forensics/integrated/contracts.py):

| Schema / Helper | Role | Key Fields & Forensic Guarantees |
| --- | --- | --- |
| `WorkflowId` | Canonical integrated pipelines A–F | `workflow_a_restoration`, `workflow_b_object_investigation`, `workflow_c_restored_objects`, `workflow_d_plate_alpr`, `workflow_e_facial_restoration`, `workflow_f_multiframe_reconstruction` |
| `SharedEvidenceRef` | Single-intake immutable reference | `case_id`, `evidence_id`, `source_path`, `working_copy_path`, `source_sha256`, `working_sha256`, `codec`, `pix_fmt`, `bit_depth`, `color_space`, `width`, `height`, `fps`, `frame_count`, `duration_sec`, `timestamps_source`, `custody_verdict`, `is_local_simulation=True` |
| `SharedFrameRef` | Bounded per-frame digest & PTS reference | `evidence_id`, `source_frame_index`, `pts_us`, `raw_frame_sha256`, `width`, `height`, `bit_depth`, `color_space` |
| `SharedTransformRef` | M4 geometric warp/validity export | `frame_index`, `source_frame_index`, `reference_frame_index`, `matrix_3x3` (src→ref), `inverse_matrix_3x3` (ref→src), `dx`, `dy`, `action`, `eligible_for_fusion`, `validity_coverage` |
| `SharedROIRef` | Cross-module bounding box envelope | `roi_id`, `source_frame_index`, `pts_us`, `bbox_xyxy`, `source_bbox_xyxy`, `coordinate_space`, `proposal_source`, `class_name`, `track_id`, `confidence` |
| `SharedDerivedArtifactRef` | M2 provenance & hash record | `artifact_id`, `role`, `module`, `stage`, `storage_path`, `sha256`, `format_kind`, `tier`, `determinism_class`, `provenance_class`, `parent_sha256`, `model_id`, `model_sha256`, `watermarked`, `warnings` |
| `escalate_tier` | Monotonic provenance taint lock | Ensures any `lead` upstream step forces downstream artifacts and M7/M8/M9 evaluations to `lead`; never reverts to `evidentiary` |
| `project_bbox_inverse_homography` | Coordinate back-projection | Divides restored box by M6 `scale_factor` then projects corners via `inverse_matrix_3x3` clamped to source `(width, height)` |

---

## 2. Single-Intake & M2/M3 Foundation

Implemented in [foundation.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/cctv_forensics/integrated/foundation.py):

1. `ingest_and_register_once(db, case_id, evidence_id, source_path, ...)` runs `IntakeService.process_evidence_intake(...)` through M1+M2 once per evidence item, storing immutable evidence under WORM (`LocalSimulatedWORM` in local dev) and generating the lossless FFV1 MKV working copy when supported. Repeat calls with the same `evidence_id` return `load_shared_evidence_ref(db, evidence_id)` without re-ingesting.
2. `decode_working_frames(ev_ref, start_frame, end_frame, sample_stride)` verifies `source_sha256` via `EvidenceReader().verify_path(...)` before decoding frames with PyAV (`gray16le`, `bgr48le`, or `bgr24`).
3. `register_integrated_artifact(...)` hashes output binaries/manifests (`hash_file_dual_streaming`), creates/reuses an integrated `Recipe`, registers `DerivedArtifact` via `ProvenanceTracker`, and appends an `INTEGRATED_ARTIFACT_REGISTERED` record into `ForensicAuditLogger`.

---

## 3. Cross-Module Signal & Data Flows

```
  Immutable Evidence (M1/M2) ──▶ M3 Orchestrator (IntegratedWorkflowConfig)
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
  M4 Geometry                   M5 Photometric                M7 Detection/Tracking
  - SIFT/ORB + RANSAC           - D0 DSP & LEAD AI            - Original or Restored video
  - P4 Reliability Gate         - 3-ch IR Mono Lock           - Homography-compensated diff
  - stabilize_static()          - Preserves uint8/uint16      - ByteTrack / BoT-SORT tracks
        │                             │                       - ENHANCEMENT_ONLY flag vs Orig
        ├──────────────┬──────────────┘                             │
        │  matrix_3x3  │                                            ├─▶ M8 ALPR (Vehicle ROI + M4/M5/M6 prov.)
        │  valid_mask  ▼                                            │
        └─────────▶ M6 Detail Restoration                           └─▶ M9 Facial Restore (Head ROI, ZERO biometrics)
                    - M4-aware Multi-Frame Fusion                           │
                    - Consistency Gate Verdict                              ▼
                    - scale_factor export ───────────────▶ project_bbox_inverse_homography ──▶ M2 DerivedArtifact + Export MP4
```

### Mandatory Forensic & Governance Guarantees Applied Across M1–M9
1. **Source Immutability:** Original input videos are strictly read-only; verified with `EvidenceReader().verify_path(source_path, source_sha256)` after every integrated run (`source_unmodified = True`).
2. **IR Monochrome Lock (Fixed in Stage 3):** M5 `_frame_to_ai_rgb01` and `_ai_rgb01_to_frame` lock 3-channel gray/IR frames (`B == G == R` or `is_ir_suspected`) to neutral grayscale outputs even under neural restoration.
3. **Homography Motion Compensation (Fixed in Stage 3):** M7 `MotionAndFlowAnalyzer` applies full 3x3 perspective (`cv2.warpPerspective`) / affine (`cv2.warpAffine`) transform compensation from M4 instead of translation-only shifts.
4. **M8 Provenance Continuity (Fixed in Stage 3):** `M8PlateInput` accepts and records `m4_transform`, `m5_applied`, `m6_applied`, `m6_consistency_verdict`, and `upstream_step_ids` directly into `M8PlateObservation.provenance`.
5. **Biometric & Identity Prohibition:** `biometric_identity_enabled = False` across M7, M8, and M9. M9 contains zero ArcFace/identity embeddings or demographic classifiers; M8 contains zero automatic license-plate owner/PII lookups; M7 tracks are strictly job-local (`recording-local`).
6. **LEAD Watermarking:** Whenever any stage in `IntegratedWorkflowResult` escalates `effective_tier` to `"lead"`, downstream M7/M8/M9 metadata record `lead` source tier (`ai_reconstructed_input_analysis`), and exported viewing MP4 files receive a `"LEAD — INVESTIGATIVE USE ONLY (NON-EVIDENTIARY)"` overlay when `watermark_lead_outputs=True`.
7. **Local Development Notice:** `LocalSimulatedWORM`, `ForensicSigner` local keys, and `TSA_PROVIDER=SIMULATED` reflect local prototype verification only (`is_local_simulation=True`), not hardware WORM compliance or external CA/TSA legal admissibility.

---

## 4. Shared Model Registry & Memory Management

Implemented in [model_hub.py](file:///z:/CCTV%20ANALYSIS%20PROJECT/cctv_forensics/integrated/model_hub.py):

- `get_unified_model_catalog(check_hash=False)` unifies all **29** verified models across M5 (`6`), M6 (`10`), M7 (`4`), M8 (`5`), and M9 (`4`).
- `unload_all_model_caches(target_module=None)` evicts cached PyTorch / ONNX Runtime / OpenVINO sessions cleanly and runs `gc.collect()` to keep RAM bounded under 16 GB Windows targets.
- `enforce_memory_budget(max_rss_mb=6144.0)` triggers eviction if RSS crosses the budget threshold.

---

## 5. Integrated API Surface

### Core Platform (`/api/v1/integrated/*` — JWT Protected)
- `POST /api/v1/integrated/evidence/intake-once`
- `GET /api/v1/integrated/evidence/{evidence_id}`
- `POST /api/v1/integrated/workflows/run`
- `GET /api/v1/integrated/models`
- `POST /api/v1/integrated/models/unload`

### Forensic Workbench (`/api/workbench/*` — `127.0.0.1:8765`)
- `GET /api/workbench/m5_m9/capabilities`
- `GET /api/workbench/models`, `POST /api/workbench/models/unload`
- `POST /api/workbench/m5/analyze`, `POST /api/workbench/m5/preview`
- `POST /api/workbench/m6/preview`
- `POST /api/workbench/m7/analyze`
- `POST /api/workbench/m8/alpr`
- `POST /api/workbench/m9/restore`
- `POST /api/workbench/workflows/run`
