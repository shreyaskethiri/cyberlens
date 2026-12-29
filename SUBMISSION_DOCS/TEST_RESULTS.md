# Test Results (`TEST_RESULTS.md`)

This document records the actual verification, pytest suite, and live HTTP end-to-end execution results observed on the working environment (`D:\CYBERLENS_WORK\CYBERLENS_PROJECT`) using Python `3.12.10` (`64-bit`), Windows 11, and the 16 verified Category A models. No results are extrapolated or fabricated; pre-final-edit and post-final-edit runs are separated explicitly, and all failed, skipped, or excluded checks are named with their root causes.

---

## 1. Post-Final-Edit Verification Runs (Clean Current Codebase)

These checks ran **after all source, frontend, and `.ps1` launcher edits were complete**:

| Check | Command | Scope | Result | Timing |
|---|---|---|---|---|
| Targeted Integration & Export Tests | `pytest forensic_workbench\tests\test_audit_fixes_and_m10_export.py -v` | 3 new integration tests covering M2 recompute, bundled reports, M10 Model Hub registration, M10 `unified_goal`/`m8_find_plates`/`m8_m9_find_faces_and_plates` reuse, synchronizer Z-drive removal | **3 passed, 0 failed** | `14.88s` |
| System Prerequisite Check | `scripts\setup\check_system.ps1` | Windows 11, RAM (`15.8 GB`), `D:` free (`150.62 GB`), Python `3.12.10`, Node `v24.15.0`, `dist\index.html`, FFmpeg, 5 core models, port `8765` | **Exited `0`** (`[SUMMARY] System check completed cleanly.`) | < 5s |
| Installer & Runtime Smoke Verification | `python scripts\setup\verify_installation.py` | Runtime portability checks, `14/33` M5–M9 checkpoints + M10 OSNet present, H.264 & H.265 ingestion, Automatic M7+M8+M9+Decision Trace, Manual M5 on H.265, M10 endpoint | **Passed** (`[SUCCESS] ALL PORTABILITY & RUNTIME VERIFICATION CHECKS PASSED!`) | Included in E2E session |
| Live Unified Workbench HTTP E2E | `start_cyberlens.ps1 -NoBrowser` -> `verify_live_e2e.py` -> `stop_cyberlens.ps1` | Live Uvicorn backend + built Vite frontend on `http://127.0.0.1:8765` | **Passed** (clean shutdown of PID `15640`) | `2m16s` total suite |

### 1.1 Live HTTP End-to-End API Observations (`verify_live_e2e.py`)

| Test Area | Endpoint / Flow Verified | Observed Actual Output | Status |
|---|---|---|---|
| Frontend & Health | `GET /`, `GET /api/workbench/health` | `frontend_200: true`, `health.status: "HEALTHY"`, `m0_python: "3.12.10"`, `m0_ffmpeg: true` | **PASS** |
| Unified Model Hub | `GET /api/workbench/models` | `hub_by_module`: `{"M5": 6, "M6": 10, "M7": 4, "M8": 6, "M9": 4, "M10": 3}` (`33` total) | **PASS** |
| Verification Reports | `GET /api/workbench/reports` | `reports_available: 9` (excluded `docs/evidence/`, `reports/`, `verification_workspace/` cleanly separated) | **PASS** |
| Media Ingestion (`sample_media/`) | Import all 5 bundled clips | Imported `sample_01_h264_indian_plate.mp4`, `sample_02_h265_motion.mp4`, `sample_03_lowlight_cctv.mp4`, `sample_04_negative_empty.mp4`, `sample_05_multi_cam_b.mp4` | **PASS** |
| M1 Forensic Intake (`sample_01`) | M1 intake + validation | `{"verdict": "SUPPORTED", "accepted": true}` | **PASS** |
| M2 Custody & Recompute (`sample_01`) | Custody sign (`TSA_PROVIDER=SIMULATED`) + `independent_packet_recompute.py` | `{"verdict": "TIMESTAMP_NOT_INDEPENDENT", "recompute_ok": true}` (expected simulated-TSA verdict in offline/dev mode; packet check passed with `0` mismatches) | **PASS** |
| Negative Control (`sample_04`) | Negative empty video processing | `"NO_CANDIDATE_FOUND"` (no false detections) | **PASS** |
| M3 + M5 -> M6 Chaining | M3 orchestration + M5 RetinexFormer ONNX -> M6 lossless FFV1 chain | `{"m3_ok": true, "m5_job": "SUCCEEDED", "m6_chained_job": "SUCCEEDED"}` | **PASS** |
| M4 Geometry Diagnostics | M4 P5 temporal, P7 interlace/comb, full M4 stabilize | `{"p5_frames": 6, "p7_comb": 0.806058, "m4_full_video": "SUCCEEDED"}` | **PASS** |
| Unified Automatic Goal (`sample_01`) | `unified_goal` M7 + M8 + M9 | `{"status": "SUCCEEDED", "branches": {"objects_people": "NO_CANDIDATE_FOUND", "plates": "READABLE_CANDIDATE", "faces": "NO_CANDIDATE_FOUND"}, "object_tracks": 0, "plate_observations": 2, "face_count": 0}` | **PASS** |
| M10 Multi-Camera (`sample_01` + `sample_05`) | Camera sync, 1 sync anchor, 1 person bookmark, OSNet ONNX Re-ID (`openvino`) | `{"tracks": 0, "candidates": 0, "sync_anchors": 1, "bookmarks": 1, "runtime_used": "openvino"}` *(0 car tracks expected because synthetic clips contain plate crops rather than full vehicle bodies)* | **PASS** |
| Annotations & Case Summary Export | Add annotation + M1–M10 export (`json`, `md`, `html`) | `{"evidence_count": 5, "result_count": 7, "annotation_count": 1, "m10_initialized": true, "json_bytes": 64653, "md_bytes": 5727, "html_bytes": 7536}` | **PASS** |

---

## 2. Targeted M5 ONNX End-to-End Re-Verification (Post-M5 Fix)

After fixing `m5_standalone/inference/manager.py` so Category A `.onnx` weights execute natively without unbundled `.pth` weights:

| Command | Scope | Result | Timing |
|---|---|---|---|
| `pytest tests\test_end_to_end_m1_m9.py -k test_workflows_a_through_f_end_to_end` | Workflows A–F end-to-end across M1–M9 | **1 passed, 4 deselected** | `41.48s` |

---

## 3. Broad Pre-Final-Tweak Test Suites (Snapshot Disclosure)

> [!NOTE]
> The broader suites below ran after all major fixes (M2, M4, M5 ONNX, M10 Model Hub/UI, Annotations, Case Summary Export), **prior** to the final 2-line `m8_result` key alignment in `m10_adapter.py` (which is separately verified post-final-edit in Section 1) and the `.ps1` BOM encoding fix. Every failure, skip, and exclusion is disclosed below.

| Suite / Scope | Command Context | Passed | Failed | Skipped | Errors | Exact Disclosed Causes of Non-Passing Items |
|---|---|---|---|---|---|---|
| `forensic_workbench/tests/` | Full directory (`54` collected) | **39** | **15** | 0 | 0 | **11** failures due to excluded `storage/test_media_authorized/` clips not bundled in `CYBERLENS_DISTRIBUTION`; **3** `verify_protected_preservation` baseline manifest mismatches (`modified_count=134` / `excluded_distribution_count=1662` already present on the untouched source bundle); **1** `m10_adapter` test key mismatch subsequently fixed & re-verified 3/3 in Section 1. |
| `m10_standalone/tests/` | Full M10 suite (`7` collected) | **6** | **1** | 0 | 0 | **1** failure (`test_c_and_d_quality_biometric_block_and_both_reid_models`) on missing Category B `vehicle_reid_siglip2_naflex_512d.onnx`. Includes **passing** `test_g_h_i_j_end_to_end_pipeline_reviews_timeline_route_exports_and_api` exercising real vehicle detection, FAISS Re-ID matching, reviews, timeline, route graph, and exports. |
| Root `tests/` + `test_end_to_end_m1_m9.py` | `30` collected (before M5 ONNX fix) | **28** | **2** | 0 | 0 | `test_workflows_a_through_f_end_to_end` initially failed looking for `retinexformer_lol_v2_real.pth` (fixed & passed in Section 2); `test_model_hub_and_coordinate_inversion` asserted old `30`-model count (`33` after registering M10) and Category B `all_files_present`. |
| `cctv_forensics/tests/` | Excluding 2 collection-error files (`test_b06_real_media_intake.py`, `test_track_a_intake_matrix.py` lacking excluded fixtures) | **369** | **59** | **42** | **13** | Failures/errors caused by excluded `vendor_samples/`, `track_a_generated_v2/`, `verification_workspace/independent_recompute.py`, `docker-compose.yml`, host OpenSSL not installed, unset `CCTV_TEST_MODE=1` PostgreSQL/MinIO services, and `.env` `JWT_SECRET` isolation checks. |
| `test_m4_video_pipeline.py` | M4 standalone video pipeline | **15** | **2** | **2** | 0 | **2** failures on missing excluded `track_a_generated_v2/` clips. |
| M4–M9 Standalone Core Unit Tests | `m4`–`m9` unit suites | **68** | **8** | 0 | 0 | `m5/test_operations.py`: **5** failed due to optional `bm3d` not in `requirements*.txt` or `DEPENDENCY_INVENTORY.csv`; `m7`: **1** failed on Category B `rtmdet_ins_tiny`; `m8`: **1** failed on Category C `yolov9_s608_plate`; `m9`: **1** failed on Category B/C `all_verified`. |

---

## 4. Test Verdict Summary

- **Verified Working End-to-End (CPU, Category A Models):** M0, M1, M2 (simulated TSA + independent packet recompute), M3, M4 (diagnostics & full video), M5 (`retinexformer`/`aodnet`/`fastdvdnet` ONNX), M6, M7, M8, M9, M10 (OSNet ONNX + FAISS + sync/anchors/bookmarks + UI + Case Summary export), Workbench API, and Vite/React frontend.
- **Not Applicable / Excluded from Offline Distribution:** Category B optional models, Category C license-restricted models, `bm3d` optional denoiser, host OpenSSL RFC 3161 signing, PostgreSQL/MinIO Docker services, excluded private vendor/court media (`vendor_samples/`, `track_a_generated_v2/`, `storage/test_media_authorized/`), and M11–M13 (`NotImplementedError` stubs).
