# AI_MODEL_VERIFICATION.md

**Offline Source Bundle:** `C:\Users\shreyas reddy\Desktop\CYBERLENS_DISTRIBUTION\CYBERLENS_AI_MODELS` (`222.33 MB`)  
**Installer Executed:** `.venv\Scripts\python.exe scripts\setup\setup_models.py --models-dir "..."`  
**Unified Registry Endpoint:** `GET /api/workbench/models?check_hash=true`

---

## 1. Category A Offline Models Installed & SHA-256 Verified (16 / 16)

All 16 required Category A model files were copied into `D:\CYBERLENS_WORK\CYBERLENS_PROJECT` and passed SHA-256 verification (`Required Missing: 0`):

| Module | Model ID / File | Target Relative Path | License Policy | Runtime Execution Status |
|---|---|---|---|---|
| **M5** | `aodnet_dehaze` (`aodnet_dehazer.onnx`) | `m5_standalone/models/onnx/` | Permissive / MIT | Installed, SHA-256 Verified (ONNX path) |
| **M5** | `retinexformer` (`retinexformer_lol_v2_real.onnx`) | `m5_standalone/models/onnx/` | Permissive / MIT | **Verified Executed Live** (Workflow C `41.48s` test after ONNX manager fix) |
| **M5** | `fastdvdnet` (`fastdvdnet.onnx`) | `m5_standalone/models/onnx/` | Permissive / BSD | Installed, SHA-256 Verified (ONNX path) |
| **M6** | `realesr_general_x4v3` (`realesr_general_x4v3.onnx`) | `m6_standalone/models/onnx/` | BSD-3-Clause | Installed, SHA-256 Verified |
| **M6** | `swinir_lightweight_x4` (`swinir_lightweight_x4.pth`) | `m6_standalone/models/weights/` | Apache-2.0 | Installed, SHA-256 Verified |
| **M7** | `yolox_nano` (`yolox_nano.onnx`) | `m7_standalone/models/onnx/` | Apache-2.0 | **Verified Executed Live** (Unified Goal & `verify_installation.py`) |
| **M7** | `yolox_s` (`yolox_s.onnx`) | `m7_standalone/models/onnx/` | Apache-2.0 | Installed, SHA-256 Verified |
| **M8** | `yolov9_t384_plate` (`yolov9_t384_plate.onnx`) | `m8_standalone/models/onnx/` | GPL-3.0 (Local Lab Demo) | **Verified Executed Live** (`sample_01_h264_indian_plate.mp4`) |
| **M8** | `ppocr_v4_rec` (`ch_PP-OCRv4_rec_infer.onnx`) | `m8_standalone/models/onnx/` | Apache-2.0 | **Verified Executed Live** (M8 ALPR) |
| **M8** | `parseq_tiny` (`parseq_tiny.pt`) | `m8_standalone/models/weights/` | Apache-2.0 | Installed, SHA-256 Verified |
| **M8** | `parseq_base` (`parseq_base.pt`) | `m8_standalone/models/weights/` | Apache-2.0 | Installed, SHA-256 Verified |
| **M9** | `yunet_2023mar` (`face_detection_yunet_2023mar.onnx`) | `m9_standalone/models/onnx/` | MIT | **Verified Executed Live** (`verify_installation.py` & live E2E) |
| **M9** | `scrfd_500m_bn` (`scrfd_500m_bn_fp32.onnx`) | `m9_standalone/models/onnx/` | MIT | Installed, SHA-256 Verified |
| **M10** | `osnet_ain_x1_0_vehicle_reid` (`.xml`, `.bin`, `.onnx`) | `m10_standalone/models/{openvino,onnx}/` | Apache-2.0 | **Verified Executed Live** (`runtime_used: "openvino"`, FAISS + M10 hub verified) |

---

## 2. Unified Model Hub Telemetry (`/api/workbench/models?check_hash=true`)

After registering M10 alongside M5–M9 in `cctv_forensics/integrated/model_hub.py`:
- **Total Registered Entries:** `33` (`M5: 6, M6: 10, M7: 4, M8: 6, M9: 4, M10: 3`)
- **Offline Present Entries:** Category A files present (`14` logical models across `M5–M10`, corresponding to the `16` verified physical files; `19` optional missing = Category B optional large downloads + Category C restricted models).
- **Biometric Compliance:** `biometric_identity_enabled: false` (`all(m["is_biometric_identity"] is False)`).
- **Memory Unload Coordinator:** Supports targeted `M5`–`M10` unloading via `POST /api/workbench/models/unload`.

---

## 3. Excluded Models Disclosure (Honest Status)

- **Category B Optional (`~1.9 GB` unbundled):** `restormer_*`, `nafnet_*`, `rtmdet_ins_tiny`, `gfpgan_v1_4`, `vehicle_reid_siglip2_naflex_512d`, `vehicle_dino_dinov2_int8` — not downloaded during offline setup; M10 UI/routes explicitly guard against missing offline weights with HTTP 400 guidance.
- **Category C License-Restricted (Excluded):** `zerodce_pp`, `yolov9_s608_plate`, `codeformer_v0_1` — intentionally excluded per `MODEL_LICENSES.md`.
