# MODEL_SETUP_GUIDE.md

CYBERLENS classifies every AI checkpoint transparently by **distribution permission**, **requirement tier**, and **runtime format**:

## 1. Category A — Core Bundled & Permissive (MIT / Apache-2.0 / BSD-3-Clause)
Included offline in `CYBERLENS_AI_MODELS/checkpoints/`. Installed automatically by `03_SETUP_MODELS.bat`:
- **M7 Objects/People:** `yolox_nano.onnx` (default CPU), `yolox_s.onnx`
- **M8 Number Plates & OCR:** `yolov9_t384_plate.onnx`, `ch_PP-OCRv4_rec_infer.onnx`, `parseq_tiny.pt`, `parseq_base.pt`
- **M9 Non-Biometric Faces:** `face_detection_yunet_2023mar.onnx`, `scrfd_500m_bn_fp32.onnx`
- **M10 Multi-Camera Re-ID:** `osnet_ain_x1_0_vehicle_reid.xml/.bin` (OpenVINO default) + `.onnx`
- **M5 / M6 Lightweight Permissive:** `aodnet_dehazer.onnx`, `retinexformer_lol_v2_real.onnx`, `fastdvdnet.onnx`, `realesr_general_x4v3.onnx`, `swinir_lightweight_x4.pth`

## 2. Category B — Optional Verified Downloads
Downloadable automatically with SHA-256 verification via `03_SETUP_MODELS.bat --download-optional`:
- **M5 / M6 Heavy AI Restoration (LEAD tier):** `restormer_real_denoising.onnx`, `restormer_deraining.onnx`, `restormer_motion_deblurring.onnx`, `restormer_defocus_deblurring.onnx`, `opencv_nafnet_motion_deblur.onnx`, `realesrgan_x2plus.onnx`, `realesrgan_x4plus.onnx`, `realesrnet_x4plus.onnx`, `swinir_color_car_jpeg40.pth`, `basicvsr_plusplus_vimeo90k_bi.pth`
- **M7 / M8 / M9 / M10 Optional:** `rtmdet_ins_tiny.onnx`, `ssdlite320_mobilenet_v3_large.pth`, `plate_rtdetr.onnx`, `GFPGANv1.4.pth`, `vehicle_reid_siglip2_naflex_512d.onnx`, `vehicledino_dinov2_int8.onnx`

## 3. Category C — License Restricted (Manual Acquisition Only)
Never redistributed in `CYBERLENS_AI_MODELS`:
- `zerodce_pp` (`CC BY-NC 4.0`, non-commercial research only)
- `yolov9_s608_plate` (`UNVERIFIED_ASSET_LICENSE`)
- `codeformer_v0_1` (`NTU S-Lab License 1.0`, non-commercial clause)
Exact upstream repositories, SHA-256 hashes, and target paths are recorded in `CYBERLENS_AI_MODELS/MODEL_INVENTORY.csv`.

## 4. Category D — Deduplicated Redundant Formats
Redundant `.pth` weights duplicating an active `.onnx` / `.xml` CPU checkpoint are omitted from default distribution to prevent bloat. Missing optional models never crash CYBERLENS — the UI and Model Hub display `Missing / Optional` cleanly.
