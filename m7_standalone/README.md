# M7 Standalone Object Detection & Tracking (`m7_standalone`)

Standalone forensic object detection, instance segmentation, local within-recording tracking, classical background-subtraction & optical-flow motion analysis, ROI/line-crossing analytics, and best-frame crop extraction module for **PS-09 CCTV Forensic Enhancement**.

## Architecture & Models (Apache-2.0 / BSD-3-Clause)
- `yolox_nano` (`yolox_nano.onnx`, Apache-2.0, COCO-80)
- `yolox_s` (`yolox_s.onnx`, Apache-2.0, COCO-80)
- `rtmdet_ins_tiny` (`rtmdet_ins_tiny.onnx`, Apache-2.0, COCO-80 instance segmentation)
- `ssdlite320_mobilenet_v3` (`ssdlite320_mobilenet_v3_large.pth`, BSD-3-Clause, COCO-91)
- Traditional non-neural motion baselines: `frame_diff`, `mog2`, `knn`, `lucas_kanade`, `farneback` (all blobs tagged `UNCLASSIFIED_MOTION_REGION`).

## Forensic Integrity Safeguards
- Predicted-only track steps carry `is_predicted=True` and `observed_status="PREDICTED_ONLY"` separately from observed detections (`OBSERVED`).
- All track IDs are strictly job-local and recording-local (`local_scope_note`).
- Original vs enhanced comparisons tag enhancement-introduced detections as `ENHANCEMENT_ONLY`.
- Original evidence bytes are never overwritten; derived MP4/MKV/JSON/CSV/manifest outputs record pre/post SHA-256 checksums.

## Launching Standalone UI & API (`http://127.0.0.1:8777`)
```powershell
.\m7_standalone\start_m7.ps1
```
To verify model checksums or run CLI inference:
```powershell
$env:PYTHONPATH = "Z:\CCTV ANALYSIS PROJECT"
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
.\.venv-fixes\Scripts\python.exe -m m7_standalone.cli verify-models
```
