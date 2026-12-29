# M8 Standalone Automatic License Plate Recognition (`m8_standalone`)

Standalone forensic ALPR module featuring pretrained plate detection (`YOLOv9-T384-Plate` MIT, `Plate-RT-DETR` Apache-2.0), optional `M7StandaloneAdapter` vehicle-to-plate zooming, OpenCV homography rectification + single/double-line row splitting, readability quality gating (`UNREADABLE` honesty), ROI-only `M5/M6` restoration comparison with `LEAD` propagation, multi-frame sub-pixel alignment & Huber fusion, multi-engine OCR (`ch_PP-OCRv4_rec` CTC logits, `PARSeq-Tiny`/`Base` Transformer logits, `Tesseract` classical baseline), Indian RTO + BH-series grammar separated from visual recognition, and 3-workspace Graphite & Platinum UI (`:8778`).

## Launching (`http://127.0.0.1:8778`)
```powershell
.\m8_standalone\start_m8.ps1
```
To verify checksums or run CLI recognition:
```powershell
$env:PYTHONPATH = "Z:\CCTV ANALYSIS PROJECT"
$env:OPENVINO_TELEMETRY_OPT_OUT = "1"
.\.venv-fixes\Scripts\python.exe -m m8_standalone.cli verify-models
```
