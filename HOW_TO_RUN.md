# CYBERLENS — Illustrated Step-by-Step User Manual (`HOW_TO_RUN`)

This guide walks through setting up, launching, operating, and stopping CYBERLENS on a clean Windows 10/11 laptop.

---

## 1. Downloading and Extracting the Package
Place the distributed ZIP files into a clean local folder (paths containing spaces are supported, e.g., `D:\Projects\CYBERLENS`):
1. Extract **`CYBERLENS_PROJECT.zip`** -> `CYBERLENS_PROJECT/`
2. Extract **`CYBERLENS_AI_MODELS.zip`** beside it -> `CYBERLENS_AI_MODELS/`

## 2. Required Software
- **Windows 10 / 11 (64-bit)** (non-administrator standard user account works cleanly).
- **Python 3.12 (64-bit):** Install from `https://www.python.org/downloads/windows/` with **"Add python.exe to PATH"** checked.
- **FFmpeg & FFprobe:** Recommended for proxy transcode (`winget install Gyan.FFmpeg` or `https://www.gyan.dev/ffmpeg/builds/`).
- **Node.js LTS (Optional):** Required *only* if you plan to modify and rebuild React frontend files (`forensic_workbench/frontend/src/`). Pre-built UI assets are already included.

## 3. Running Setup Scripts
Inside `CYBERLENS_PROJECT/`:
1. Double-click **`01_CHECK_SYSTEM.bat`** — Verifies Python, FFmpeg, disk space, RAM, and port `8765`.
2. Double-click **`02_INSTALL.bat`** — Creates a fresh `.venv`, installs CPU-compatible Python + AI libraries (`requirements-ai.txt`), initializes blank SQLite databases, and creates a unique first-run local security secret.
3. Double-click **`03_SETUP_MODELS.bat`** — Copies & SHA-256 verifies bundled Category A checkpoints from `../CYBERLENS_AI_MODELS/` (`yolox_nano`, `yolox_s`, `yolov9_t384_plate`, `ch_PP-OCRv4_rec_infer`, `parseq_tiny`, `parseq_base`, `yunet_2023mar`, `scrfd_500m_bn`, `osnet_ain_x1_0`, lightweight M5/M6 ONNX).
   - *Optional Heavy Models (Category B):* Run `03_SETUP_MODELS.bat --download-optional` when connected to internet.
4. Double-click **`06_VERIFY_INSTALLATION.bat`** — Executes end-to-end checks on `sample_media/` (H.264, H.265, Automatic, Manual M5, M7/M8/M9/M10).

## 4. Starting & Opening CYBERLENS
Double-click **`04_START_CYBERLENS.bat`**. The launcher checks health on `http://127.0.0.1:8765/api/workbench/overview` and opens your browser automatically once ready.

## 5. Uploading Footage & Running Automatic Mode
![CYBERLENS Automatic Mode](docs/screenshots/ui_automatic_1366x768.png)

1. Click **Change footage** (or drag and drop an MP4 H.264/H.265 file anywhere onto the window). Originals remain strictly read-only.
2. Under **What to analyze**, check **Vehicles**, **People**, **Number plates**, and/or **Face regions**.
3. Pick a **Processing profile** (`Fast`, `Balanced`, `Thorough`, or `AI-assisted`) and click **Start Analysis**.
4. Live progress shows each completed step (`Footage verified`, `Checking lighting, contrast & clarity`, etc.). After completion, click **View analysis decisions** to inspect metrics and reasons.

## 6. Using Manual Workspace, Changing Parameters & Reviewing Findings
![CYBERLENS Manual Workspace](docs/screenshots/ui_manual_1920x1080.png)

1. Click **Manual** in the top switcher (`http://127.0.0.1:8765/?mode=manual`).
2. Browse **Geometry (4)**, **Visibility (44)**, **Detail (30)**, **Objects**, **Plates**, or **Faces** on the left rack.
3. Adjust sliders or exact numbers in the right **Parameter Inspector**, click **Preview Frame** to check a single frame, or **Apply Step to Chain** to chain non-destructive lossless (`FFV1 MKV`) versions shown along the bottom bar.
4. In **Review findings**, click any plate candidate, vehicle/person track, or face region to seek the video directly to its exact source frame (`Frame #` + bounding box highlight). Use **Side-by-Side / Wipe / Diff** cleanly.

## 7. Accessing Multi-Camera (M10) & Exporting
![CYBERLENS Multi-Camera M10](docs/screenshots/ui_multicam_1536x864.png)

- Click **Multi-Camera** in the left sidebar (`http://127.0.0.1:8765/?nav=multicam`) to register multiple cameras, adjust clock offsets, and run cross-camera vehicle appearance correlation.
- Use **Export PNG** or M10 **JSON / CSV** export buttons to save evidence-linked artifacts.

## 8. Stopping & Restarting Safely
- Double-click **`05_STOP_CYBERLENS.bat`** to gracefully release loaded AI models, close server handles, and free port `8765` while preserving all cases and results.
- Double-click **`04_START_CYBERLENS.bat`** anytime later to reopen CYBERLENS.

## 9. Common Issues
See `TROUBLESHOOTING.md` for solutions to Python PATH issues, missing FFmpeg, port `8765` conflicts, out-of-memory stride adjustment, and model checksum recovery.
