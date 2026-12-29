# INSTALLATION_GUIDE.md

## Prerequisites
1. **Windows 10 or Windows 11 (64-bit)** — Standard non-administrator user account.
2. **Python 3.12 (64-bit)** (`https://www.python.org/downloads/windows/`) — Check *"Add python.exe to PATH"* during setup.
3. **FFmpeg (64-bit)** (`winget install Gyan.FFmpeg` or `https://www.gyan.dev/ffmpeg/builds/`) — Ensure `ffmpeg` and `ffprobe` are in `PATH`.
4. **Node.js LTS** — *Optional*, required only if you plan to edit `forensic_workbench/frontend/src/` and rebuild the UI.

## Step-by-Step Installation
1. Extract `CYBERLENS_PROJECT.zip` to a clean path (spaces are supported, e.g., `C:\Users\YourName\Documents\CYBERLENS\CYBERLENS_PROJECT`).
2. Extract `CYBERLENS_AI_MODELS.zip` beside `CYBERLENS_PROJECT` (`...\CYBERLENS\CYBERLENS_AI_MODELS`).
3. Double-click **`01_CHECK_SYSTEM.bat`** to confirm Python, FFmpeg, disk space, and port `8765`.
4. Double-click **`02_INSTALL.bat`** to create `.venv`, install `requirements-ai.txt` (CPU-only PyTorch, ONNX Runtime, OpenVINO, FAISS, FastAPI), initialize empty SQLite stores, and generate local development keys.
   - To force UI rebuild from source (requires Node.js): `02_INSTALL.bat -RebuildFrontend`
   - To force package upgrade: `02_INSTALL.bat -UpgradeDeps`
5. Double-click **`03_SETUP_MODELS.bat`** to verify and copy bundled Category A models into their module directories.
   - To download optional Category B heavy models from official URLs: `03_SETUP_MODELS.bat --download-optional`
6. Double-click **`06_VERIFY_INSTALLATION.bat`** to confirm end-to-end imports, models, H.264/H.265 decoding, M7/M8/M9 inference, and M10 endpoints pass.
7. Double-click **`04_START_CYBERLENS.bat`** to start CYBERLENS and open `http://127.0.0.1:8765`.
8. Double-click **`05_STOP_CYBERLENS.bat`** to cleanly stop the CYBERLENS server when finished.
