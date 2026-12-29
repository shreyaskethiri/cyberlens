# SYSTEM_REQUIREMENTS.md

## Measured Verification Environment
- **Operating System:** Microsoft Windows 10 / 11 (64-bit, non-administrator user account)
- **Python Version (Verified):** Python `3.12.9` (64-bit; Python `3.11.x`–`3.12.x` compatible)
- **Node.js / npm (Optional for Development Only):** Node `v24.21.0`, npm `11.19.0` (not required unless modifying/rebuilding React UI because pre-built `forensic_workbench/frontend/dist/` is included)
- **FFmpeg / FFprobe (Recommended):** FFmpeg `9.1` (used for MP4 viewing proxy creation & container inspection alongside built-in PyAV)
- **CPU / RAM Tested:** Intel Core i7 12th Gen, `16 GB RAM`

## Minimum vs. Recommended Specs
- **RAM:** `8 GB` minimum (small clips / sparse stride); **`16 GB` recommended** for full-clip H.264/H.265 inference
- **CPU:** Modern x86_64 multi-core CPU with AVX2 support (zero discrete GPU or CUDA required)
- **Disk Space:**
  - Before installation (archives extracted): ~`250 MB` (`CYBERLENS_PROJECT` + `CYBERLENS_AI_MODELS` offline core)
  - After `02_INSTALL.bat` & `03_SETUP_MODELS.bat`: ~`2.8–3.5 GB` (`.venv` Python + CPU PyTorch/OpenVINO/ONNX Runtime + core models)
  - Additional optional Category B AI checkpoints (if downloaded): up to ~`1.9 GB`
  - Workspace runtime outputs (proxies/artifacts during video jobs): allocate `5+ GB` free recommended

## Internet Requirements
- **During `02_INSTALL.bat`:** Internet required to download Python wheels into `.venv` (`pip install -r requirements-ai.txt`) unless pre-cached in a local wheelhouse.
- **During `03_SETUP_MODELS.bat`:** **Zero internet required** when using offline `CYBERLENS_AI_MODELS.zip`. Internet required only if running `03_SETUP_MODELS.bat --download-optional` for Category B extra models.
- **During Normal App Use (`04_START_CYBERLENS.bat`):** Runs **100% offline locally** (`http://127.0.0.1:8765`).
