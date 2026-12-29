# TROUBLESHOOTING.md

| Issue | Solution |
|---|---|
| **Python not found** | Install Python 3.12 (64-bit) from `python.org` and check **Add python.exe to PATH**, then re-run `01_CHECK_SYSTEM.bat`. |
| **Incompatible Python version (e.g. 3.13/3.9)** | PyTorch/OpenVINO/FAISS CPU wheels target Python `3.11`–`3.12`. Install Python `3.12.x` alongside and invoke with `py -3.12`. |
| **Missing pip / venv failure** | Ensure Python installation includes `pip` and `venv` (`python -m ensurepip --upgrade`). Ensure folder path is writable by your standard Windows user. |
| **Dependency conflicts** | Delete the `.venv` folder inside `CYBERLENS_PROJECT` and run `02_INSTALL.bat` cleanly; inspect `forensic_workbench\workspace\logs\install_*.log`. |
| **Node.js not found / npm failure** | Not needed for daily use (`forensic_workbench\frontend\dist\` is pre-built). Only needed if running `-RebuildFrontend` or modifying React UI. |
| **Missing FFmpeg / FFprobe** | Install FFmpeg (`winget install Gyan.FFmpeg`) and restart your terminal so `ffmpeg` and `ffprobe` resolve in `PATH`. |
| **Port 8765 already occupied** | Run `05_STOP_CYBERLENS.bat` first. If another app holds port 8765, override `CYBERLENS_PORT` or pass `-Port 8766` to `scripts\setup\start_cyberlens.ps1`. |
| **Missing AI model / checksum mismatch** | Re-run `03_SETUP_MODELS.bat` with `CYBERLENS_AI_MODELS/` placed beside `CYBERLENS_PROJECT/`. Corrupt `.part` files are discarded automatically. |
| **ONNX Runtime / OpenVINO errors** | Confirm you ran from `04_START_CYBERLENS.bat` (sets `OPENVINO_TELEMETRY_OPT_OUT=1`, `KMP_DUPLICATE_LIB_OK=TRUE`). Check CPU AVX2 support. |
| **Out-of-memory conditions (16 GB laptop)** | Set higher `Frame Stride` (e.g. `4` or `5`) or trim `Start/End frame` scope instead of scanning entire 4K recordings at `stride=1`. |
| **Browser did not open automatically** | Manually open `http://127.0.0.1:8765` after `04_START_CYBERLENS.bat` prints `[READY]`. |
| **Backend fails to start / DB error** | Check `forensic_workbench\workspace\logs\server_stderr.log`. If a corrupted empty DB exists, close CYBERLENS (`05_STOP_CYBERLENS.bat`) and rename `workbench_*.db`. |
| **Frontend blank page** | Verify `forensic_workbench\frontend\dist\index.html` exists; rebuild with `02_INSTALL.bat -RebuildFrontend` if editing source. |
| **Unsupported video codec** | Convert proprietary DVR `.dav`/`.264` containers to H.264/H.265 `.mp4` or inspect intake diagnostics in Cases view. |
| **Slow CPU processing** | Use `Fast` or `Balanced` profile in Automatic mode (`yolox_nano`, `yolov9_t384`, OpenVINO/ONNX CPU) and avoid optional heavy Transformer restoration models unless needed on specific crops. |
