# CYBERLENS (PS-09) — AI-Powered Video Forensic & CCTV Enhancement Platform

**CYBERLENS** is a native Windows desktop/local-web forensic CCTV inspection, enhancement, and multi-module analysis workbench built for CPU-compatible hardware without requiring external cloud uploads.

## Core Modules (M1–M10)

| Module | Purpose |
|---|---|
| **M1** | Video ingestion, container/codec probe (H.264 / H.265 MP4), VFR inspection |
| **M2** | Read-only source SHA-256 custody integrity & Ed25519 signed manifests (with simulated local RFC 3161 option clearly labeled) |
| **M3** | Background processing job queue, deduplication, cancellation & result persistence |
| **M4** | Camera stabilization, feature registration, temporal continuity & interlace separation |
| **M5** | 44 photometric & denoising operations (brightness, gamma, CLAHE, Shadow, bilateral/NLM/BM3D, temporal/dehaze) |
| **M6** | 30 detail restoration, deblurring, compression cleanup & super-resolution operations |
| **M7** | Object & person detection and local ByteTrack/BotSort tracking (`yolox_nano` / `yolox_s`) |
| **M8** | India-focused license plate detection (`yolov9_t384_plate`) & multi-engine OCR (`PP-OCRv4`, `PARSeq`) |
| **M9** | Non-biometric facial region detection (`YuNet`, `SCRFD`), quality scoring & conservative enhancement |
| **M10** | Optional cross-camera vehicle appearance correlation & timeline workspace |

## Two Dedicated Operating Experiences

1. **Automatic Mode (`http://127.0.0.1:8765`)**: Non-technical operator workflow. Select targets (**Vehicles**, **People**, **Number plates**, **Face regions**) and **Processing profile** (`Fast`, `Balanced`, `Thorough`, `AI-assisted`). `QualityProfiler` + `ProcessingPlanner` apply enhancement only when source degradation warrants it, logging plain-English steps under **View analysis decisions**.
2. **Manual Workspace (`http://127.0.0.1:8765/?mode=manual`)**: NLE-style workstation exposing **81** schema-driven M4–M9 operations, live range sliders + numeric inputs + Undo/Redo + Bypass, single-frame PNG preview, lossless `FFV1 MKV` multi-stage intermediate chaining, and non-destructive dependency invalidation.

## Quick Installation

See `START_HERE.txt`, `INSTALLATION_GUIDE.md`, and `HOW_TO_RUN.pdf`.

1. Extract `CYBERLENS_PROJECT.zip` and `CYBERLENS_AI_MODELS.zip` side by side.
2. Run `01_CHECK_SYSTEM.bat` -> `02_INSTALL.bat` -> `03_SETUP_MODELS.bat` -> `06_VERIFY_INSTALLATION.bat`.
3. Launch `04_START_CYBERLENS.bat` and open `http://127.0.0.1:8765`.
4. Stop cleanly anytime using `05_STOP_CYBERLENS.bat`.

## Software Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, SQLAlchemy/SQLite, PyAV, OpenCV, NumPy, SciPy, scikit-image, scikit-learn
- **CPU AI Runtimes:** ONNX Runtime, OpenVINO, PyTorch (CPU), FAISS CPU
- **Frontend:** React 18, TypeScript, Vite, Lucide icons (pre-built production bundle included; source editable)

## Known Limitations & Licenses

- Native Windows CPU execution scope; M11–M13, biometric facial recognition, Docker/Linux, and cloud APIs are intentionally excluded.
- See `KNOWN_LIMITATIONS.md` and `CYBERLENS_AI_MODELS/MODEL_LICENSES.md`.
