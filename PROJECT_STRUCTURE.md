# PROJECT_STRUCTURE.md

```
CYBERLENS_PROJECT/
├── 01_CHECK_SYSTEM.bat          # Checks Python, Node, FFmpeg, disk, RAM, models, port 8765
├── 02_INSTALL.bat               # Creates .venv, installs requirements-ai.txt, inits workspace & keys
├── 03_SETUP_MODELS.bat          # Installs bundled Category A models / optional Category B downloads
├── 04_START_CYBERLENS.bat       # Launches server, waits for HTTP 200 health, opens browser
├── 05_STOP_CYBERLENS.bat        # Gracefully stops ONLY the launched CYBERLENS instance
├── 06_VERIFY_INSTALLATION.bat   # Runs end-to-end verification against sample_media/
├── START_HERE.txt / README.md / HOW_TO_RUN.pdf
├── requirements.txt / requirements-ai.txt / requirements-dev.txt
├── .env.example                 # Template configuration (safe placeholders only)
│
├── forensic_workbench/
│   ├── backend/                 # FastAPI app (main.py), config.py, job_manager.py, results_store.py
│   ├── adapters/                # decision_engine.py, unified_goal_coordinator.py, goal_adaptive_engine.py, m5_m9_adapter.py
│   ├── frontend/
│   │   ├── src/                 # React/TypeScript UI (Automatic, ManualWorkspaceView, ParameterInspector, SharedViewerAndTimeline)
│   │   └── dist/                # Ready-to-run compiled production web UI
│   └── workspace/               # Created cleanly on install (SQLite DBs, cases, proxies, logs, local dev secret)
│
├── cctv_forensics/              # M1 (ingest), M2 (integrity/signing), M3 (execution engine), integrated model hub
├── m4_standalone/               # Stabilization, registration, temporal & interlace modules
├── m5_standalone/               # Photometric, color & denoising operations (44 ops)
├── m6_standalone/               # Sharpening, deblur, deblock & SR restoration (30 ops)
├── m7_standalone/               # Object/person detection (YOLOX) & ByteTrack/BotSort tracking
├── m8_standalone/               # India number plate detector (YOLOv9-T384) & OCR (PP-OCRv4 / PARSeq)
├── m9_standalone/               # Non-biometric facial region detection & restoration
├── m10_standalone/              # Multi-camera vehicle Re-ID, timeline & route analysis
├── sample_media/                # Clean synthetic H.264, H.265, low-light, and negative MP4 test clips
├── scripts/setup/               # Automation PowerShell & Python setup/verify utilities
├── docs/ & licenses/            # Architecture docs, third-party notices, sample docs
└── tests/                       # Cross-module & workbench verification suites
```

## Developer Launch Mode
To edit the frontend live with hot-reload:
1. Terminal 1: `.venv\Scripts\python.exe -m uvicorn forensic_workbench.backend.main:app --host 127.0.0.1 --port 8765`
2. Terminal 2: `cd forensic_workbench\frontend && npm install && npm run dev` (or run `forensic_workbench\start_workbench.ps1 -DevMode`)
