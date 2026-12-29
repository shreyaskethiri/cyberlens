# M5 Standalone — Photometric Restoration & AI Inference Workbench

Self-contained standalone Photometric Restoration module (`PS-09`) operating completely independently of M4 and `forensic_workbench/`.

## Architecture

- `core/` — Bit-depth (`uint8` / 10/12/16-bit `uint16` / `float32`) safe normalization, ROI slicing/stitching, Rec.601/709 luminance preservation, forensic Tier (`EVIDENTIARY` / `LEAD`), Determinism (`D0` / `D1`), and IR validation.
- `operations/` — 38 deterministic classical photometric operations (`brightness_exposure`, `contrast`, `color_restoration`, `spatial_denoise` w/ BM3D & Anscombe VST, `temporal_denoise` w/ scene-cut splitting, `dehaze` DCP).
- `models/` — Official verified PyTorch checkpoints, clean pure-PyTorch architectures, ONNX exports (`opset 17`), SHA-256 verification, and `manifest.json` (`Zero-DCE++`, `Retinexformer`, `FastDVDnet`, `Restormer Denoise`, `Restormer Derain`, `AOD-Net`).
- `inference/` — Shared reusable CPU-first AI engine supporting PyTorch, ONNX Runtime, and OpenVINO (CPU & Intel GPU), lazy loading, bounded LRU cache, explicit unload, divisor padding, and overlap-aware Hann tiled inference.
- `metrics/` — Single-frame & multi-frame video analyzer (Poisson-Gaussian noise `(alpha, beta)` + MAD, contrast, sharpness, IR/bloom, DCP haze, flicker), explainable recommendations, 256-bin histograms, and reference-gated PSNR/SSIM.
- `pipeline/` — Ordered pipeline validator/runner, `configs/presets.json`, IR monochrome guard, and `TemporalConsistencyController`.
- `video/` — Bounded-memory PyAV streaming MP4/MKV reader/writer (`H.264`, `H.265`, `FFV1 MKV`), H.264 browser viewing proxy, PTS preservation, and 5 execution modes.
- `provenance/` — `STANDALONE_DEVELOPMENT` provenance manifest + streaming `frame_ledger.jsonl` + source SHA-256 immutability checks.
- `integration/` — Clean typed contracts (`M5FrameInput`, `M5StreamInput`, `M5ExecutionConfig`, `M5RestorationResult`, `M5StandaloneAdapter`) for future M1–M4 → M5 → M6 integration.
- `api/` & `frontend/` — Standalone FastAPI server (port `8775`) + React/TypeScript dark forensic testing UI covering Sections A–K.

## Quick Launch (Windows)

```powershell
# Start backend + built React UI on http://127.0.0.1:8775/
.\m5_standalone\start_m5.ps1

# Stop M5 standalone processes cleanly
.\m5_standalone\stop_m5.ps1
```
