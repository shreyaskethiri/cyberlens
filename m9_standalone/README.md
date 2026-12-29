# M9 Standalone — Facial Region Enhancement & Restoration

**Module:** `M9` (`m9_standalone`, HTTP/UI port `8779`)  
**Policy:** Forensic facial-region restoration & visual inspection **only** — **ZERO biometric identity recognition, ArcFace embeddings, watch-list matching, verification, or demographic profiling.**

## Architecture Highlights

1. **Detection & Localization (`m9_standalone/detection/`)**
   - `yunet_2023mar` (MIT) with 5-point landmarks via OpenCV DNN / ONNX Runtime / OpenVINO
   - `scrfd_500m_bn` (Apache-2.0, Open Images V7) via ONNX Runtime / OpenVINO
   - Operator Manual Bounding Box & ROI Zoom mode (`manual_only`)
   - Optional M7 Person-Crop Zoom fallback (`enable_m7_person_zoom`)
2. **Landmark Validation & Alignment (`m9_standalone/landmarks/`, `alignment/`)**
   - Geometric anatomical plausibility gating (out-of-bounds, inverted eye-nose-mouth order, extreme roll)
   - Canonical 512x512 similarity warp w/ binary validity masks, inverse 2x3 matrices & untouched raw source crop preservation
3. **Explainable Source Quality & Best-Frame Ranking (`quality/`, `frame_selection/`)**
   - Resolution, inter-ocular spacing, Laplacian blur severity, exposure, dynamic range, noise sigma, blocking, clipping, occlusion
   - Explicit `insufficient_source_detail` honesty flag + temporal discontinuity confirmation prompts
4. **Restoration Tiers (Strict Provenance Separation)**
   - **Conservative (`CONVENTIONAL_DERIVATIVE`):** M5 photometric (`auto_gamma`, `clahe`, `nlm_denoise`) + M6 classical detail (`edge_aware_sharpen`, `wiener_deblur`, `richardson_lucy_deblur`, `upscale_lanczos`) with strict IR/monochrome non-colourization lock
   - **Compatible Multi-Frame (`MULTIFRAME_RECONSTRUCTION`):** 5-pt alignment + rigid pose/occlusion/MAD outlier rejection + Huber/median/weighted fusion
   - **General Neural (`AI_ASSISTED_LEAD_DERIVATIVE`):** Task-matched M6 Restormer Motion, NAFNet ONNX, Restormer Defocus, SwinIR CAR, RealESRGAN x2+
   - **Generative Face Prior (`AI_ASSISTED_LEAD_DERIVATIVE`):** Genuine `GFPGANv1.4` (`Apache-2.0`) w/ blend slider + Genuine `CodeFormer` (`NTU S-Lab License 1.0`) across `w in [0.0..1.0]`, persistent banners, background enhancement disabled by default, and visible LEAD watermarks on exports
5. **Verification & Uncertainty (`consistency/`, `metrics/`)**
   - Forward-degradation projection residual (`sigma=1.4` PSF + area downsample back to source grid)
   - Temporal adjacent SSIM / flicker index / scene-cut-safe EMA stabilization

## Quick Start (Windows PowerShell)

```powershell
# Verify pretrained weights (optional manifest update)
.\.venv-fixes\Scripts\python.exe -m m9_standalone.cli verify-models --write-manifest

# Start standalone FastAPI + Graphite & Platinum Web UI on http://127.0.0.1:8779
.\m9_standalone\start_m9.ps1

# Stop background server
.\m9_standalone\stop_m9.ps1
```
