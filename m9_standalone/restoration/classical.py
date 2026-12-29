"""Conservative Photometric & Classical Detail Restoration via M5/M6 Adapters with Standalone Fallbacks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.core.validation import is_monochrome_or_ir_like


def _clahe_luma(bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=max(0.5, float(clip_limit)), tileGridSize=(6, 6))
    l_out = cl.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_out, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _gamma_luma(bgr: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-3:
        return bgr
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32) / 255.0
    y_out = np.power(np.clip(y, 1e-4, 1.0), 1.0 / max(0.2, float(gamma)))
    ycrcb[:, :, 0] = np.clip(np.rint(y_out * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _richardson_lucy_gray(ch: np.ndarray, psf: np.ndarray, iters: int = 6) -> np.ndarray:
    img = np.clip(ch.astype(np.float32) / 255.0, 1e-4, 1.0)
    est = img.copy()
    psf_flip = psf[::-1, ::-1]
    for _ in range(max(1, iters)):
        conv = np.maximum(1e-5, cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REPLICATE))
        rel = img / conv
        est = np.clip(est * cv2.filter2D(rel, -1, psf_flip, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    return np.clip(np.rint(est * 255.0), 0, 255).astype(np.uint8)


def _standalone_deblur(bgr: np.ndarray, method: str, ksize: int, iters: int) -> np.ndarray:
    ks = max(3, int(ksize) | 1)
    psf = cv2.getGaussianKernel(ks, ks / 4.0)
    psf2d = psf @ psf.T
    psf2d /= max(1e-6, psf2d.sum())
    if method == "wiener_deblur":
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0].astype(np.float32) / 255.0
        blur = cv2.filter2D(y, -1, psf2d, borderType=cv2.BORDER_REPLICATE)
        out_y = np.clip(y + 0.55 * (y - blur), 0.0, 1.0)
        ycrcb[:, :, 0] = np.clip(np.rint(out_y * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = _richardson_lucy_gray(ycrcb[:, :, 0], psf2d, iters=iters)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def run_conservative_face_restoration(
    crop_bgr: np.ndarray,
    cfg: M9AnalysisConfig,
    *,
    frame_index: int = 0,
    pts_us: Optional[int] = None,
) -> Dict[str, Any]:
    """Run deterministic evidentiary-tier M5 photometric + M6 classical detail ops strictly on face crop."""
    mono_ir = is_monochrome_or_ir_like(crop_bgr)
    cur = crop_bgr.copy()
    applied_steps: List[str] = []
    warnings: List[str] = []

    if mono_ir and cfg.preserve_monochrome_ir:
        warnings.append("MONOCHROME_OR_IR_INPUT: Colour channels locked to neutral grayscale luminance; no false colourization applied.")

    # 1. Photometric Stage via M5StandaloneAdapter (or clean OpenCV fallback)
    m5_ok = False
    try:
        from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
        from m5_standalone.integration import M5ExecutionConfig, M5FrameInput, M5StandaloneAdapter

        steps = []
        # Ensure denoising precedes aggressive photometric stretch on heavily quantized CCTV crops
        ordered_photo = list(cfg.photometric_ops)
        if "nlm_denoise" in ordered_photo and len(ordered_photo) > 1:
            ordered_photo = ["nlm_denoise"] + [op for op in ordered_photo if op != "nlm_denoise"]
        for idx, op in enumerate(ordered_photo):
            if op == "auto_gamma":
                steps.append(OperationStepSpec(step_id=f"m5_{idx}", operation="auto_gamma", params={"target_luminance": 0.30, "min_gamma": 0.75, "max_gamma": 1.45}))
            elif op == "gamma":
                steps.append(OperationStepSpec(step_id=f"m5_{idx}", operation="gamma", params={"gamma": float(np.clip(cfg.exposure_gamma, 0.7, 1.6))}))
            elif op == "clahe":
                steps.append(OperationStepSpec(step_id=f"m5_{idx}", operation="clahe", params={"clip_limit": min(1.8, float(cfg.clahe_clip_limit))}))
            elif op == "nlm_denoise" and cfg.denoise_strength > 0:
                steps.append(OperationStepSpec(step_id=f"m5_{idx}", operation="nlm_denoise", params={"h": cfg.denoise_strength}))
            elif op == "exposure":
                steps.append(OperationStepSpec(step_id=f"m5_{idx}", operation="exposure", params={"ev": 0.6}))
        if steps:
            m5 = M5StandaloneAdapter()
            r5 = m5.enhance_frame(
                M5FrameInput(frame=cur, frame_index=frame_index, pts_us=pts_us, color_space="GRAY" if mono_ir else "BGR"),
                M5ExecutionConfig(
                    recipe=PipelineRecipe(recipe_id="m9_face_photo", name="M9 Face Conservative M5", steps=steps, allow_lead_operations=False),
                    runtime="onnxruntime",
                    device=cfg.device,
                ),
            )
            cur = r5.output_frame
            applied_steps.extend([f"M5:{s.operation}" for s in steps])
            m5_ok = True
    except Exception:
        m5_ok = False

    if not m5_ok:
        for op in cfg.photometric_ops:
            if op == "gamma":
                cur = _gamma_luma(cur, cfg.exposure_gamma)
                applied_steps.append("standalone:gamma")
            elif op == "auto_gamma":
                med_y = float(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).mean()) / 255.0
                g_val = float(np.clip(np.log(0.45) / min(-0.05, np.log(max(0.03, med_y))), 0.65, 2.2)) if med_y < 0.42 else 1.0
                cur = _gamma_luma(cur, g_val)
                applied_steps.append(f"standalone:auto_gamma({g_val:.2f})")
            elif op == "clahe":
                cur = _clahe_luma(cur, cfg.clahe_clip_limit)
                applied_steps.append("standalone:clahe")
            elif op == "nlm_denoise" and cfg.denoise_strength > 0:
                cur = cv2.fastNlMeansDenoisingColored(cur, None, cfg.denoise_strength, cfg.denoise_strength, 5, 13)
                applied_steps.append("standalone:nlm_denoise")

    # 2. Classical Detail Stage via M6StandaloneAdapter (or clean OpenCV fallback)
    m6_ok = False
    try:
        from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
        from m6_standalone.integration import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

        dsteps = []
        for idx, op in enumerate(cfg.detail_ops):
            if op in ("edge_aware_sharpen", "unsharp_mask"):
                dsteps.append(M6OperationStepSpec(step_id=f"m6_{idx}", operation=op, params={"amount": cfg.sharpen_amount}))
            elif op in ("wiener_deblur", "richardson_lucy_deblur"):
                dsteps.append(M6OperationStepSpec(step_id=f"m6_{idx}", operation=op, params={}))
            elif op in ("upscale_bicubic", "upscale_lanczos"):
                dsteps.append(M6OperationStepSpec(step_id=f"m6_{idx}", operation=op, params={}))
        if dsteps:
            m6 = M6StandaloneAdapter()
            r6 = m6.restore_frame(
                M6FrameInput(frame=cur, frame_index=frame_index, pts_us=pts_us),
                M6ExecutionConfig(
                    recipe=M6PipelineRecipe(
                        recipe_id="m9-face-detail",
                        name="M9 Face Conservative M6",
                        steps=dsteps,
                        scale_factor=cfg.detail_upscale_factor if any("upscale" in s.operation for s in dsteps) else 1.0,
                        allow_lead_operations=False,
                    ),
                    apply_consistency_gate=False,
                ),
            )
            cur = r6.output_frame
            applied_steps.extend([f"M6:{s.operation}" for s in dsteps])
            m6_ok = True
    except Exception:
        m6_ok = False

    if not m6_ok:
        for op in cfg.detail_ops:
            if op in ("edge_aware_sharpen", "unsharp_mask") and cfg.sharpen_amount > 0:
                bl = cv2.GaussianBlur(cur, (0, 0), 1.0)
                cur = cv2.addWeighted(cur, 1.0 + cfg.sharpen_amount, bl, -cfg.sharpen_amount, 0)
                applied_steps.append(f"standalone:{op}")
            elif op in ("wiener_deblur", "richardson_lucy_deblur"):
                cur = _standalone_deblur(cur, op, cfg.deblur_kernel_size, cfg.deblur_iterations)
                applied_steps.append(f"standalone:{op}")
            elif op in ("upscale_bicubic", "upscale_lanczos") and cfg.detail_upscale_factor > 1.0:
                flag = cv2.INTER_LANCZOS4 if "lanczos" in op else cv2.INTER_CUBIC
                nh = int(round(cur.shape[0] * cfg.detail_upscale_factor))
                nw = int(round(cur.shape[1] * cfg.detail_upscale_factor))
                cur = cv2.resize(cur, (nw, nh), interpolation=flag)
                applied_steps.append(f"standalone:{op}({cfg.detail_upscale_factor}x)")

    # Enforce strict monochrome preservation so zero chromatic tinting occurs on IR/monochrome input
    if mono_ir and cfg.preserve_monochrome_ir and cur.ndim == 3:
        g_only = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        cur = cv2.cvtColor(g_only, cv2.COLOR_GRAY2BGR)

    return {
        "restored_bgr": cur,
        "applied_steps": applied_steps,
        "is_monochrome_ir": mono_ir,
        "warnings": warnings,
    }
