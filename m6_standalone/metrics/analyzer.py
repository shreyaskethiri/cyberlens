"""Section 7 & 20: Automatic Detail-Degradation Analyzer, Recommendations & Quality Compare."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np

from m6_standalone.blur_estimation.estimator import estimate_blur_from_frame
from m6_standalone.compression.restoration import detect_compression_artifacts
from m6_standalone.core.color import compute_luminance, to_normalized_float
from m6_standalone.core.types import FrameFormatInfo, ParameterSource
from m6_standalone.core.validation import infer_frame_format, is_ir_monochrome
from m6_standalone.metrics.consistency import evaluate_restoration_consistency


def analyze_frame_degradation(
    frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
    *,
    roi: Optional[tuple] = None,
) -> Dict[str, Any]:
    """Analyze resolution, blur indicators, compression damage, texture, noise & clipping."""
    info = fmt or infer_frame_format(frame)
    blur = estimate_blur_from_frame(frame, info, roi=roi)
    comp = detect_compression_artifacts(frame, info)

    norm, _ = to_normalized_float(frame, info.bit_depth)
    y = compute_luminance(norm, info.color_space).astype(np.float32)
    med = cv2.medianBlur(y, 3)
    noise_sigma = float(np.median(np.abs(y - med)) * 1.4826)

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    texture_availability = round(float(np.clip((float(np.percentile(grad, 85)) - 0.03) / 0.25, 0.0, 1.0)), 3)

    sat_low_pct = round(float((y <= 0.02).mean() * 100.0), 3)
    sat_high_pct = round(float((y >= 0.96).mean() * 100.0), 3)

    return {
        "width": info.width,
        "height": info.height,
        "bit_depth": info.bit_depth,
        "color_space": info.color_space,
        "is_ir_monochrome": is_ir_monochrome(frame, info),
        "edge_sharpness": blur["laplacian_sharpness"],
        "blur_severity": blur["blur_severity"],
        "dominant_blur_indicator": blur["dominant_blur_indicator"],
        "gradient_coherence": blur["gradient_coherence"],
        "candidate_motion_angle_deg": blur["candidate_motion_angle_deg"],
        "edge_spread": blur["edge_spread"],
        "recommended_kernel": blur["recommended_kernel"],
        "blocking_index": comp["blocking_index"],
        "ringing_index": comp["ringing_index"],
        "mosquito_index": comp["mosquito_index"],
        "noise_sigma": round(noise_sigma, 5),
        "texture_availability": texture_availability,
        "clipped_low_pct": sat_low_pct,
        "clipped_high_pct": sat_high_pct,
    }


def generate_detail_recommendations(
    summary: Dict[str, Any],
    *,
    is_video: bool = True,
    allow_ai: bool = True,
) -> Dict[str, Any]:
    """Generate explainable detail restoration recommendations from measured indicators."""
    steps: List[Dict[str, Any]] = []
    reasons: List[str] = []
    warnings: List[str] = []

    blocking = float(summary.get("blocking_index", 0.0))
    ringing = float(summary.get("ringing_index", 0.0))
    blur_sev = float(summary.get("blur_severity", 0.3))
    coherence = float(summary.get("gradient_coherence", 0.0))
    noise = float(summary.get("noise_sigma", 0.0))
    texture = float(summary.get("texture_availability", 0.5))
    w = int(summary.get("width", 640))
    h = int(summary.get("height", 480))
    ir_mono = bool(summary.get("is_ir_monochrome", False))
    mf_div = float(summary.get("multiframe_shift_diversity", 0.0))

    # 1. Compression artifact suppression MUST run BEFORE sharpening/deblur so blocks aren't amplified!
    if blocking >= 0.14 or ringing >= 0.18:
        steps.append({
            "step_id": f"m6rec_{len(steps)+1}",
            "operation": "qp_adaptive_compression_clean",
            "params": {"strength": 0.65, "qp_hint": 0.0},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Measured blocking={blocking:.3f}, ringing={ringing:.3f}; deblock & dering before sharpening.",
            "tier": "evidentiary",
        })
        reasons.append(f"H.26x compression blocking ({blocking:.3f}) / ringing ({ringing:.3f}) -> adaptive deblock+deringing first.")

    # 2. Multi-frame fusion when video exhibits same-scene frames & tolerable noise
    if is_video and mf_div > 0.0:
        steps.append({
            "step_id": f"m6rec_{len(steps)+1}",
            "operation": "multiframe_fusion",
            "params": {"window_radius": 4, "fusion_method": "robust_huber", "alignment_method": "phase_correlation"},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Multi-frame sampling available (diversity={mf_div:.2f}); combine crisp unoccluded frames first.",
            "tier": "evidentiary",
        })
        reasons.append("Multi-frame temporal support detected -> Huber-robust detail fusion (Evidentiary).")

    # 3. Blur restoration vs conservative sharpening
    if texture < 0.08:
        warnings.append(
            f"LOW_TEXTURE_WARNING (texture={texture:.2f}): Aggressive deblurring omitted to avoid noise/ringing synthesis."
        )
    elif blur_sev >= 0.48:
        if coherence >= 0.32:
            rk = summary.get("recommended_kernel") or {}
            mlen = float(rk.get("motion_length", 7.0))
            mang = float(rk.get("motion_angle_deg", 0.0))
            if allow_ai and noise < 0.05:
                steps.append({
                    "step_id": f"m6rec_{len(steps)+1}",
                    "operation": "ai_deblur_nafnet_motion",
                    "params": {"strength": 0.9, "runtime": "onnxruntime", "device": "cpu", "tile_size": 384},
                    "param_source": ParameterSource.AUTO_ESTIMATED.value,
                    "reason": f"Directional blur indicator (severity={blur_sev:.2f}, coherence={coherence:.2f}) -> NAFNet motion deblur (LEAD).",
                    "tier": "lead",
                })
                reasons.append(f"Directional motion blur (coherence={coherence:.2f}) -> OpenCV NAFNet AI motion deblur (LEAD).")
            else:
                steps.append({
                    "step_id": f"m6rec_{len(steps)+1}",
                    "operation": "motion_deblur",
                    "params": {"blur_type": "motion", "motion_length": mlen, "motion_angle_deg": mang, "method": "wiener", "k_nsr": 0.025},
                    "param_source": ParameterSource.AUTO_ESTIMATED.value,
                    "reason": f"Directional blur indicator -> Tapered Wiener linear PSF (L={mlen:.1f}px, angle={mang:.1f}deg).",
                    "tier": "evidentiary",
                })
                reasons.append(f"Directional motion indicator -> Wiener deconvolution (L={mlen:.1f}px, {mang:.1f} deg).")
        else:
            steps.append({
                "step_id": f"m6rec_{len(steps)+1}",
                "operation": "noise_aware_sharpen" if noise >= 0.02 else "edge_aware_sharpen",
                "params": {"strength": 0.75, "radius": 1.4, "threshold": 0.015, "edge_protection": 0.4, "noise_protection": 0.5},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Isotropic softness (blur_sev={blur_sev:.2f}, noise={noise:.4f}) -> halo/noise-guarded sharpening.",
                "tier": "evidentiary",
            })
            reasons.append(f"Soft isotropic detail (blur_sev={blur_sev:.2f}) -> edge/noise-protected sharpening.")

    # 4. Super-Resolution suggestion strictly when ROI/frame is small or subpixel diverse
    if min(w, h) <= 360:
        if is_video and mf_div >= 0.15:
            steps.append({
                "step_id": f"m6rec_{len(steps)+1}",
                "operation": "multiframe_sr",
                "params": {"scale_factor": 2, "iterations": 12, "tv_reg": 0.015, "alignment_method": "phase_correlation"},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Low-resolution source ({w}x{h}) with multi-frame subpixel shift diversity ({mf_div:.2f}) -> 2x MAP SR (Evidentiary).",
                "tier": "evidentiary",
            })
            reasons.append(f"Low resolution ({w}x{h}) + shift diversity -> 2x Evidentiary Multi-Frame MAP SR.")
        elif allow_ai:
            steps.append({
                "step_id": f"m6rec_{len(steps)+1}",
                "operation": "ai_sr_swinir_lightweight_x4",
                "params": {"target_scale": "2", "runtime": "onnxruntime", "device": "cpu", "tile_size": 192},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Low resolution ({w}x{h}) without subpixel multi-frame shift diversity -> SwinIR fidelity SR (LEAD).",
                "tier": "lead",
            })
            reasons.append(f"Low resolution ({w}x{h}) -> SwinIR learned fidelity SR (LEAD; verify against 1x input).")

    if ir_mono:
        warnings.append("IR_MONOCHROME_DETECTED: Preserve luminance-only output; flag any AI chroma hallucinations.")

    if not steps:
        reasons.append("Measured edge sharpness and blocking lie inside nominal bands; mild edge-aware sharpen or 2x inspection available.")

    return {
        "recommended_steps": steps,
        "reasons": reasons,
        "warnings": warnings,
        "contains_lead_steps": any(s.get("tier") == "lead" for s in steps),
    }


def analyze_video_degradation(
    frames: Sequence[np.ndarray],
    fmt: Optional[FrameFormatInfo] = None,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    allow_ai_recommendation: bool = True,
) -> Dict[str, Any]:
    if not frames:
        raise ValueError("Cannot analyze empty frame sequence.")
    info = fmt or infer_frame_format(frames[0])
    per_frame: List[Dict[str, Any]] = []
    shifts: List[tuple] = []

    for i, fr in enumerate(frames):
        m = analyze_frame_degradation(fr, info)
        m["frame_index"] = int(frame_indices[i]) if frame_indices and i < len(frame_indices) else i
        per_frame.append(m)

    # Measure multi-frame motion and subpixel diversity on adjacent sampled pairs
    from m6_standalone.alignment.registration import estimate_shift_and_align
    mags: List[float] = []
    unique_phases = set()
    ref = frames[len(frames) // 2]
    for i, fr in enumerate(frames):
        if i == len(frames) // 2:
            unique_phases.add((0.0, 0.0))
            continue
        al = estimate_shift_and_align(ref, fr, info, method="phase_correlation")
        dx, dy = al["shift_xy"]
        mags.append(float(np.hypot(dx, dy)))
        if al["confidence"] > 0.25:
            unique_phases.add((round(dx % 1.0, 2), round(dy % 1.0, 2)))
        shifts.append((dx, dy))

    div_score = round(min(1.0, max(0.0, (len(unique_phases) - 1) / max(1.0, len(frames) * 0.45))), 3) if len(frames) > 1 else 0.0
    mid = per_frame[len(per_frame) // 2]
    summary = {
        "sampled_frame_count": len(frames),
        "width": info.width,
        "height": info.height,
        "bit_depth": info.bit_depth,
        "is_ir_monochrome": any(bool(x["is_ir_monochrome"]) for x in per_frame),
        "edge_sharpness": round(float(np.mean([x["edge_sharpness"] for x in per_frame])), 4),
        "blur_severity": round(float(np.mean([x["blur_severity"] for x in per_frame])), 3),
        "dominant_blur_indicator": mid["dominant_blur_indicator"],
        "gradient_coherence": mid["gradient_coherence"],
        "blocking_index": round(float(np.mean([x["blocking_index"] for x in per_frame])), 4),
        "ringing_index": round(float(np.mean([x["ringing_index"] for x in per_frame])), 4),
        "mosquito_index": round(float(np.mean([x["mosquito_index"] for x in per_frame])), 4),
        "noise_sigma": round(float(np.median([x["noise_sigma"] for x in per_frame])), 5),
        "texture_availability": round(float(np.mean([x["texture_availability"] for x in per_frame])), 3),
        "clipped_low_pct": round(float(np.mean([x["clipped_low_pct"] for x in per_frame])), 3),
        "clipped_high_pct": round(float(np.mean([x["clipped_high_pct"] for x in per_frame])), 3),
        "mean_interframe_motion_px": round(float(np.mean(mags)), 3) if mags else 0.0,
        "multiframe_shift_diversity": div_score,
        "recommended_kernel": mid["recommended_kernel"],
    }
    rec = generate_detail_recommendations(summary, is_video=len(frames) > 1, allow_ai=allow_ai_recommendation)
    return {
        "summary": summary,
        "per_frame_metrics": per_frame,
        "recommendations": rec,
    }


def compare_before_after_m6(
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    *,
    fmt_before: Optional[FrameFormatInfo] = None,
    reference_frame: Optional[np.ndarray] = None,
    blur_kernel: Optional[Any] = None,
    effective_tier: Any = None,
) -> Dict[str, Any]:
    """Compare raw observation vs M6 restored image + forward consistency + reference-gated PSNR/SSIM."""
    from m6_standalone.core.types import OperationalTier
    info_b = fmt_before or infer_frame_format(before_frame)
    info_a = infer_frame_format(after_frame)

    mb = analyze_frame_degradation(before_frame, info_b)
    ma = analyze_frame_degradation(after_frame, info_a)

    tier_val = effective_tier if isinstance(effective_tier, OperationalTier) else OperationalTier.EVIDENTIARY
    scale_x = round(after_frame.shape[1] / max(1, before_frame.shape[1]), 3)
    consistency = evaluate_restoration_consistency(
        before_frame,
        after_frame,
        fmt_obs=info_b,
        scale_factor=scale_x,
        blur_kernel=blur_kernel,
        effective_tier=tier_val,
    )

    ref_metrics = None
    ref_note = "PSNR/SSIM omitted because no external clean ground-truth reference exists for observed footage."
    if reference_frame is not None:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
        ref_use = reference_frame
        if ref_use.shape[:2] != after_frame.shape[:2]:
            raise ValueError(f"Reference shape {ref_use.shape[:2]} does not match restored shape {after_frame.shape[:2]}")
        rn, _ = to_normalized_float(ref_use, infer_frame_format(ref_use).bit_depth)
        an, _ = to_normalized_float(after_frame, info_a.bit_depth)
        diff_sq = float(np.mean(np.square(rn.astype(np.float64) - an.astype(np.float64))))
        psnr_val = 99.0 if diff_sq <= 1e-12 else float(peak_signal_noise_ratio(rn.astype(np.float64), an.astype(np.float64), data_range=1.0))
        ssim_val = float(
            structural_similarity(rn.astype(np.float64), an.astype(np.float64), data_range=1.0, channel_axis=None if rn.ndim == 2 else -1)
        )
        ref_metrics = {"reference_verified": True, "psnr_db": round(psnr_val, 3), "ssim": round(ssim_val, 4)}
        ref_note = "Full-reference PSNR/SSIM verified against ground-truth target."

    return {
        "before": {k: v for k, v in mb.items() if k not in ("edge_spread", "recommended_kernel")},
        "after": {k: v for k, v in ma.items() if k not in ("edge_spread", "recommended_kernel")},
        "deltas": {
            "scale_factor": scale_x,
            "edge_sharpness_delta": round(ma["edge_sharpness"] - mb["edge_sharpness"], 4),
            "blur_severity_delta": round(ma["blur_severity"] - mb["blur_severity"], 4),
            "blocking_delta": round(ma["blocking_index"] - mb["blocking_index"], 4),
            "ringing_delta": round(ma["ringing_index"] - mb["ringing_index"], 4),
            "noise_sigma_delta": round(ma["noise_sigma"] - mb["noise_sigma"], 5),
        },
        "consistency": consistency,
        "reference_metrics": ref_metrics,
        "reference_note": ref_note,
        "warnings": consistency["warnings"],
    }
