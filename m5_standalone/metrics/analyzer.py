"""Section 6.6 & 6.7: Automated footage analysis, IR/haze/noise diagnostics & recommendations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np

from m5_standalone.core.color import compute_luminance, to_normalized_float
from m5_standalone.core.types import FrameFormatInfo, OperationStepSpec, ParameterSource
from m5_standalone.core.validation import infer_frame_format, is_ir_monochrome
from m5_standalone.operations.spatial_denoise import estimate_poisson_gaussian_noise
from m5_standalone.operations.temporal_denoise import detect_scene_cut_between


def _hist_256(channel_float01: np.ndarray) -> List[int]:
    q = np.clip(np.round(channel_float01 * 255.0), 0, 255).astype(np.uint8)
    counts = np.bincount(q.ravel(), minlength=256)
    return [int(x) for x in counts]


def analyze_frame(
    frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
) -> Dict[str, Any]:
    """Compute photometric, noise, color, IR, sharpness, and haze metrics on a single frame."""
    info = fmt or infer_frame_format(frame)
    norm, _ = to_normalized_float(frame, info.bit_depth)
    y = compute_luminance(norm, info.color_space).astype(np.float32)

    lum_mean = float(y.mean())
    lum_median = float(np.median(y))
    lum_std = float(y.std())
    p01, p05, p95, p99 = [float(v) for v in np.percentile(y, [1.0, 5.0, 95.0, 99.0])]
    under_pct = float((y <= 0.05).mean() * 100.0)
    over_pct = float((y >= 0.96).mean() * 100.0)

    denom = max(p99 + p01, 1e-6)
    michelson = float(np.clip((p99 - p01) / denom, 0.0, 1.0))

    # Sharpness via normalized Laplacian variance
    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    sharpness = float(lap.var() * 1000.0)

    # Poisson-Gaussian & MAD noise estimate
    noise_est = estimate_poisson_gaussian_noise(frame, info.bit_depth, info.color_space)

    # IR monochrome detection & blooming check
    ir_mono = is_ir_monochrome(frame, info)
    ir_bloom = bool(ir_mono and over_pct >= 1.2 and p95 - lum_median > 0.35)

    # Color cast strength (deviation from neutral grey on norm)
    if norm.ndim == 2:
        ch_means = {"y": round(lum_mean, 4)}
        cast_strength = 0.0
    else:
        c0, c1, c2 = [float(norm[:, :, i].mean()) for i in range(3)]
        if info.color_space.upper() == "BGR":
            r_mean, g_mean, b_mean = c2, c1, c0
        else:
            r_mean, g_mean, b_mean = c0, c1, c2
        avg = max((r_mean + g_mean + b_mean) / 3.0, 1e-4)
        cast_strength = float(max(abs(r_mean - avg), abs(g_mean - avg), abs(b_mean - avg)) / avg)
        ch_means = {"r": round(r_mean, 4), "g": round(g_mean, 4), "b": round(b_mean, 4)}

    # Atmospheric haze indicator (mean of eroded min-RGB dark channel)
    if norm.ndim == 3:
        min_rgb = norm.min(axis=2).astype(np.float32)
    else:
        min_rgb = y
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_ch = cv2.erode(min_rgb, k)
    haze_score = float(np.percentile(dark_ch, 75))

    hist_y = _hist_256(y)
    hist_rgb: Dict[str, List[int]] = {"y": hist_y}
    if norm.ndim == 3:
        if info.color_space.upper() == "BGR":
            hist_rgb["b"] = _hist_256(norm[:, :, 0])
            hist_rgb["g"] = _hist_256(norm[:, :, 1])
            hist_rgb["r"] = _hist_256(norm[:, :, 2])
        else:
            hist_rgb["r"] = _hist_256(norm[:, :, 0])
            hist_rgb["g"] = _hist_256(norm[:, :, 1])
            hist_rgb["b"] = _hist_256(norm[:, :, 2])

    return {
        "width": info.width,
        "height": info.height,
        "bit_depth": info.bit_depth,
        "color_space": info.color_space,
        "luminance_mean": round(lum_mean, 4),
        "luminance_median": round(lum_median, 4),
        "luminance_std": round(lum_std, 4),
        "p01": round(p01, 4),
        "p05": round(p05, 4),
        "p95": round(p95, 4),
        "p99": round(p99, 4),
        "dynamic_range": round(max(0.0, p99 - p01), 4),
        "underexposed_pct": round(under_pct, 3),
        "overexposed_pct": round(over_pct, 3),
        "rms_contrast": round(lum_std, 4),
        "michelson_contrast": round(michelson, 4),
        "sharpness_laplacian": round(sharpness, 4),
        "noise_alpha": noise_est["alpha"],
        "noise_beta": noise_est["beta"],
        "noise_sigma": noise_est["sigma_equivalent"],
        "flat_patches": noise_est["flat_patches"],
        "color_cast_strength": round(cast_strength, 4),
        "channel_means": ch_means,
        "is_ir_monochrome": ir_mono,
        "ir_bloom_detected": ir_bloom,
        "haze_indicator": round(haze_score, 4),
        "histograms": hist_rgb,
    }


def generate_recommendations(
    summary: Dict[str, Any],
    *,
    is_video: bool = True,
    allow_ai: bool = True,
) -> Dict[str, Any]:
    """Generate explainable ordered pipeline recommendations from measured footage metrics."""
    steps: List[Dict[str, Any]] = []
    reasons: List[str] = []
    warnings: List[str] = []

    lum = float(summary.get("luminance_mean", 0.5))
    under = float(summary.get("underexposed_pct", 0.0))
    over = float(summary.get("overexposed_pct", 0.0))
    dr = float(summary.get("dynamic_range", 0.5))
    rms = float(summary.get("rms_contrast", 0.15))
    noise = float(summary.get("noise_sigma", 0.0))
    cast = float(summary.get("color_cast_strength", 0.0))
    ir_mono = bool(summary.get("is_ir_monochrome", False))
    ir_bloom = bool(summary.get("ir_bloom_detected", False))
    haze = float(summary.get("haze_indicator", 0.0))
    flicker = float(summary.get("flicker_score", 0.0))
    brightness_std = float(summary.get("brightness_instability_std", 0.0))

    # 1. Temporal / spatial denoising ALWAYS ordered BEFORE contrast/gamma boost so noise isn't amplified
    if is_video and noise >= 0.018:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "temporal_scene_aware",
            "params": {"window_radius": 2, "motion_h": 0.055, "scene_threshold": 0.22},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Measured noise_sigma={noise:.4f} >= 0.018 on video stream; suppress noise before tonal lift.",
            "tier": "evidentiary",
        })
        reasons.append(f"Sensor/macroblock noise (sigma={noise:.4f}) detected -> temporal scene-aware smoothing first.")
        if allow_ai and noise >= 0.032:
            warnings.append("Optional LEAD AI alternative for heavy video noise: ai_denoise_fastdvdnet.")
    elif noise >= 0.025:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "nlm_denoise",
            "params": {"h": round(min(18.0, max(5.0, noise * 255.0 * 0.9)), 1), "template_window": 7, "search_window": 21},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Single-frame noise_sigma={noise:.4f} >= 0.025 -> Non-Local Means before tonal lift.",
            "tier": "evidentiary",
        })
        reasons.append(f"Spatial noise (sigma={noise:.4f}) -> NLM denoising before contrast expansion.")

    # 2. IR monochrome policy & highlight bloom guard
    if ir_mono:
        warnings.append("IR_MONOCHROME_DETECTED: Color recovery excluded per forensic IR policy.")
        if ir_bloom or over >= 2.0:
            steps.append({
                "step_id": f"rec_{len(steps)+1}",
                "operation": "exposure_select_fuse",
                "params": {"dark_gamma": 1.4, "bright_gamma": 0.72, "blend_weight": 0.55},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"IR highlight bloom detected (overexposed={over:.2f}%); compress IR reflection peaks safely.",
                "tier": "evidentiary",
            })
            reasons.append(f"IR illuminator blooming (overexposed={over:.2f}%) -> conservative exposure select/fuse.")
    else:
        if over >= 3.0:
            steps.append({
                "step_id": f"rec_{len(steps)+1}",
                "operation": "highlight_preservation",
                "params": {"strength": 0.5, "knee": 0.78},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Overexposure {over:.2f}% >= 3.0% -> soft shoulder protection before midtone lift.",
                "tier": "evidentiary",
            })
            reasons.append(f"Headlight/highlight saturation ({over:.2f}%) -> highlight knee protection.")

    # 3. Low-light / exposure recovery
    if lum < 0.28 or under > 30.0:
        gamma_val = round(float(np.clip(np.log(max(lum, 0.05)) / np.log(0.42), 1.15, 2.2)), 2)
        if allow_ai and lum < 0.14:
            steps.append({
                "step_id": f"rec_{len(steps)+1}",
                "operation": "ai_lowlight_zerodce",
                "params": {"strength": 0.85, "runtime": "auto", "device": "auto", "tile_size": 0, "tile_overlap": 32},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Severe underexposure (luminance={lum:.3f}, underexposed={under:.1f}%) -> Zero-DCE++ curve recovery (LEAD tier).",
                "tier": "lead",
            })
            reasons.append(f"Severe darkness (Y_mean={lum:.3f}) -> Zero-DCE++ AI illumination recovery (LEAD).")
        else:
            steps.append({
                "step_id": f"rec_{len(steps)+1}",
                "operation": "gamma",
                "params": {"gamma": gamma_val, "preserve_luminance_ratios": True},
                "param_source": ParameterSource.AUTO_ESTIMATED.value,
                "reason": f"Underexposure (luminance={lum:.3f}, under={under:.1f}%) -> Evidentiary gamma={gamma_val}.",
                "tier": "evidentiary",
            })
            reasons.append(f"Low illumination (Y_mean={lum:.3f}) -> calibrated gamma {gamma_val}.")
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "shadow_enhancement",
            "params": {"strength": 0.45, "shadow_threshold": 0.35},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Recover shadow legibility while limiting highlight blowup.",
            "tier": "evidentiary",
        })
    elif lum > 0.78 and over > 3.0 and not ir_mono:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "exposure",
            "params": {"ev": -0.45},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Excess scene brightness (luminance={lum:.3f}) -> -0.45 EV recovery.",
            "tier": "evidentiary",
        })

    # 4. Atmospheric haze / fog
    if haze >= 0.38 and not ir_mono:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "dark_channel_prior",
            "params": {"omega": 0.75, "t0": 0.18, "patch_size": 15, "radius": 24},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Elevated dark-channel floor (haze={haze:.3f} >= 0.38) indicates atmospheric veil.",
            "tier": "evidentiary",
        })
        reasons.append(f"Veiling glare / haze indicator ({haze:.3f}) -> DCP dehazing (inspect white-region bias).")

    # 5. Contrast & local tonal legibility
    if rms < 0.14 or dr < 0.45:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "clahe",
            "params": {"clip_limit": 2.0, "tile_grid": 8, "preserve_color": True},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Low local contrast (rms={rms:.3f}, dr={dr:.3f}) -> bounded CLAHE (clip=2.0).",
            "tier": "evidentiary",
        })
        reasons.append(f"Compressed contrast (RMS={rms:.3f}, DR={dr:.3f}) -> CLAHE contrast recovery.")

    # 6. Color cast correction (strictly refused on IR monochrome)
    if not ir_mono and cast >= 0.12:
        steps.append({
            "step_id": f"rec_{len(steps)+1}",
            "operation": "gray_world",
            "params": {"strength": round(min(0.85, max(0.35, cast * 1.5)), 2), "preserve_luminance": True},
            "param_source": ParameterSource.AUTO_ESTIMATED.value,
            "reason": f"Color cast score={cast:.3f} >= 0.12 under non-neutral streetlamp lighting -> partial Gray World balance.",
            "tier": "evidentiary",
        })
        reasons.append(f"Color cast ({cast:.3f}) -> partial luminance-preserving Gray World white balance.")

    if flicker >= 0.03 or brightness_std >= 0.05:
        warnings.append(
            f"TEMPORAL_FLICKER_DETECTED (flicker={flicker:.3f}, std={brightness_std:.3f}): Keep temporal consistency enabled."
        )

    if not steps:
        reasons.append("Frame metrics already within nominal brightness/contrast bounds; optional subtle CLAHE or inspection preset available.")

    # Track whether AI steps are included
    any_lead = any(s.get("tier") == "lead" for s in steps)
    return {
        "recommended_steps": steps,
        "reasons": reasons,
        "warnings": warnings,
        "recommended_temporal_consistency": bool(is_video),
        "contains_lead_ai_steps": any_lead,
    }


def analyze_video_sample(
    frames: Sequence[np.ndarray],
    fmt: Optional[FrameFormatInfo] = None,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    allow_ai_recommendation: bool = True,
) -> Dict[str, Any]:
    """Analyze a sampled sequence of video frames and produce timeline + recommendations."""
    if not frames:
        raise ValueError("Cannot analyze empty frame sequence.")
    info = fmt or infer_frame_format(frames[0])

    per_frame: List[Dict[str, Any]] = []
    lums: List[float] = []
    scene_cuts: List[int] = []

    for i, fr in enumerate(frames):
        m = analyze_frame(fr, info)
        idx = int(frame_indices[i]) if frame_indices and i < len(frame_indices) else i
        m["frame_index"] = idx
        # Strip bulky histograms from per-frame series (kept cleanly on representative center frame)
        per_frame.append({k: v for k, v in m.items() if k != "histograms"})
        lums.append(float(m["luminance_mean"]))
        if i > 0:
            is_cut, _ = detect_scene_cut_between(frames[i - 1], fr, info.bit_depth)
            if is_cut:
                scene_cuts.append(idx)

    # Flicker across consecutive non-cut sampled pairs
    diffs: List[float] = []
    for i in range(1, len(lums)):
        idx = int(frame_indices[i]) if frame_indices and i < len(frame_indices) else i
        if idx not in scene_cuts:
            diffs.append(abs(lums[i] - lums[i - 1]))

    flicker_score = float(np.mean(diffs)) if diffs else 0.0
    lum_instability = float(np.std(lums)) if len(lums) > 1 else 0.0
    mid_idx = len(frames) // 2
    rep = analyze_frame(frames[mid_idx], info)

    agg = {
        "sampled_frame_count": len(frames),
        "luminance_mean": round(float(np.mean([x["luminance_mean"] for x in per_frame])), 4),
        "luminance_std": round(float(np.mean([x["luminance_std"] for x in per_frame])), 4),
        "rms_contrast": round(float(np.mean([x["rms_contrast"] for x in per_frame])), 4),
        "dynamic_range": round(float(np.mean([x["dynamic_range"] for x in per_frame])), 4),
        "underexposed_pct": round(float(np.mean([x["underexposed_pct"] for x in per_frame])), 3),
        "overexposed_pct": round(float(np.mean([x["overexposed_pct"] for x in per_frame])), 3),
        "sharpness_laplacian": round(float(np.mean([x["sharpness_laplacian"] for x in per_frame])), 4),
        "noise_sigma": round(float(np.median([x["noise_sigma"] for x in per_frame])), 5),
        "noise_alpha": round(float(np.median([x["noise_alpha"] for x in per_frame])), 8),
        "noise_beta": round(float(np.median([x["noise_beta"] for x in per_frame])), 8),
        "color_cast_strength": round(float(np.mean([x["color_cast_strength"] for x in per_frame])), 4),
        "is_ir_monochrome": bool(np.mean([1.0 if x["is_ir_monochrome"] else 0.0 for x in per_frame]) >= 0.7),
        "ir_bloom_detected": any(bool(x["ir_bloom_detected"]) for x in per_frame),
        "haze_indicator": round(float(np.mean([x["haze_indicator"] for x in per_frame])), 4),
        "brightness_instability_std": round(lum_instability, 4),
        "flicker_score": round(flicker_score, 4),
        "scene_cut_indices": scene_cuts,
    }
    rec = generate_recommendations(agg, is_video=len(frames) > 1, allow_ai=allow_ai_recommendation)
    return {
        "summary": agg,
        "representative_frame_index": int(frame_indices[mid_idx]) if frame_indices else mid_idx,
        "representative_histograms": rep["histograms"],
        "per_frame_metrics": per_frame,
        "recommendations": rec,
    }
