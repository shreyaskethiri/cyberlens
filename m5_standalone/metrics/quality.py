"""Before/after comparison metrics, edge overshoot / halo check & reference-gated PSNR/SSIM."""

from __future__ import annotations

from typing import Any, Dict, Optional
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from m5_standalone.core.color import compute_luminance, to_normalized_float
from m5_standalone.core.types import FrameFormatInfo
from m5_standalone.core.validation import compute_clipping_report, infer_frame_format
from m5_standalone.metrics.analyzer import analyze_frame


def compute_histograms(frame: np.ndarray, fmt: Optional[FrameFormatInfo] = None) -> Dict[str, Any]:
    return analyze_frame(frame, fmt)["histograms"]


def _edge_overshoot_ratio(before_y: np.ndarray, after_y: np.ndarray) -> float:
    """Detect excessive haloing/ringing around pre-existing strong edges."""
    gx_b = cv2.Sobel(before_y, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(before_y, cv2.CV_32F, 0, 1, ksize=3)
    mag_b = np.sqrt(gx_b * gx_b + gy_b * gy_b)

    gx_a = cv2.Sobel(after_y, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(after_y, cv2.CV_32F, 0, 1, ksize=3)
    mag_a = np.sqrt(gx_a * gx_a + gy_a * gy_a)

    # Near strong edges (top 10% gradient)
    thresh = float(np.percentile(mag_b, 90))
    if thresh < 1e-4:
        return 1.0
    mask = mag_b >= thresh
    return float((mag_a[mask].mean() + 1e-5) / (mag_b[mask].mean() + 1e-5))


def compare_before_after(
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
    reference_frame: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare raw vs enhanced frames rigorously; compute PSNR/SSIM ONLY if clean reference given."""
    info = fmt or infer_frame_format(before_frame)
    if before_frame.shape != after_frame.shape:
        raise ValueError(f"Frame shape mismatch in comparison: {before_frame.shape} vs {after_frame.shape}")

    b_metrics = analyze_frame(before_frame, info)
    a_metrics = analyze_frame(after_frame, info)
    clip_rep = compute_clipping_report(before_frame, after_frame, info.bit_depth)

    bn, _ = to_normalized_float(before_frame, info.bit_depth)
    an, _ = to_normalized_float(after_frame, info.bit_depth)
    by = compute_luminance(bn, info.color_space).astype(np.float32)
    ay = compute_luminance(an, info.color_space).astype(np.float32)

    overshoot = _edge_overshoot_ratio(by, ay)
    warnings = []
    if clip_rep.newly_clipped_high_percent > 1.5:
        warnings.append(f"HIGHLIGHT_CLIPPING_WARNING: +{clip_rep.newly_clipped_high_percent:.2f}% highlights clipped.")
    if clip_rep.newly_clipped_low_percent > 2.0:
        warnings.append(f"SHADOW_CRUSH_WARNING: +{clip_rep.newly_clipped_low_percent:.2f}% shadows crushed.")
    if overshoot > 2.2:
        warnings.append(f"HALO_OR_EDGE_OVERSHOOT_WARNING: strong-edge gradient amplified {overshoot:.2f}x.")

    # Strict rule: NEVER fabricate PSNR/SSIM without an external clean ground-truth reference
    ref_metrics: Optional[Dict[str, Any]] = None
    ref_note = "PSNR/SSIM omitted because no clean reference ground truth exists for raw CCTV evidence."
    if reference_frame is not None:
        if reference_frame.shape != after_frame.shape:
            raise ValueError(f"Reference shape {reference_frame.shape} does not match frame {after_frame.shape}")
        rn, _ = to_normalized_float(reference_frame, info.bit_depth)
        psnr_val = float(peak_signal_noise_ratio(rn.astype(np.float64), an.astype(np.float64), data_range=1.0))
        ssim_val = float(
            structural_similarity(
                rn.astype(np.float64),
                an.astype(np.float64),
                data_range=1.0,
                channel_axis=None if rn.ndim == 2 else -1,
            )
        )
        ref_metrics = {
            "reference_verified": True,
            "psnr_db": round(psnr_val, 3),
            "ssim": round(ssim_val, 4),
        }
        ref_note = "Full-reference PSNR/SSIM computed against supplied ground-truth reference."

    return {
        "before": {k: v for k, v in b_metrics.items() if k != "histograms"},
        "after": {k: v for k, v in a_metrics.items() if k != "histograms"},
        "deltas": {
            "luminance_mean_delta": round(a_metrics["luminance_mean"] - b_metrics["luminance_mean"], 4),
            "rms_contrast_delta": round(a_metrics["rms_contrast"] - b_metrics["rms_contrast"], 4),
            "dynamic_range_delta": round(a_metrics["dynamic_range"] - b_metrics["dynamic_range"], 4),
            "sharpness_delta": round(a_metrics["sharpness_laplacian"] - b_metrics["sharpness_laplacian"], 4),
            "noise_sigma_delta": round(a_metrics["noise_sigma"] - b_metrics["noise_sigma"], 5),
            "newly_clipped_low_pct": clip_rep.newly_clipped_low_percent,
            "newly_clipped_high_pct": clip_rep.newly_clipped_high_percent,
            "edge_overshoot_ratio": round(overshoot, 3),
        },
        "histograms": {
            "before": b_metrics["histograms"],
            "after": a_metrics["histograms"],
        },
        "reference_metrics": ref_metrics,
        "reference_note": ref_note,
        "warnings": warnings,
    }
