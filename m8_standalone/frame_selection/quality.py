"""Plate Crop Quality Assessment, Readability Gating (UNREADABLE honesty), and Best-Frame Selection."""

from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np

from m8_standalone.core.types import PlateQualityMetrics


def assess_plate_crop_quality(
    crop_bgr: np.ndarray,
    *,
    layout_type: str = "single_line",
    perspective_skew_deg: float = 0.0,
) -> PlateQualityMetrics:
    """Measure character height, sharpness, motion blur, glare, exposure & decide GOOD / USABLE_DEGRADED / UNREADABLE."""
    h, w = crop_bgr.shape[:2] if crop_bgr.size > 0 else (0, 0)
    if h < 6 or w < 14:
        return PlateQualityMetrics(
            width_px=w,
            height_px=h,
            char_height_est_px=0.0,
            laplacian_sharpness=0.0,
            motion_blur_score=1.0,
            glare_fraction=0.0,
            underexposed_fraction=1.0,
            contrast_std=0.0,
            perspective_skew_deg=perspective_skew_deg,
            noise_sigma=0.0,
            usability_verdict="UNREADABLE",
            composite_rank_score=0.0,
            rejection_reasons=["EMPTY_OR_MICROSCOPIC_PLATE_CROP"],
        )

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    char_h = float(h * (0.34 if layout_type == "double_line" else 0.65))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F, ksize=3).var()) * 1000.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_ratio = float(np.mean(np.abs(gx)) / max(1e-5, np.mean(np.abs(gy)) + np.mean(np.abs(gx))))
    # Motion smear score: high sharpness + strong horizontal/vertical stroke balance keeps score low
    motion_blur_score = float(np.clip(1.0 - min(1.0, lap_var / 12.0), 0.0, 1.0))

    glare_frac = float((gray >= 0.96).mean())
    under_frac = float((gray <= 0.06).mean())
    contrast_std = float(gray.std())
    med = cv2.medianBlur(gray, 3)
    noise_sigma = float(np.median(np.abs(gray - med)) * 1.4826)

    reasons: List[str] = []
    unreadable = False
    if char_h < 6.0:
        reasons.append(f"CHAR_HEIGHT_TOO_SMALL ({char_h:.1f}px < 6px)")
        unreadable = True
    elif char_h < 10.0:
        reasons.append(f"LOW_CHAR_HEIGHT ({char_h:.1f}px)")

    if contrast_std < 0.035:
        reasons.append(f"NEAR_ZERO_CONTRAST (std={contrast_std:.3f})")
        unreadable = True
    if lap_var < 0.35 and contrast_std < 0.08:
        reasons.append(f"EXTREME_BLUR (lap={lap_var:.2f})")
        unreadable = True
    elif lap_var < 2.0:
        reasons.append(f"LOW_SHARPNESS (lap={lap_var:.2f})")
    if glare_frac > 0.72:
        reasons.append(f"SEVERE_SPECULAR_GLARE ({glare_frac:.0%})")
        unreadable = True
    elif glare_frac > 0.45:
        reasons.append(f"HIGH_GLARE ({glare_frac:.0%})")
    if under_frac > 0.85 and contrast_std < 0.07:
        reasons.append(f"EXTREME_UNDEREXPOSURE ({under_frac:.0%})")
        unreadable = True

    verdict = "UNREADABLE" if unreadable else ("USABLE_DEGRADED" if reasons else "GOOD")

    h_norm = min(1.0, char_h / 24.0)
    s_norm = min(1.0, lap_var / 16.0)
    c_norm = min(1.0, contrast_std / 0.22)
    exp_pen = min(0.8, glare_frac * 0.9 + under_frac * 0.6)
    skew_pen = min(0.25, abs(perspective_skew_deg) / 60.0)
    rank = max(0.0, round(0.32 * s_norm + 0.26 * h_norm + 0.24 * c_norm + 0.18 * (1.0 - exp_pen) - skew_pen, 4))

    return PlateQualityMetrics(
        width_px=w,
        height_px=h,
        char_height_est_px=round(char_h, 2),
        laplacian_sharpness=round(lap_var, 4),
        motion_blur_score=round(motion_blur_score, 4),
        glare_fraction=round(glare_frac, 4),
        underexposed_fraction=round(under_frac, 4),
        contrast_std=round(contrast_std, 4),
        perspective_skew_deg=round(perspective_skew_deg, 2),
        noise_sigma=round(noise_sigma, 4),
        usability_verdict=verdict,
        composite_rank_score=rank,
        rejection_reasons=reasons,
    )


def select_top_plate_frames(
    observations: List[Dict[str, Any]],
    *,
    top_k: int = 6,
) -> Dict[str, List[Dict[str, Any]]]:
    """Partition candidate plate crops into selected Top-K usable frames and explicitly rejected frames."""
    usable = []
    rejected = []
    for obs in observations:
        q: PlateQualityMetrics = obs["quality"]
        if q.usability_verdict == "UNREADABLE":
            rejected.append({**obs, "rejected": True, "reasons": q.rejection_reasons})
        else:
            usable.append(obs)

    usable_sorted = sorted(usable, key=lambda x: -float(x["quality"].composite_rank_score))
    accepted = usable_sorted[: max(1, int(top_k))]
    for extra in usable_sorted[max(1, int(top_k)) :]:
        rejected.append({**extra, "rejected": True, "reasons": ["RANK_BELOW_TOP_K_CAP"]})

    return {"accepted": accepted, "rejected": rejected}
