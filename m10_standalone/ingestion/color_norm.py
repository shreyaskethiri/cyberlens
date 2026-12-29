"""Conservative cross-camera color & illumination normalization for vehicle crops.

Strict forensic rules:
- Original raw BGR crop is NEVER modified or overwritten.
- White-balance / exposure normalization is strictly bounded (per-channel gain [0.75, 1.35],
  gentle Lab L-channel brightness alignment, mild CLAHE) so dark gray/black cars do not
  hallucinate into silver/white and strong sodium/blue casts remain flagged honestly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def assess_color_reliability(bgr_crop: np.ndarray) -> Tuple[float, List[str]]:
    """Estimate reliability of RGB vehicle color under current lighting (0..1) plus warnings."""
    if bgr_crop is None or bgr_crop.size == 0:
        return 0.0, ["empty_crop"]

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray)) / 255.0
    under_frac = float(np.mean(gray < 28))
    over_frac = float(np.mean(gray > 235))

    b_m, g_m, r_m = [float(np.mean(bgr_crop[:, :, i])) + 1e-3 for i in range(3)]
    max_ch = max(b_m, g_m, r_m)
    min_ch = min(b_m, g_m, r_m)
    cast_ratio = (max_ch - min_ch) / max(max_ch, 1.0)

    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0

    warnings: List[str] = []
    score = 1.0
    if mean_luma < 0.18 or under_frac > 0.45:
        warnings.append("low_light_color_unreliable")
        score -= 0.35
    if over_frac > 0.35:
        warnings.append("highlight_clipping_color_shift")
        score -= 0.25
    if cast_ratio > 0.28:
        warnings.append("strong_illuminant_color_cast")
        score -= 0.25
    if mean_sat < 0.08 and mean_luma < 0.22:
        warnings.append("near_ir_or_monochrome_appearance")
        score -= 0.20

    return round(max(0.05, min(1.0, score)), 4), warnings


def conservative_color_normalize(bgr_crop: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Produce a conservatively white-balanced and illumination-stabilized BGR copy.

    Never alters input array in place. Returns (normalized_bgr, telemetry).
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return bgr_crop, {"applied": False, "reason": "empty_crop"}

    img_f = bgr_crop.astype(np.float32)
    h, w = img_f.shape[:2]

    # Sample central 80% box to reduce road/sky border bias on white-balance gains
    y0, y1 = int(h * 0.1), max(int(h * 0.9), int(h * 0.1) + 1)
    x0, x1 = int(w * 0.1), max(int(w * 0.9), int(w * 0.1) + 1)
    core = img_f[y0:y1, x0:x1]

    # Minkowski p=2 Shades-of-Gray illuminant estimate
    b_p = float(np.sqrt(np.mean(np.square(core[:, :, 0])))) + 1.0
    g_p = float(np.sqrt(np.mean(np.square(core[:, :, 1])))) + 1.0
    r_p = float(np.sqrt(np.mean(np.square(core[:, :, 2])))) + 1.0
    gray_ref = (b_p + g_p + r_p) / 3.0

    # Conservative clamped gains prevent false color flips across dark/bright paint
    gains = [
        float(np.clip(gray_ref / b_p, 0.78, 1.32)),
        float(np.clip(gray_ref / g_p, 0.78, 1.32)),
        float(np.clip(gray_ref / r_p, 0.78, 1.32)),
    ]
    wb = np.empty_like(img_f)
    for c in range(3):
        wb[:, :, c] = np.clip(img_f[:, :, c] * gains[c], 0.0, 255.0)
    wb_u8 = wb.astype(np.uint8)

    # Gentle L-channel luminance stabilization in CIELAB
    lab = cv2.cvtColor(wb_u8, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    l_f = l_ch.astype(np.float32)

    if mean_l < 95.0:
        # Mild bounded shadow lift without washing blacks
        gamma = float(np.clip(95.0 / max(mean_l, 25.0), 1.0, 1.55))
        l_f = np.power(np.clip(l_f / 255.0, 0.0, 1.0), 1.0 / gamma) * 255.0
    elif mean_l > 175.0:
        gamma = float(np.clip(mean_l / 175.0, 1.0, 1.35))
        l_f = np.power(np.clip(l_f / 255.0, 0.0, 1.0), gamma) * 255.0

    # Mild local contrast preservation
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(4, 4))
    l_norm = clahe.apply(np.clip(l_f, 0, 255).astype(np.uint8))
    # Blend 50% normalized L with 50% original WB L so overall tone stays natural
    l_blend = cv2.addWeighted(l_ch, 0.45, l_norm, 0.55, 0)

    out_bgr = cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    reliability, warnings = assess_color_reliability(bgr_crop)
    return out_bgr, {
        "applied": True,
        "wb_gains_bgr": [round(g, 4) for g in gains],
        "mean_luma_before": round(mean_l, 2),
        "mean_luma_after": round(float(np.mean(l_blend)), 2),
        "color_reliability": reliability,
        "warnings": warnings,
    }
