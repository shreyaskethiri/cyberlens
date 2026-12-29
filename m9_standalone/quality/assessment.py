"""Explainable Facial-Region Source Quality & Information Availability Assessment for M9."""

from __future__ import annotations

from typing import List, Optional
import cv2
import numpy as np

from m9_standalone.core.types import FaceLandmarks5Pt, FaceQualityMetrics


def _shannon_entropy(gray_u8: np.ndarray) -> float:
    hist = cv2.calcHist([gray_u8], [0], None, [64], [0, 256]).ravel().astype(np.float64)
    p = hist / max(1.0, hist.sum())
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _jpeg_blockiness(gray_f: np.ndarray) -> float:
    """Measure 8x8 block boundary gradient step relative to interior gradient step."""
    h, w = gray_f.shape
    if h < 24 or w < 24:
        return 0.0
    dx = np.abs(np.diff(gray_f, axis=1))
    b_cols = np.arange(7, dx.shape[1], 8)
    if len(b_cols) == 0:
        return 0.0
    boundary = float(dx[:, b_cols].mean())
    interior = float(dx.mean()) + 1e-6
    return float(max(0.0, boundary / interior - 1.0))


def assess_face_source_quality(
    raw_face_crop: np.ndarray,
    *,
    landmarks: Optional[FaceLandmarks5Pt] = None,
    validity_coverage: float = 1.0,
) -> FaceQualityMetrics:
    """Measure real signal properties on the UNALIGNED source face crop; flag insufficient source detail honestly."""
    h, w = raw_face_crop.shape[:2] if raw_face_crop.size > 0 else (0, 0)
    if h < 12 or w < 12:
        return FaceQualityMetrics(
            face_width_px=w,
            face_height_px=h,
            inter_ocular_px=0.0,
            laplacian_sharpness=0.0,
            blur_severity=1.0,
            exposure_mean=0.0,
            dynamic_range=0.0,
            contrast_std=0.0,
            noise_sigma=0.0,
            compression_blockiness=0.0,
            saturation_mean=0.0,
            highlight_clip_fraction=0.0,
            underexposed_fraction=1.0,
            occlusion_estimate=1.0,
            landmark_reliability=0.0,
            pose_distortion_score=1.0,
            texture_entropy=0.0,
            source_information_score=0.0,
            usability_verdict="INSUFFICIENT_SOURCE_DETAIL",
            insufficient_source_detail=True,
            composite_rank_score=0.0,
            rejection_reasons=["EMPTY_OR_MICROSCOPIC_FACE_CROP (<12px)"],
        )

    gray_u8 = cv2.cvtColor(raw_face_crop, cv2.COLOR_BGR2GRAY) if raw_face_crop.ndim == 3 else raw_face_crop.copy()
    if gray_u8.dtype == np.uint16:
        gray_u8 = (gray_u8 >> 8).astype(np.uint8)
    gray_f = gray_u8.astype(np.float32) / 255.0

    lap_var = float(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3).var()) * 1000.0
    blur_sev = float(np.clip(1.0 - min(1.0, lap_var / 14.0), 0.0, 1.0))
    exp_mean = float(gray_f.mean())
    p5, p95 = np.percentile(gray_f, [5, 95])
    dyn_range = float(p95 - p5)
    contrast_std = float(gray_f.std())
    med = cv2.medianBlur(gray_f, 3)
    noise_sig = float(np.median(np.abs(gray_f - med)) * 1.4826)
    blockiness = _jpeg_blockiness(gray_f)

    if raw_face_crop.ndim == 3 and raw_face_crop.shape[2] >= 3 and raw_face_crop.dtype == np.uint8:
        hsv = cv2.cvtColor(raw_face_crop, cv2.COLOR_BGR2HSV)
        sat_mean = float(hsv[:, :, 1].mean() / 255.0)
    else:
        sat_mean = 0.0

    hi_clip = float((gray_f >= 0.96).mean())
    under_exp = float((gray_f <= 0.07).mean())
    tex_ent = _shannon_entropy(gray_u8)

    inter_oc = float(landmarks.inter_ocular_px) if landmarks is not None else float(w * 0.24)
    lm_rel = float(landmarks.reliability_score) if (landmarks is not None and landmarks.accepted) else 0.0
    pose_dist = (1.0 - float(landmarks.yaw_symmetry_ratio)) if landmarks is not None else 0.35
    occlusion_est = float(np.clip(1.0 - validity_coverage + (0.25 if (landmarks and not landmarks.accepted) else 0.0), 0.0, 1.0))

    reasons: List[str] = []
    insufficient = False

    if min(w, h) < 48 or inter_oc < 14.0:
        reasons.append(f"LOW_SOURCE_RESOLUTION ({w}x{h}px, inter_ocular={inter_oc:.1f}px)")
        if min(w, h) < 40 or inter_oc < 12.0:
            insufficient = True
    if lap_var < 0.8 and dyn_range < 0.25:
        reasons.append(f"SEVERE_BLUR_AND_LOW_DYNAMIC_RANGE (lap={lap_var:.2f})")
        insufficient = True
    elif lap_var < 2.2:
        reasons.append(f"BLURRED_SOURCE (lap={lap_var:.2f})")
    if tex_ent < 2.2:
        reasons.append(f"LOW_TEXTURE_ENTROPY ({tex_ent:.2f} bits)")
        insufficient = True
    if hi_clip > 0.65:
        reasons.append(f"SEVERE_HIGHLIGHT_CLIPPING ({hi_clip:.0%})")
        insufficient = True
    if under_exp > 0.88 and contrast_std < 0.06:
        reasons.append(f"SEVERE_UNDEREXPOSURE ({under_exp:.0%})")
        insufficient = True
    if blockiness > 0.70:
        reasons.append(f"HEAVY_COMPRESSION_BLOCKINESS ({blockiness:.2f})")
    if landmarks is not None and not landmarks.accepted:
        reasons.append(f"UNRELIABLE_LANDMARKS ({landmarks.rejection_reason})")

    res_norm = min(1.0, min(w, h) / 140.0)
    sharp_norm = min(1.0, lap_var / 15.0)
    ent_norm = min(1.0, tex_ent / 5.8)
    exp_norm = max(0.0, 1.0 - (hi_clip + under_exp) * 1.1)
    vis_norm = max(0.0, 1.0 - occlusion_est)

    src_info = max(0.0, min(1.0, 0.35 * res_norm + 0.30 * ent_norm + 0.20 * sharp_norm + 0.15 * exp_norm))
    rank = max(
        0.0,
        min(
            1.0,
            0.25 * sharp_norm + 0.25 * res_norm + 0.18 * exp_norm + 0.15 * vis_norm + 0.10 * lm_rel + 0.07 * ent_norm,
        ),
    )

    verdict = "INSUFFICIENT_SOURCE_DETAIL" if insufficient else ("DEGRADED_LIMITED" if reasons else "SUFFICIENT")

    return FaceQualityMetrics(
        face_width_px=w,
        face_height_px=h,
        inter_ocular_px=round(inter_oc, 2),
        laplacian_sharpness=round(lap_var, 4),
        blur_severity=round(blur_sev, 4),
        exposure_mean=round(exp_mean, 4),
        dynamic_range=round(dyn_range, 4),
        contrast_std=round(contrast_std, 4),
        noise_sigma=round(noise_sig, 4),
        compression_blockiness=round(blockiness, 4),
        saturation_mean=round(sat_mean, 4),
        highlight_clip_fraction=round(hi_clip, 4),
        underexposed_fraction=round(under_exp, 4),
        occlusion_estimate=round(occlusion_est, 4),
        landmark_reliability=round(lm_rel, 4),
        pose_distortion_score=round(pose_dist, 4),
        texture_entropy=round(tex_ent, 4),
        source_information_score=round(src_info, 4),
        usability_verdict=verdict,
        insufficient_source_detail=insufficient,
        composite_rank_score=round(rank, 4),
        rejection_reasons=reasons,
    )
