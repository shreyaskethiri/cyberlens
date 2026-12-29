"""Reference, No-Reference Artifact, Comparison & Temporal Consistency Metrics for M9 (Zero Identity Claim)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence
import cv2
import numpy as np


def _to_f01(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        return np.clip(img.astype(np.float32) / 65535.0, 0.0, 1.0)
    if img.dtype in (np.float32, np.float64):
        return np.clip(img.astype(np.float32), 0.0, 1.0)
    return np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    mu1 = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu2 = cv2.GaussianBlur(b, (7, 7), 1.5)
    sig1_sq = np.maximum(0.0, cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu1 * mu1)
    sig2_sq = np.maximum(0.0, cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu2 * mu2)
    sig12 = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + C1) * (2.0 * sig12 + C2)
    den = (mu1 * mu1 + mu2 * mu2 + C1) * (sig1_sq + sig2_sq + C2)
    return float(np.mean(num / np.maximum(1e-8, den)))


def compute_artifact_flags(restored_bgr: np.ndarray, orig_bgr: np.ndarray) -> Dict[str, Any]:
    """Measure edge overshoot, noise amplification, clipping, smoothing, and colour shift relative to original."""
    r = _to_f01(restored_bgr)
    o = _to_f01(cv2.resize(orig_bgr, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_CUBIC))
    rg = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) if r.ndim == 3 else r
    og = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o

    # Ringing / Overshoot: pixels exceeding local 5x5 source range near high gradients
    o_max = cv2.dilate(og, np.ones((5, 5), np.float32))
    o_min = cv2.erode(og, np.ones((5, 5), np.float32))
    overshoot = float(((rg > o_max + 0.06) | (rg < o_min - 0.06)).mean())

    med_r = cv2.medianBlur(rg, 3)
    med_o = cv2.medianBlur(og, 3)
    noise_r = float(np.median(np.abs(rg - med_r)) * 1.4826)
    noise_o = float(np.median(np.abs(og - med_o)) * 1.4826)
    noise_amp_ratio = float(noise_r / max(1e-4, noise_o))

    lap_r = float(cv2.Laplacian(rg, cv2.CV_32F, ksize=3).var())
    lap_o = float(cv2.Laplacian(og, cv2.CV_32F, ksize=3).var())
    smoothing_ratio = float(lap_r / max(1e-6, lap_o))

    hi_clip = float((rg >= 0.98).mean())
    lo_clip = float((rg <= 0.02).mean())

    color_shift = 0.0
    if r.ndim == 3 and o.ndim == 3:
        lab_r = cv2.cvtColor((r * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_o = cv2.cvtColor((o * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        color_shift = float(np.sqrt((lab_r[:, :, 1] - lab_o[:, :, 1]) ** 2 + (lab_r[:, :, 2] - lab_o[:, :, 2]) ** 2).mean())

    flags: List[str] = []
    if overshoot > 0.08:
        flags.append(f"RINGING_OR_EDGE_OVERSHOOT ({overshoot:.1%})")
    if noise_amp_ratio > 1.8 and noise_r > 0.025:
        flags.append(f"NOISE_AMPLIFICATION ({noise_amp_ratio:.2f}x)")
    if smoothing_ratio < 0.35:
        flags.append(f"EXCESSIVE_SMOOTHING (lap_ratio={smoothing_ratio:.2f})")
    if hi_clip > 0.08 or lo_clip > 0.15:
        flags.append(f"TONAL_CLIPPING (hi={hi_clip:.1%}, lo={lo_clip:.1%})")
    if color_shift > 8.0:
        flags.append(f"COLOUR_CHROMA_SHIFT (ab_delta={color_shift:.1f})")

    return {
        "overshoot_fraction": round(overshoot, 4),
        "noise_amplification_ratio": round(noise_amp_ratio, 3),
        "laplacian_detail_ratio": round(smoothing_ratio, 3),
        "highlight_clip_fraction": round(hi_clip, 4),
        "shadow_clip_fraction": round(lo_clip, 4),
        "chroma_shift_lab": round(color_shift, 2),
        "artifact_flags": flags,
    }


def compute_face_comparison_metrics(restored_bgr: np.ndarray, orig_bgr: np.ndarray) -> Dict[str, Any]:
    """Compare restored face vs original aligned/unaligned crop (without asserting ground-truth accuracy)."""
    r = _to_f01(restored_bgr)
    o = _to_f01(cv2.resize(orig_bgr, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_CUBIC))
    rg = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) if r.ndim == 3 else r
    og = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY) if o.ndim == 3 else o

    mad = float(np.mean(np.abs(r - o)))
    rmse = float(np.sqrt(np.mean((r - o) ** 2)))

    # Edge magnitude difference
    er = np.hypot(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    eo = np.hypot(cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3))
    edge_delta = float(np.mean(np.abs(er - eo)))

    # Unsupported detail change fraction (pixels where restored edge >> original edge)
    unsupported_edge_frac = float(((er > eo * 1.8 + 0.08)).mean())
    ssim_val = _ssim_gray(rg, og)

    return {
        "pixel_mad_vs_orig": round(mad, 4),
        "pixel_rmse_vs_orig": round(rmse, 4),
        "ssim_vs_orig": round(ssim_val, 4),
        "edge_magnitude_delta": round(edge_delta, 4),
        "unsupported_detail_addition_fraction": round(unsupported_edge_frac, 4),
    }


def compute_reference_metrics(restored_bgr: np.ndarray, reference_gt_bgr: np.ndarray) -> Dict[str, Any]:
    """Full-reference metrics strictly when a controlled ground-truth reference exists (never implies ID accuracy)."""
    r = _to_f01(restored_bgr)
    g = _to_f01(cv2.resize(reference_gt_bgr, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_CUBIC))
    mse = float(np.mean((r - g) ** 2))
    psnr = 20.0 * math.log10(1.0 / math.sqrt(max(1e-10, mse)))
    rg = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) if r.ndim == 3 else r
    gg = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    ssim = _ssim_gray(rg, gg)

    er = np.hypot(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    eg = np.hypot(cv2.Sobel(gg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gg, cv2.CV_32F, 0, 1, ksize=3))
    edge_pres = float(np.corrcoef(er.ravel(), eg.ravel())[0, 1]) if er.std() > 1e-6 and eg.std() > 1e-6 else 0.0

    lab_r = cv2.cvtColor((r * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) if r.ndim == 3 else None
    lab_g = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) if g.ndim == 3 else None
    col_dev = float(np.mean(np.sqrt(np.sum((lab_r - lab_g) ** 2, axis=2)))) if (lab_r is not None and lab_g is not None) else 0.0

    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(ssim, 4),
        "edge_correlation": round(edge_pres, 4),
        "color_delta_e_lab": round(col_dev, 3),
        "note": "Controlled-reference structural similarity only; does NOT validate biometric identity accuracy.",
    }


def compute_temporal_consistency(frames_bgr: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Measure frame-to-frame luminance shift, colour drift, texture flicker, and SSIM instability."""
    if len(frames_bgr) < 2:
        return {"frame_pairs": 0, "flicker_index": 0.0, "mean_luma_jump": 0.0, "mean_chroma_jump": 0.0, "mean_adjacent_ssim": 1.0, "note": "Single frame only."}

    th, tw = frames_bgr[0].shape[:2]
    luma_jumps, chroma_jumps, lap_jumps, ssims = [], [], [], []
    prev = _to_f01(frames_bgr[0])
    for cur_raw in frames_bgr[1:]:
        cur = _to_f01(cv2.resize(cur_raw, (tw, th), interpolation=cv2.INTER_CUBIC))
        pg = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY) if prev.ndim == 3 else prev
        cg = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY) if cur.ndim == 3 else cur
        luma_jumps.append(float(np.abs(pg.mean() - cg.mean())))
        chroma_jumps.append(float(np.abs(prev[:, :, :2].mean() - cur[:, :, :2].mean())) if cur.ndim == 3 else 0.0)
        lp = float(cv2.Laplacian(pg, cv2.CV_32F, ksize=3).var())
        lc = float(cv2.Laplacian(cg, cv2.CV_32F, ksize=3).var())
        lap_jumps.append(abs(lp - lc) / max(1e-5, 0.5 * (lp + lc)))
        ssims.append(_ssim_gray(pg, cg))
        prev = cur

    flicker = float(np.mean(luma_jumps) + 0.5 * np.mean(lap_jumps) + (1.0 - float(np.mean(ssims))))
    return {
        "frame_pairs": len(luma_jumps),
        "mean_luma_jump": round(float(np.mean(luma_jumps)), 4),
        "mean_chroma_jump": round(float(np.mean(chroma_jumps)), 4),
        "mean_texture_instability": round(float(np.mean(lap_jumps)), 4),
        "mean_adjacent_ssim": round(float(np.mean(ssims)), 4),
        "flicker_index": round(flicker, 4),
    }
