"""Section 10: H.264/H.265 compression blocking/ringing/mosquito detection & restoration."""

from __future__ import annotations

from typing import Any, Dict, Optional
import cv2
import numpy as np

from m6_standalone.core.color import (
    apply_luminance_edit,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m6_standalone.core.types import FrameFormatInfo
from m6_standalone.core.validation import infer_frame_format


def detect_compression_artifacts(
    frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
) -> Dict[str, Any]:
    """Measure 8x8 & 4x4 block-boundary discontinuities, edge ringing & mosquito noise."""
    info = fmt or infer_frame_format(frame)
    norm, _ = to_normalized_float(frame, info.bit_depth)
    y = compute_luminance(norm, info.color_space).astype(np.float32)
    h, w = y.shape
    if h < 16 or w < 16:
        return {"blocking_index": 0.0, "ringing_index": 0.0, "mosquito_index": 0.0}

    dh = np.abs(np.diff(y, axis=1))
    dv = np.abs(np.diff(y, axis=0))

    # Block boundaries every 8 pixels (`col = 7, 15, ...`) vs interior diffs (`not % 8 == 7`)
    cols = np.arange(dh.shape[1])
    bh_mask = (cols % 8) == 7
    in_h_mask = ~bh_mask
    rows = np.arange(dv.shape[0])
    bv_mask = (rows % 8) == 7
    in_v_mask = ~bv_mask

    b_edge = 0.5 * (float(dh[:, bh_mask].mean()) if bh_mask.any() else 0.0) + 0.5 * (
        float(dv[bv_mask, :].mean()) if bv_mask.any() else 0.0
    )
    in_edge = 0.5 * (float(dh[:, in_h_mask].mean()) if in_h_mask.any() else 1e-5) + 0.5 * (
        float(dv[in_v_mask, :].mean()) if in_v_mask.any() else 1e-5
    )
    # Excess jump strictly on 8-pixel boundaries relative to interior transitions (>1.05 indicates blockiness)
    blocking_ratio = float(b_edge / max(in_edge, 1e-4))
    blocking_index = round(float(np.clip((blocking_ratio - 1.0) / 3.0, 0.0, 1.0)), 4)

    # Ringing & mosquito noise occur in narrow collars (2..6 px) flanking strong step edges
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    strong_edges = (grad > max(0.18, float(np.percentile(grad, 94)))).astype(np.uint8)
    k5 = np.ones((7, 7), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    collar = (cv2.dilate(strong_edges, k5) - cv2.dilate(strong_edges, k3)) > 0

    lap_abs = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3))
    bg_flat = (grad < 0.08) & (~collar)
    bg_lap = float(lap_abs[bg_flat].mean()) if bg_flat.any() else 0.004
    collar_lap = float(lap_abs[collar].mean()) if collar.any() else bg_lap

    ringing_idx = round(float(np.clip((collar_lap / max(bg_lap, 1e-4) - 1.2) * 0.25, 0.0, 1.0)), 4)
    # Mosquito noise: excess high-frequency energy inside collar above background noise floor
    med = cv2.medianBlur(y, 3)
    resid = np.abs(y - med)
    mosquito_idx = round(
        float(np.clip((float(resid[collar].mean()) - float(resid[bg_flat].mean())) * 18.0, 0.0, 1.0))
        if collar.any() and bg_flat.any()
        else 0.0,
        4,
    )
    return {
        "blocking_index": blocking_index,
        "blocking_boundary_ratio": round(blocking_ratio, 4),
        "ringing_index": ringing_idx,
        "mosquito_index": mosquito_idx,
    }


def deblock_h26x(
    frame: np.ndarray,
    fmt: FrameFormatInfo,
    *,
    strength: float = 0.65,
    block_size: int = 8,
    qp_hint: Optional[float] = None,
) -> np.ndarray:
    """Adaptive boundary-aware deblocking targeting 4x4/8x8 transform grid discontinuities."""
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    y = compute_luminance(norm, fmt.color_space).astype(np.float64)
    h, w = y.shape
    out_y = y.copy()

    # Scale effective loop-filter strength when upstream QP estimate exists (QP 22=gentle, QP 38=strong)
    eff_s = float(strength)
    if qp_hint is not None:
        eff_s = float(np.clip(eff_s * (qp_hint / 28.0), 0.15, 1.0))
    alpha_thresh = 0.04 + 0.14 * eff_s

    bs = 8 if block_size >= 8 else 4
    # Horizontal boundary transitions across cols `k*bs - 1 | k*bs`
    for x in range(bs, w - 1, bs):
        p1 = out_y[:, x - 2] if x >= 2 else out_y[:, x - 1]
        p0 = out_y[:, x - 1]
        q0 = out_y[:, x]
        q1 = out_y[:, x + 1] if x + 1 < w else out_y[:, x]
        jump = np.abs(p0 - q0)
        flat_p = np.abs(p1 - p0) < (alpha_thresh * 0.65)
        flat_q = np.abs(q1 - q0) < (alpha_thresh * 0.65)
        apply_mask = (jump < alpha_thresh) & (jump > 1e-4) & flat_p & flat_q
        delta = np.clip((q0 - p0) * (0.35 * eff_s), -0.05, 0.05)
        out_y[:, x - 1] = np.where(apply_mask, p0 + delta, p0)
        out_y[:, x] = np.where(apply_mask, q0 - delta, q0)

    # Vertical boundary transitions across rows `k*bs - 1 | k*bs`
    for r in range(bs, h - 1, bs):
        p1 = out_y[r - 2, :] if r >= 2 else out_y[r - 1, :]
        p0 = out_y[r - 1, :]
        q0 = out_y[r, :]
        q1 = out_y[r + 1, :] if r + 1 < h else out_y[r, :]
        jump = np.abs(p0 - q0)
        flat_p = np.abs(p1 - p0) < (alpha_thresh * 0.65)
        flat_q = np.abs(q1 - q0) < (alpha_thresh * 0.65)
        apply_mask = (jump < alpha_thresh) & (jump > 1e-4) & flat_p & flat_q
        delta = np.clip((q0 - p0) * (0.35 * eff_s), -0.05, 0.05)
        out_y[r - 1, :] = np.where(apply_mask, p0 + delta, p0)
        out_y[r, :] = np.where(apply_mask, q0 - delta, q0)

    out_norm = apply_luminance_edit(norm, y, out_y)
    return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth)


def deringing_suppress(
    frame: np.ndarray,
    fmt: FrameFormatInfo,
    *,
    strength: float = 0.6,
    edge_threshold: float = 0.14,
) -> np.ndarray:
    """Suppress Gibbs ringing strictly in narrow bands adjacent to strong step edges."""
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    y = compute_luminance(norm, fmt.color_space).astype(np.float32)

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    strong = (grad > edge_threshold).astype(np.uint8)
    collar = cv2.dilate(strong, np.ones((7, 7), np.uint8)) - cv2.dilate(strong, np.ones((3, 3), np.uint8))
    mask = cv2.GaussianBlur((collar > 0).astype(np.float32), (5, 5), 1.0) * float(strength)

    # Edge-preserving bilateral smooth captures ringing oscillations near text/plate outlines
    smooth_y = cv2.bilateralFilter(y, d=5, sigmaColor=0.08 + 0.08 * float(strength), sigmaSpace=2.5)
    y_out = np.clip((1.0 - mask) * y + mask * smooth_y, 0.0, 1.0).astype(np.float64)
    out_norm = apply_luminance_edit(norm, y.astype(np.float64), y_out)
    return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth)


def mosquito_noise_reduce(
    frame: np.ndarray,
    fmt: FrameFormatInfo,
    *,
    strength: float = 0.55,
) -> np.ndarray:
    """Reduce high-frequency DCT/quantization chatter around crisp silhouettes using guided/bilateral blend."""
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    if norm.ndim == 2:
        med = cv2.medianBlur(norm.astype(np.float32), 3).astype(np.float64)
        bil = cv2.bilateralFilter(norm.astype(np.float32), 5, 0.06 + 0.07 * strength, 2.0).astype(np.float64)
        blend = 0.35 * med + 0.65 * bil
        out_norm = (1.0 - strength) * norm + strength * blend
    else:
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        bil_y = cv2.bilateralFilter(y, 5, 0.06 + 0.07 * strength, 2.0).astype(np.float64)
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        # Apply stronger smoothing inside texture/edge halos where mosquito noise lives, protect true sharp crests
        edge_zone = cv2.dilate((grad > 0.12).astype(np.float32), np.ones((5, 5), np.uint8)) * (grad < 0.25)
        w = np.clip(float(strength) * (0.25 + 0.75 * edge_zone), 0.0, 1.0)
        y_out = (1.0 - w) * y.astype(np.float64) + w * bil_y
        out_norm = apply_luminance_edit(norm, y.astype(np.float64), y_out)
    return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth)
