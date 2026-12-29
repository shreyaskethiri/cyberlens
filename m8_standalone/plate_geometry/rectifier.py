"""Plate Quad Corner Estimation, Perspective Homography Rectification & Two-Line Split for M8."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from m8_standalone.core.types import PlateRectificationResult


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(4)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def estimate_plate_corners_local(crop_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Estimate ordered 4 corners `[TL, TR, BR, BL]` inside plate crop and skew angle in degrees."""
    h, w = crop_bgr.shape[:2]
    default_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    if h < 12 or w < 24:
        return default_quad, 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr.copy()
    blur = cv2.GaussianBlur(gray, (3, 3), 0.6)
    edges = cv2.Canny(blur, 45, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0.0
    crop_area = float(h * w)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.28 * crop_area or area > 0.98 * crop_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is not None:
        quad = _order_quad_tl_tr_br_bl(best_quad)
    else:
        ys, xs = np.nonzero(edges > 0)
        if len(xs) < 20:
            return default_quad, 0.0
        pts = np.column_stack([xs, ys]).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        quad = _order_quad_tl_tr_br_bl(box)
        # Clamp within crop bounds
        quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w - 1))
        quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h - 1))

    dx = float(quad[1, 0] - quad[0, 0])
    dy = float(quad[1, 1] - quad[0, 1])
    skew_deg = abs(math.degrees(math.atan2(dy, max(1.0, dx))))
    if skew_deg > 45.0:
        skew_deg = abs(90.0 - skew_deg)
    return quad, round(skew_deg, 2)


def classify_plate_layout(crop_bgr: np.ndarray, force_layout: str = "auto") -> str:
    if force_layout in ("single_line", "double_line"):
        return force_layout
    h, w = crop_bgr.shape[:2]
    aspect = float(w) / max(1.0, float(h))
    if aspect >= 2.25:
        return "single_line"
    if aspect <= 1.75:
        # Verify vertical projection bimodal valley if height sufficient
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        if gray.shape[0] >= 24:
            grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=1)
            mid_lo, mid_hi = int(0.35 * len(grad_y)), int(0.65 * len(grad_y))
            top_p = float(grad_y[:mid_lo].mean()) if mid_lo > 0 else 0.0
            mid_v = float(grad_y[mid_lo:mid_hi].min()) if mid_hi > mid_lo else 0.0
            bot_p = float(grad_y[mid_hi:].mean()) if mid_hi < len(grad_y) else 0.0
            if min(top_p, bot_p) > 1.2 * max(1e-3, mid_v):
                return "double_line"
        return "double_line" if aspect < 1.55 else "single_line"
    return "single_line"


def split_double_line_plate(rectified_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a square/tall two-line plate into top row, bottom row, and horizontal OCR strip."""
    h, w = rectified_bgr.shape[:2]
    gray = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY) if rectified_bgr.ndim == 3 else rectified_bgr
    energy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=1)
    y_lo, y_hi = max(4, int(0.36 * h)), min(h - 4, int(0.64 * h))
    split_y = y_lo + int(np.argmin(energy[y_lo:y_hi])) if y_hi > y_lo else h // 2

    top_row = rectified_bgr[:split_y, :]
    bot_row = rectified_bgr[split_y:, :]
    # Concatenate top + bot side-by-side padded to standard 64px height for single-line OCR engines
    pad_gap = np.full((64, 8, 3), 235, dtype=np.uint8)
    t_res = cv2.resize(top_row, (128, 64), interpolation=cv2.INTER_CUBIC)
    b_res = cv2.resize(bot_row, (160, 64), interpolation=cv2.INTER_CUBIC)
    combined = np.hstack([t_res, pad_gap, b_res])
    return top_row, bot_row, combined


def detect_plate_quad_and_rectify(
    crop_bgr: np.ndarray,
    *,
    interpolation: str = "bicubic",
    force_layout: str = "auto",
    manual_corners_local: Optional[Sequence[Sequence[float]]] = None,
    min_height_for_warp: int = 12,
    apply_homography: bool = True,
) -> Tuple[np.ndarray, PlateRectificationResult]:
    """Rectify perspective skew using OpenCV homography while keeping honest bypass checks."""
    h, w = crop_bgr.shape[:2]
    layout = classify_plate_layout(crop_bgr, force_layout=force_layout)
    out_w, out_h = (192, 96) if layout == "double_line" else (256, 64)

    if h < min_height_for_warp or w < 24:
        return crop_bgr.copy(), PlateRectificationResult(
            applied=False,
            bypass_reason=f"INSUFFICIENT_RESOLUTION_FOR_HOMOGRAPHY ({w}x{h} < min_h={min_height_for_warp})",
            layout_type=layout,
            corners_px=[[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
            interpolation=interpolation,
            output_size_wh=(w, h),
            perspective_skew_deg=0.0,
        )

    if manual_corners_local is not None and len(manual_corners_local) == 4:
        src_pts = _order_quad_tl_tr_br_bl(np.asarray(manual_corners_local, dtype=np.float32))
        dx = float(src_pts[1, 0] - src_pts[0, 0])
        dy = float(src_pts[1, 1] - src_pts[0, 1])
        skew_deg = round(abs(math.degrees(math.atan2(dy, max(1.0, dx)))), 2)
    else:
        src_pts, skew_deg = estimate_plate_corners_local(crop_bgr)

    if not apply_homography:
        norm = cv2.resize(crop_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        return norm, PlateRectificationResult(
            applied=False,
            bypass_reason="RECTIFICATION_DISABLED_BY_CONFIG",
            layout_type=layout,
            corners_px=src_pts.tolist(),
            interpolation=interpolation,
            output_size_wh=(out_w, out_h),
            perspective_skew_deg=skew_deg,
        )

    dst_pts = np.array(
        [[0.0, 0.0], [float(out_w - 1), 0.0], [float(out_w - 1), float(out_h - 1)], [0.0, float(out_h - 1)]],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src_pts, dst_pts, method=0)
    if H is None:
        norm = cv2.resize(crop_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        return norm, PlateRectificationResult(
            applied=False,
            bypass_reason="DEGENERATE_CORNERS_HOMOGRAPHY_BYPASSED",
            layout_type=layout,
            corners_px=src_pts.tolist(),
            interpolation=interpolation,
            output_size_wh=(out_w, out_h),
            perspective_skew_deg=skew_deg,
        )

    interp_map = {
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos4": cv2.INTER_LANCZOS4,
    }
    flag = interp_map.get(interpolation.lower(), cv2.INTER_CUBIC)
    warped = cv2.warpPerspective(crop_bgr, H, (out_w, out_h), flags=flag, borderMode=cv2.BORDER_REPLICATE)
    return warped, PlateRectificationResult(
        applied=True,
        bypass_reason=None,
        layout_type=layout,
        corners_px=[[round(float(x), 2), round(float(y), 2)] for x, y in src_pts.tolist()],
        homography_3x3=[[round(float(v), 6) for v in row] for row in H.tolist()],
        interpolation=interpolation,
        output_size_wh=(out_w, out_h),
        perspective_skew_deg=skew_deg,
    )
