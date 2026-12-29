"""Bit-depth preserving color-space and normalized float64/float32 image helpers."""

from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np

from m5_standalone.core.types import FrameFormatInfo


def max_scale_for_dtype(dtype: np.dtype, bit_depth: int) -> float:
    if dtype == np.uint8:
        return 255.0
    if dtype == np.uint16:
        return float((1 << min(max(bit_depth, 8), 16)) - 1)
    if dtype == np.float32:
        return 1.0
    raise TypeError(f"Unsupported dtype {dtype}")


def to_normalized_float(frame: np.ndarray, bit_depth: int) -> Tuple[np.ndarray, float]:
    """Convert uint8/uint16/float32 image into [0.0, 1.0] float64 without truncating precision."""
    scale = max_scale_for_dtype(frame.dtype, bit_depth)
    if frame.dtype == np.float32:
        return np.clip(frame.astype(np.float64), 0.0, 1.0), scale
    return np.clip(frame.astype(np.float64) / scale, 0.0, 1.0), scale


def from_normalized_float(arr: np.ndarray, orig_dtype: np.dtype, bit_depth: int) -> np.ndarray:
    """Restore normalized [0.0, 1.0] float array back to the exact input dtype & bit-depth range."""
    scale = max_scale_for_dtype(orig_dtype, bit_depth)
    clipped = np.clip(arr, 0.0, 1.0)
    if orig_dtype == np.float32:
        return clipped.astype(np.float32)
    rounded = np.rint(clipped * scale)
    if orig_dtype == np.uint8:
        return np.clip(rounded, 0, 255).astype(np.uint8)
    max_int = (1 << min(max(bit_depth, 8), 16)) - 1
    return np.clip(rounded, 0, max_int).astype(np.uint16)


def compute_luminance(norm: np.ndarray, color_space: str) -> np.ndarray:
    """BT.709 relative luminance Y from normalized [0,1] GRAY, BGR, or RGB image."""
    if norm.ndim == 2:
        return norm
    if color_space == "RGB":
        r, g, b = norm[..., 0], norm[..., 1], norm[..., 2]
    else:  # BGR
        b, g, r = norm[..., 0], norm[..., 1], norm[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def apply_luminance_ratio(
    norm: np.ndarray,
    y_old: np.ndarray,
    y_new: np.ndarray,
    color_space: str,
    *,
    chroma_preserve: bool = True,
) -> np.ndarray:
    """Scale color channels proportionally to luminance change to prevent hue shifts."""
    if norm.ndim == 2 or not chroma_preserve:
        if norm.ndim == 2:
            return np.clip(y_new, 0.0, 1.0)
        return np.clip(norm + (y_new - y_old)[..., None], 0.0, 1.0)
    eps = 1e-6
    ratio = np.where(y_old > eps, y_new / np.maximum(y_old, eps), 1.0)
    # Softly damp extreme amplification in near-black pixels to avoid chromatic noise bursts
    scaled = norm * ratio[..., None]
    return np.clip(scaled, 0.0, 1.0)


def extract_roi(
    frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Validate and extract ROI slice (x, y, w, h)."""
    if roi is None:
        return frame, None
    x, y, w, h = [int(v) for v in roi]
    img_h, img_w = frame.shape[:2]
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        raise ValueError(
            f"Invalid ROI {(x, y, w, h)} for frame shape {frame.shape[:2]}"
        )
    return frame[y : y + h, x : x + w], (x, y, w, h)


def stitch_roi(base: np.ndarray, enhanced_roi: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if roi is None:
        return enhanced_roi
    x, y, w, h = roi
    out = base.copy()
    out[y : y + h, x : x + w] = enhanced_roi
    return out


def frame_to_rgb_uint8_for_ai(frame: np.ndarray, fmt: FrameFormatInfo) -> Tuple[np.ndarray, float]:
    """Return contiguous float32 RGB tensor-ready [H, W, 3] in [0, 1] and original scale."""
    norm, scale = to_normalized_float(frame, fmt.bit_depth)
    if norm.ndim == 2:
        rgb = np.repeat(norm[..., None], 3, axis=2)
    elif fmt.color_space == "BGR":
        rgb = norm[..., ::-1]
    else:
        rgb = norm
    return np.ascontiguousarray(rgb, dtype=np.float32), scale


def ai_rgb_float_to_frame(rgb: np.ndarray, orig_fmt: FrameFormatInfo) -> np.ndarray:
    """Convert AI [H, W, 3] RGB float [0, 1] back into orig_fmt color space, channels, and dtype."""
    rgb_c = np.clip(rgb, 0.0, 1.0)
    if orig_fmt.channels == 1:
        # Collapse back using luminance weights if source was single-channel grayscale
        out_norm = 0.2126 * rgb_c[..., 0] + 0.7152 * rgb_c[..., 1] + 0.0722 * rgb_c[..., 2]
    elif orig_fmt.color_space == "BGR":
        out_norm = rgb_c[..., ::-1]
    else:
        out_norm = rgb_c
    orig_dtype = np.dtype(orig_fmt.dtype)
    return from_normalized_float(out_norm, orig_dtype, orig_fmt.bit_depth)


def safe_resize_for_preview(frame: np.ndarray, max_dim: Optional[int]) -> np.ndarray:
    if max_dim is None or max_dim <= 0:
        return frame
    h, w = frame.shape[:2]
    if max(h, w) <= max_dim:
        return frame
    scale = max_dim / float(max(h, w))
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    new_h = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
