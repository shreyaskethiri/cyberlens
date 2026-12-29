"""Color normalization, Rec.601/709 luminance preservation, and scaled ROI crop/stitch."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


def bit_depth_max(bit_depth: int, dtype: np.dtype) -> float:
    if dtype == np.float32:
        return 1.0
    if dtype == np.uint8:
        return 255.0
    return float((1 << min(16, max(8, int(bit_depth)))) - 1)


def to_normalized_float(frame: np.ndarray, bit_depth: int) -> Tuple[np.ndarray, float]:
    max_v = bit_depth_max(bit_depth, frame.dtype)
    if frame.dtype == np.float32:
        return np.clip(frame.astype(np.float64), 0.0, 1.0), 1.0
    return np.clip(frame.astype(np.float64) / max_v, 0.0, 1.0), max_v


def from_normalized_float(norm: np.ndarray, dtype: np.dtype, bit_depth: int) -> np.ndarray:
    clamped = np.clip(norm, 0.0, 1.0)
    if dtype == np.float32:
        return clamped.astype(np.float32)
    max_v = bit_depth_max(bit_depth, dtype)
    if dtype == np.uint8:
        return np.round(clamped * 255.0).astype(np.uint8)
    return np.round(clamped * max_v).astype(np.uint16)


def compute_luminance(norm: np.ndarray, color_space: str) -> np.ndarray:
    if norm.ndim == 2:
        return norm
    if color_space.upper() == "RGB":
        return 0.2126 * norm[:, :, 0] + 0.7152 * norm[:, :, 1] + 0.0722 * norm[:, :, 2]
    return 0.2126 * norm[:, :, 2] + 0.7152 * norm[:, :, 1] + 0.0722 * norm[:, :, 0]


def apply_luminance_edit(
    norm_orig: np.ndarray,
    y_old: np.ndarray,
    y_new: np.ndarray,
) -> np.ndarray:
    """Apply luminance detail change cleanly onto BGR/RGB without hue distortion."""
    if norm_orig.ndim == 2:
        return np.clip(y_new, 0.0, 1.0)
    delta = (y_new - y_old)[..., None]
    # Hybrid additive detail preservation on midtones/highlights avoids color clipping in shadows
    ratio = np.where(y_old > 0.05, y_new / np.maximum(y_old, 0.05), 1.0)
    ratio = np.clip(ratio, 0.5, 2.0)[..., None]
    out = np.where(y_old[..., None] > 0.12, norm_orig * ratio, norm_orig + delta)
    return np.clip(out, 0.0, 1.0)


def extract_roi(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    if roi is None:
        return frame, None
    x, y, w, h = [int(v) for v in roi]
    fh, fw = frame.shape[:2]
    x = max(0, min(fw - 1, x))
    y = max(0, min(fh - 1, y))
    w = max(1, min(fw - x, w))
    h = max(1, min(fh - y, h))
    return frame[y : y + h, x : x + w].copy(), (x, y, w, h)


def stitch_roi(base: np.ndarray, enhanced_sub: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if roi is None:
        return enhanced_sub
    x, y, w, h = roi
    out = base.copy()
    out[y : y + h, x : x + w] = enhanced_sub
    return out
