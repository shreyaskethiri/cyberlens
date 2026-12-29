"""Shared numeric, encoding, hashing, and formatting utilities for M8."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            buf = fp.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def ensure_bgr_uint8(frame: np.ndarray, bit_depth: int = 8) -> Tuple[np.ndarray, bool]:
    """Convert native frame (10/12/16-bit or GRAY) into 8-bit BGR for AI/OCR without touching source."""
    converted = False
    arr = frame
    if arr.dtype == np.uint16:
        max_v = float((1 << max(8, bit_depth)) - 1)
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / max_v)), 0, 255).astype(np.uint8)
        converted = True
    elif arr.dtype in (np.float32, np.float64):
        arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        converted = True
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        converted = True
    return arr, converted


def encode_crop_png_b64(img_bgr: Optional[np.ndarray]) -> Optional[str]:
    if img_bgr is None or img_bgr.size == 0:
        return None
    u8, _ = ensure_bgr_uint8(img_bgr)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def safe_crop_xyxy(frame: np.ndarray, bbox_xyxy: Sequence[float], pad_ratio: float = 0.08) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    ix1 = max(0, int(np.floor(x1 - px)))
    iy1 = max(0, int(np.floor(y1 - py)))
    ix2 = min(w, int(np.ceil(x2 + px)))
    iy2 = min(h, int(np.ceil(y2 + py)))
    if ix2 <= ix1 or iy2 <= iy1:
        return np.zeros((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype)
    return frame[iy1:iy2, ix1:ix2].copy()


def bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    den = aa + ab - inter
    return float(inter / den) if den > 1e-8 else 0.0
