"""Image Validation, Bit-Depth Guard, Monochrome/IR Check, Hashing, and Watermarking for M9."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import re
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_id(value: str, field_name: str = "identifier") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"Invalid {field_name}: must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}} without '..'"
        )
    return value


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


def is_monochrome_or_ir_like(bgr: np.ndarray, chroma_thresh: float = 3.5) -> bool:
    """Detect monochrome / night-IR frames so M9 refuses false colourization."""
    if bgr.ndim == 2 or (bgr.ndim == 3 and bgr.shape[2] == 1):
        return True
    diff_bg = float(np.abs(bgr[:, :, 0].astype(np.float32) - bgr[:, :, 1].astype(np.float32)).mean())
    diff_gr = float(np.abs(bgr[:, :, 1].astype(np.float32) - bgr[:, :, 2].astype(np.float32)).mean())
    return (diff_bg < chroma_thresh) and (diff_gr < chroma_thresh)


def ensure_bgr_uint8(frame: np.ndarray, bit_depth: int = 8) -> Tuple[np.ndarray, bool]:
    converted = False
    arr = frame
    if arr.dtype == np.uint16:
        mx = float((1 << max(8, bit_depth)) - 1)
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / mx)), 0, 255).astype(np.uint8)
        converted = True
    elif arr.dtype in (np.float32, np.float64):
        arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        converted = True
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        converted = True
    return arr, converted


def encode_png_b64(img_bgr: Optional[np.ndarray]) -> Optional[str]:
    if img_bgr is None or img_bgr.size == 0:
        return None
    u8, _ = ensure_bgr_uint8(img_bgr)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def apply_lead_watermark(img_bgr: np.ndarray, label: str = "AI-RECONSTRUCTED LEAD · NOT FOR ID") -> np.ndarray:
    """Attach a clear investigative LEAD banner without altering core pixel statistics when stored raw separately."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(20, min(32, int(h * 0.08)))
    bar = np.zeros((bar_h, w, 3), dtype=np.uint8)
    bar[:, :] = (32, 36, 41)  # Dark Graphite banner BGR
    cv2.rectangle(bar, (0, 0), (w - 1, bar_h - 1), (106, 163, 197), 1)  # Warning amber border BGR
    font_scale = max(0.32, min(0.55, w / 680.0))
    cv2.putText(bar, label, (8, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (158, 202, 226), 1, cv2.LINE_AA)
    return np.vstack([out, bar])


def bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / max(1e-8, aa + ab - inter))
