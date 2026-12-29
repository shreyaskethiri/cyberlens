"""Strict bit-depth, shape, parameter, and clipping validation utilities."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Tuple
import numpy as np

from m5_standalone.core.types import ClippingReport, FrameFormatInfo


SUPPORTED_DTYPES = {np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")}


def infer_frame_format(
    frame: np.ndarray,
    *,
    color_space: Optional[str] = None,
    bit_depth: Optional[int] = None,
    pixel_format: Optional[str] = None,
) -> FrameFormatInfo:
    """Inspect ndarray shape/dtype and return explicit FrameFormatInfo without downcasting."""
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray frame, got {type(frame).__name__}")
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}")
    if frame.size == 0:
        raise ValueError("Empty frame array is not supported")
    if frame.dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"Unsupported image dtype '{frame.dtype}'. Allowed dtypes: uint8, uint16, float32."
        )
    if frame.dtype == np.float32 and not np.all(np.isfinite(frame)):
        raise ValueError("Float32 frame contains non-finite values (NaN or Inf)")

    h, w = int(frame.shape[0]), int(frame.shape[1])
    channels = 1 if frame.ndim == 2 else int(frame.shape[2])
    if channels not in (1, 3):
        raise ValueError(f"Unsupported channel count {channels}; only 1 (GRAY) or 3 (BGR/RGB) supported")

    inferred_cs = color_space or ("GRAY" if channels == 1 else "BGR")
    if channels == 1 and inferred_cs != "GRAY":
        raise ValueError(f"Channel count 1 conflicts with color_space='{inferred_cs}'")
    if channels == 3 and inferred_cs not in ("BGR", "RGB"):
        raise ValueError(f"Channel count 3 conflicts with color_space='{inferred_cs}'")

    if bit_depth is None:
        if frame.dtype == np.uint8:
            inferred_bd = 8
        elif frame.dtype == np.uint16:
            max_val = int(frame.max())
            inferred_bd = 10 if max_val <= 1023 else (12 if max_val <= 4095 else 16)
        else:
            inferred_bd = 32
    else:
        inferred_bd = int(bit_depth)

    if pixel_format is None:
        if channels == 1:
            pixel_format = "gray" if inferred_bd <= 8 else f"gray{inferred_bd}le"
        elif inferred_bd <= 8:
            pixel_format = "bgr24" if inferred_cs == "BGR" else "rgb24"
        else:
            pixel_format = f"bgr48le" if inferred_bd == 16 else f"yuv420p{inferred_bd}le_expanded"

    is_mono = channels == 1
    if not is_mono and frame.dtype != np.float32:
        diff_rg = np.abs(frame[..., 2].astype(np.int32) - frame[..., 1].astype(np.int32))
        diff_gb = np.abs(frame[..., 1].astype(np.int32) - frame[..., 0].astype(np.int32))
        scale = float((1 << inferred_bd) - 1) if frame.dtype == np.uint16 else 255.0
        mean_chroma_diff = float((np.mean(diff_rg) + np.mean(diff_gb)) / (2.0 * max(scale, 1.0)))
        is_mono = mean_chroma_diff <= (4.0 / 255.0) and float(np.percentile(np.maximum(diff_rg, diff_gb), 99)) / max(scale, 1.0) <= (5.0 / 255.0)
    elif not is_mono and frame.dtype == np.float32:
        mean_chroma_diff = float(
            (np.mean(np.abs(frame[..., 2] - frame[..., 1])) + np.mean(np.abs(frame[..., 1] - frame[..., 0]))) / 2.0
        )
        p99_diff = np.percentile(np.maximum(np.abs(frame[..., 2] - frame[..., 1]), np.abs(frame[..., 1] - frame[..., 0])), 99)
        is_mono = mean_chroma_diff <= (4.0 / 255.0) and float(p99_diff) <= (5.0 / 255.0)

    return FrameFormatInfo(
        color_space=inferred_cs,  # type: ignore[arg-type]
        dtype=str(frame.dtype),
        bit_depth=inferred_bd,
        channels=channels,
        width=w,
        height=h,
        pixel_format=pixel_format,
        is_ir_suspected=is_mono and channels == 3,
        is_monochrome=is_mono,
    )


def validate_finite_float(name: str, val: Any, low: Optional[float] = None, high: Optional[float] = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if low is not None and fval < low:
        raise ValueError(f"Parameter '{name}'={fval} must be >= {low}")
    if high is not None and fval > high:
        raise ValueError(f"Parameter '{name}'={fval} must be <= {high}")
    return fval


def validate_int_range(name: str, val: Any, low: Optional[int] = None, high: Optional[int] = None, odd: bool = False) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
    ival = int(val)
    if low is not None and ival < low:
        raise ValueError(f"Parameter '{name}'={ival} must be >= {low}")
    if high is not None and ival > high:
        raise ValueError(f"Parameter '{name}'={ival} must be <= {high}")
    if odd and ival % 2 == 0:
        raise ValueError(f"Parameter '{name}'={ival} must be an odd integer")
    return ival


def validate_supported_bit_depth(fmt: FrameFormatInfo, allowed_bit_depths: Iterable[int], operation_name: str) -> None:
    allowed = set(allowed_bit_depths)
    if fmt.bit_depth not in allowed:
        raise ValueError(
            f"Operation '{operation_name}' does not support bit depth {fmt.bit_depth} "
            f"(dtype={fmt.dtype}, pixel_format={fmt.pixel_format}); allowed bit depths: {sorted(allowed)}. "
            "Silent bit-depth truncation is prohibited."
        )


def compute_clipping_report(
    before: np.ndarray,
    after: np.ndarray,
    bit_depth: int,
    *,
    excessive_threshold_percent: float = 5.0,
) -> ClippingReport:
    """Measure absolute and newly introduced shadow/highlight clipping."""
    max_val = float((1 << bit_depth) - 1) if before.dtype == np.uint16 else (1.0 if before.dtype == np.float32 else 255.0)
    low_eps = 0.0 if before.dtype != np.float32 else 1e-6
    high_eps = max_val if before.dtype != np.float32 else (1.0 - 1e-6)

    total = int(after.size)
    if total == 0:
        return ClippingReport()

    low_before = int(np.count_nonzero(before <= low_eps))
    high_before = int(np.count_nonzero(before >= high_eps))
    low_after = int(np.count_nonzero(after <= low_eps))
    high_after = int(np.count_nonzero(after >= high_eps))

    low_pct = round(100.0 * low_after / total, 4)
    high_pct = round(100.0 * high_after / total, 4)
    new_low_pct = round(max(0.0, 100.0 * (low_after - low_before) / total), 4)
    new_high_pct = round(max(0.0, 100.0 * (high_after - high_before) / total), 4)
    excessive = (new_low_pct + new_high_pct) > excessive_threshold_percent
    msg = None
    if excessive:
        msg = (
            f"Excessive clipping introduced: +{new_low_pct:.2f}% crushed blacks, "
            f"+{new_high_pct:.2f}% blown highlights."
        )
    return ClippingReport(
        clipped_low_pixels=low_after,
        clipped_high_pixels=high_after,
        total_pixels=total,
        clipped_low_percent=low_pct,
        clipped_high_percent=high_pct,
        newly_clipped_low_percent=new_low_pct,
        newly_clipped_high_percent=new_high_pct,
        excessive_clipping_warning=excessive,
        message=msg,
    )


def is_ir_monochrome(frame: np.ndarray, fmt: Optional[FrameFormatInfo] = None) -> bool:
    """Detect whether frame exhibits 1-channel or near-zero-chroma IR camera signature."""
    info = fmt or infer_frame_format(frame)
    return bool(info.is_monochrome or info.is_ir_suspected)
