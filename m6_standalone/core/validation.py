"""Bit-depth, shape, parameter, clipping & channel validation utilities for M6."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Tuple
import numpy as np

from m6_standalone.core.types import FrameFormatInfo


SUPPORTED_DTYPES = {np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")}


def infer_frame_format(
    frame: np.ndarray,
    *,
    color_space: Optional[str] = None,
    bit_depth: Optional[int] = None,
    pixel_format: Optional[str] = None,
) -> FrameFormatInfo:
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray frame, got {type(frame).__name__}")
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}")
    if frame.size == 0:
        raise ValueError("Empty frame array is not supported")
    if frame.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"Unsupported image dtype '{frame.dtype}'. Allowed: uint8, uint16, float32.")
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
            pixel_format = "bgr48le" if inferred_bd == 16 else f"yuv420p{inferred_bd}le_expanded"

    is_mono = channels == 1
    if not is_mono and frame.dtype != np.float32:
        diff_rg = np.abs(frame[..., 2].astype(np.int32) - frame[..., 1].astype(np.int32))
        diff_gb = np.abs(frame[..., 1].astype(np.int32) - frame[..., 0].astype(np.int32))
        scale = float((1 << inferred_bd) - 1) if frame.dtype == np.uint16 else 255.0
        mean_chroma_diff = float((np.mean(diff_rg) + np.mean(diff_gb)) / (2.0 * max(scale, 1.0)))
        is_mono = mean_chroma_diff < 0.004
    elif not is_mono and frame.dtype == np.float32:
        mean_chroma_diff = float(
            (np.mean(np.abs(frame[..., 2] - frame[..., 1])) + np.mean(np.abs(frame[..., 1] - frame[..., 0]))) / 2.0
        )
        is_mono = mean_chroma_diff < 0.004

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
            f"(dtype={fmt.dtype}, pixel_format={fmt.pixel_format}); allowed: {sorted(allowed)}."
        )


def is_ir_monochrome(frame: np.ndarray, fmt: Optional[FrameFormatInfo] = None) -> bool:
    info = fmt or infer_frame_format(frame)
    return bool(info.is_monochrome or info.is_ir_suspected)
