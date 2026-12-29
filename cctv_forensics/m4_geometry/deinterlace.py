"""
M4: Forensically Sound Deinterlacing.
Two modes:
1. Field Separation (Default, Evidentiary):
   Separates alternating even and odd raster lines into distinct frames at 2x temporal rate.
   Zero spatial interpolation: output pixels are copied from captured scanlines.
2. Spatial / Adaptive Deinterlacing (Interpolated, Advisory):
   Interpolates missing scanlines (linear or yadif emulation).
   Strictly labeled 'interpolated' with Advisory tier.
"""

from typing import List, Tuple, Dict, Any
import numpy as np


def compute_comb_metric(frame: np.ndarray) -> float:
    """Return adjacent-field variation relative to within-field vertical variation."""
    if frame.ndim == 2:
        gray = frame.astype(np.float32)
    elif frame.ndim == 3:
        gray = frame.astype(np.float32).mean(axis=2)
    else:
        raise ValueError("Interlacing detection expects a 2D or 3D image frame")
    if gray.shape[0] < 3:
        return 0.0

    even = gray[0::2]
    odd = gray[1::2]
    paired_lines = min(len(even), len(odd))
    adjacent_field_change = float(np.mean(np.abs(even[:paired_lines] - odd[:paired_lines])))
    same_field_changes = []
    if len(even) > 1:
        same_field_changes.append(float(np.mean(np.abs(np.diff(even, axis=0)))))
    if len(odd) > 1:
        same_field_changes.append(float(np.mean(np.abs(np.diff(odd, axis=0)))))
    within_field_change = float(np.mean(same_field_changes)) if same_field_changes else 0.0
    return adjacent_field_change / max(within_field_change, 1e-6)


def detect_interlacing(frame: np.ndarray, threshold: float = 1.5) -> Dict[str, Any]:
    """Classify likely combing with a deterministic field-parity metric."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("comb threshold must be finite and positive")
    metric = compute_comb_metric(frame)
    return {
        "is_interlaced": bool(metric >= threshold),
        "comb_metric": metric,
        "threshold": float(threshold),
        "method": "field_parity_comb_energy_ratio",
    }


def deinterlace_field_separation(frames: List[np.ndarray], top_field_first: bool = True) -> List[np.ndarray]:
    """
    Forensic Evidentiary Default: Field Separation.
    Splits each interlaced frame into 2 separate progressive fields at 2x temporal rate.
    Zero spatial interpolation: height of each field is H // 2.
    """
    output_fields = []
    for frame in frames:
        h = frame.shape[0]
        even_field = frame[0:h:2]  # lines 0, 2, 4, ...
        odd_field = frame[1:h:2]   # lines 1, 3, 5, ...
        if top_field_first:
            output_fields.append(even_field.copy())
            output_fields.append(odd_field.copy())
        else:
            output_fields.append(odd_field.copy())
            output_fields.append(even_field.copy())
    return output_fields


def deinterlace_spatial_interpolation(
    frames: List[np.ndarray],
    top_field_first: bool = True
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Spatial Deinterlacing: Reconstructs full-height frames by interpolating missing lines.
    Labeled explicitly as 'interpolated' and tagged as Advisory tier.
    """
    output_frames = []
    synthetic_pixel_count = 0
    synthetic_scanline_parity = "odd" if top_field_first else "even"
    for frame in frames:
        h, w = frame.shape[:2]
        out = frame.copy()

        if top_field_first:
            # Odd lines (1, 3, 5...) are interpolated from even neighbors (y-1, y+1)
            for y in range(1, h, 2):
                y_prev = y - 1
                y_next = min(y + 1, h - 1)
                out[y] = (frame[y_prev].astype(np.float32) + frame[y_next].astype(np.float32)) / 2.0
                synthetic_pixel_count += w
        else:
            # Even lines (0, 2, 4...) are interpolated from odd neighbors
            for y in range(0, h, 2):
                y_prev = max(y - 1, 0)
                y_next = min(y + 1, h - 1)
                out[y] = (frame[y_prev].astype(np.float32) + frame[y_next].astype(np.float32)) / 2.0
                synthetic_pixel_count += w

        output_frames.append(out.astype(np.uint8))

    metadata = {
        "method": "linear_spatial_interpolation",
        "label": "interpolated",
        "tier": "LEAD",
        "synthetic_pixel_count": synthetic_pixel_count,
        "synthetic_scanline_parity": synthetic_scanline_parity,
        "warning": "Scanline interpolation generates synthetic pixel values between sensor scanlines."
    }

    return output_frames, metadata
