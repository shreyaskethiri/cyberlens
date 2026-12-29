"""
M4: Single-Resample Interpolation Engine and Validity Mask Generator.
Requirements:
1. Single-resample guarantee: Raw pixels are resampled at most once.
2. Validity mask: Tracks valid pixels (1) vs missing/out-of-bounds border pixels (0).
3. No border extrapolation: Out-of-bounds pixels are strictly set to 0 (black/transparent).
"""

from typing import Tuple, Optional
import cv2
import numpy as np


class ResamplingAuditor:
    """Instrumentation to track interpolation passes per frame."""
    def __init__(self):
        self.resample_count: int = 0

    def record_resample(self):
        self.resample_count += 1

    def reset(self):
        self.resample_count = 0


GLOBAL_RESAMPLE_AUDITOR = ResamplingAuditor()


def compute_validity_mask(
    map_x: np.ndarray,
    map_y: np.ndarray,
    width: int,
    height: int
) -> np.ndarray:
    """
    Compute binary validity mask indicating pixels that originate from real sensor bounds.
    Returns: uint8 array of shape (height, width) with values 255 (valid) and 0 (invalid/missing).
    """
    # Valid condition: 0.0 <= x <= (width - 1.0) and 0.0 <= y <= (height - 1.0)
    valid_cond = (
        (map_x >= 0.0) &
        (map_x <= (width - 1.0)) &
        (map_y >= 0.0) &
        (map_y <= (height - 1.0))
    )
    return np.where(valid_cond, np.uint8(255), np.uint8(0))


def single_resample_warp(
    frame: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    auditor: Optional[ResamplingAuditor] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply single-pass backward mapping using cv2.remap.
    Out-of-bounds pixels are set to constant 0 (never border replicated).
    Returns: (warped_frame, validity_mask)
    """
    if auditor is not None:
        auditor.record_resample()
    else:
        GLOBAL_RESAMPLE_AUDITOR.record_resample()

    h, w = frame.shape[:2]
    validity_mask = compute_validity_mask(map_x, map_y, w, h)

    # cv2.remap with BORDER_CONSTANT = 0 ensures no extrapolation/hallucination
    warped = cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # Force any fractional boundary bleed to strict zero
    if len(warped.shape) == 3:
        mask_3ch = validity_mask[:, :, np.newaxis] // 255
        warped = warped * mask_3ch
    else:
        warped = warped * (validity_mask // 255)

    return warped, validity_mask

