"""Lossless field extraction and a diagnostic comb score for standalone M4."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FieldPair:
    first: np.ndarray
    second: np.ndarray
    declared_order: str
    order_status: str


def separate_fields(frame, *, declared_order=None):
    image=np.asarray(frame)
    if image.dtype!=np.uint8 or image.ndim not in (2,3) or image.shape[0]<4 or image.shape[0]%2 or image.shape[1]<2:
        raise ValueError("field separation requires even-height uint8 image")
    if declared_order not in ("top_first","bottom_first"):
        raise ValueError("field order must be explicitly declared")
    top=image[0::2].copy(); bottom=image[1::2].copy()
    first,second=(top,bottom) if declared_order=="top_first" else (bottom,top)
    # Pixel rows alone cannot authenticate field chronology; do not claim it.
    return FieldPair(first,second,declared_order,"DECLARED_NOT_INDEPENDENTLY_VERIFIED")


def comb_score(frame, *, motion_mask=None):
    """Odd/even row disagreement beyond same-parity vertical gradient."""
    image=np.asarray(frame)
    if image.dtype!=np.uint8 or image.ndim!=2 or image.shape[0]<6 or image.shape[1]<4:
        raise ValueError("comb diagnostic requires grayscale uint8 frame")
    if motion_mask is None:
        mask=np.ones(image.shape,bool)
    else:
        mask=np.asarray(motion_mask)
        if mask.dtype!=bool or mask.shape!=image.shape: raise ValueError("invalid moving-region mask")
    a=image.astype(np.float64)
    valid=mask[1:-1]&mask[:-2]&mask[2:]
    if valid.sum()<16: raise ValueError("insufficient moving-region pixels")
    # A progressive smooth trajectory has its middle row near the interpolation
    # of adjacent rows; combed moving edges violate that relation.
    curvature=np.abs(a[1:-1]-(a[:-2]+a[2:])/2)[valid]
    return float(np.mean(curvature))
