"""Deterministic NumPy reference renderer for M4 forward homographies.

The renderer uses approved integer pixel-center coordinates. ``H_src_to_dst``
maps source coordinates forward; rendering is backward sampling through
``H_dst_to_src = inverse(H_src_to_dst)`` at integer-centered destination pixels.

Reference sampling contract:

* Input is a non-empty uint8 grayscale ``(H,W)`` or channel-last ``(H,W,C)``
  array. Channels are copied/interpolated as-is; no RGB/BGR conversion occurs.
* Interpolation is bilinear. Source samples are converted explicitly to
  float64, blended in a fixed top-then-bottom order, rounded with IEEE
  round-to-nearest/ties-to-even (``numpy.rint``), clipped to [0,255], and
  returned as uint8.
* Valid source coordinates are inclusive pixel-center bounds
  ``0 <= x <= W-1`` and ``0 <= y <= H-1``. At the last row/column the second
  interpolation neighbor is clamped to that edge pixel. Samples outside the
  bounds, non-finite mappings, and points on/near the projective horizon are
  invalid: they receive the caller's constant uint8 fill and a false mask bit.
  Values within ``64 * float64_epsilon * max(image_dimension)`` of a source
  edge are snapped to that exact edge before bounds testing, to preserve exact
  boundary mappings that acquire roundoff from matrix inversion/trigonometry.
* The output is a :class:`RenderResult` containing the image and a bool mask
  where true means that a finite in-bounds source coordinate was sampled.

The source-to-destination homography must be finite throughout the closed
source pixel-center rectangle: because its projective denominator is affine,
its four corner values must be nonzero, safely away from zero, and all have
the same sign. A horizon crossing/touching that rectangle is rejected. This
criterion is invariant to multiplying the homography by any nonzero scalar;
all-negative denominators are valid. Destination pixels whose inverse maps to
the horizon are individually filled and marked invalid.

This auditable reference path does not call OpenCV and makes no claim of
bit-identical output across different NumPy/CPU/platform implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from m4_standalone.geometry import Homography


@dataclass(frozen=True)
class RenderResult:
    """Rendered pixels and validity mask in independent, writable arrays.

    The dataclass prevents field reassignment, but callers may mutate the
    returned arrays. They do not alias or modify the input image.
    """

    image: np.ndarray
    valid_mask: np.ndarray


def _validate_image(image: object) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError("reference renderer input must have dtype uint8")
    if array.ndim not in (2, 3) or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("input must be a non-empty (H,W) or (H,W,C) image")
    if array.ndim == 3 and array.shape[2] <= 0:
        raise ValueError("channel-last input must contain at least one channel")
    return array


def _validate_shape(shape: object) -> tuple[int, int]:
    if isinstance(shape, (str, bytes)):
        raise ValueError("destination_shape must be (height, width)")
    try:
        values = tuple(shape)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("destination_shape must be (height, width)") from exc
    if len(values) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
        raise ValueError("destination_shape must contain two integer dimensions")
    height, width = (int(values[0]), int(values[1]))
    if height <= 0 or width <= 0:
        raise ValueError("destination dimensions must be positive")
    return height, width


def _validate_fill(fill_value: object, channels: int | None) -> int | tuple[int, ...]:
    if channels is None:
        if isinstance(fill_value, (bool, np.bool_)) or not isinstance(fill_value, (int, np.integer)):
            raise ValueError("grayscale fill_value must be an integer in [0,255]")
        value = int(fill_value)
        if not 0 <= value <= 255:
            raise ValueError("fill_value must be in [0,255]")
        return value
    if isinstance(fill_value, (int, np.integer)) and not isinstance(fill_value, (bool, np.bool_)):
        values = (int(fill_value),) * channels
    else:
        if isinstance(fill_value, (str, bytes)):
            raise ValueError("channel fill_value must be an integer or one integer per channel")
        try:
            values = tuple(fill_value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ValueError("channel fill_value must be an integer or one integer per channel") from exc
        if len(values) != channels:
            raise ValueError("channel fill_value length must match image channel count")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= int(v) <= 255 for v in values):
        raise ValueError("each fill channel must be an integer in [0,255]")
    return tuple(int(v) for v in values)


_HORIZON_EPS_FACTOR = 64.0


def _normalized_matrix(transform: Homography) -> np.ndarray:
    """Return a projectively equivalent matrix normalized against scalar size."""
    matrix = transform.matrix
    magnitude = float(np.max(np.abs(matrix)))
    if not np.isfinite(magnitude) or magnitude == 0.0:
        raise ValueError("transform matrix cannot be normalized")
    normalized = matrix / magnitude
    first_nonzero = normalized.ravel()[np.flatnonzero(normalized)]
    if first_nonzero[0] < 0.0:
        normalized = -normalized
    return normalized


def _validate_source_domain(transform: Homography, width: int, height: int) -> None:
    """Reject a homography whose horizon crosses/touches the source center domain.

    The homogeneous denominator is affine in x/y, so its extrema over the
    closed rectangular pixel-center domain occur at its four corners. Strict,
    same-sign corner values therefore prove it has no zero inside the domain.
    The relative near-zero test is invariant to any nonzero global matrix scale.
    """
    matrix = _normalized_matrix(transform)
    corners = np.array(
        [[0.0, 0.0, 1.0], [width - 1.0, 0.0, 1.0],
         [0.0, height - 1.0, 1.0], [width - 1.0, height - 1.0, 1.0]],
        dtype=np.float64,
    )
    row = matrix[2]
    with np.errstate(over="ignore", invalid="ignore"):
        denominators = corners @ row
        scales = np.abs(corners[:, 0] * row[0]) + np.abs(corners[:, 1] * row[1]) + abs(row[2])
        tolerance = _HORIZON_EPS_FACTOR * np.finfo(np.float64).eps * scales
    if not np.isfinite(denominators).all() or np.any(np.abs(denominators) <= tolerance):
        raise ValueError("projective horizon touches or approaches the source image domain")
    if np.any(denominators > 0.0) and np.any(denominators < 0.0):
        raise ValueError("projective horizon crosses the source image domain")


def _map_destination_points(
    inverse_matrix: np.ndarray, destination_points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized inverse mapping with per-point horizon/finite validity.

    The relative horizon test matches ``Homography.map_points``. Masking before
    normalization avoids a single horizon pixel forcing a Python per-pixel
    fallback for the rest of the raster.
    """
    homogeneous = np.column_stack((destination_points, np.ones(len(destination_points))))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mapped = homogeneous @ inverse_matrix.T
        denominator = mapped[:, 2]
        denominator_scale = (
            np.abs(destination_points[:, 0] * inverse_matrix[2, 0])
            + np.abs(destination_points[:, 1] * inverse_matrix[2, 1])
            + abs(inverse_matrix[2, 2])
        )
        tolerance = _HORIZON_EPS_FACTOR * np.finfo(np.float64).eps * denominator_scale
        valid = (
            np.isfinite(mapped).all(axis=1)
            & (np.abs(denominator) > tolerance)
        )
        source_points = np.full((len(destination_points), 2), np.nan, dtype=np.float64)
        source_points[valid] = mapped[valid, :2] / denominator[valid, None]
        valid &= np.isfinite(source_points).all(axis=1)
    source_points[~valid] = np.nan
    return source_points, valid


def render_reference(
    source_image: object,
    forward_transform: Homography,
    destination_shape: Sequence[int],
    *,
    fill_value: int | Sequence[int] = 0,
) -> RenderResult:
    """Backward-render ``source_image`` using a named forward homography.

    ``destination_shape`` is ``(height, width)``. The transform is required to
    be a P1.1 :class:`Homography`; its coordinate labels are preserved by using
    the explicit inverse, and no direction inference is performed.
    """
    image = _validate_image(source_image)
    if not isinstance(forward_transform, Homography):
        raise ValueError("forward_transform must be a validated Homography")
    out_height, out_width = _validate_shape(destination_shape)
    is_gray = image.ndim == 2
    channels = None if is_gray else image.shape[2]
    fill = _validate_fill(fill_value, channels)
    output_shape = (out_height, out_width) if is_gray else (out_height, out_width, channels)
    output = np.empty(output_shape, dtype=np.uint8)
    output[...] = fill
    valid_mask = np.zeros((out_height, out_width), dtype=np.bool_)

    _validate_source_domain(forward_transform, image.shape[1], image.shape[0])

    # Destination coordinates are integer pixel centers, flattened row-major.
    dest_y, dest_x = np.indices((out_height, out_width), dtype=np.float64)
    destination_points = np.column_stack((dest_x.ravel(), dest_y.ravel()))
    inverse = forward_transform.inverse()
    source_points, mapping_valid = _map_destination_points(
        _normalized_matrix(inverse), destination_points
    )

    source_height, source_width = image.shape[:2]
    sx = source_points[:, 0]
    sy = source_points[:, 1]
    edge_tolerance = 64.0 * np.finfo(np.float64).eps * max(source_height, source_width)
    sx = np.where(np.abs(sx) <= edge_tolerance, 0.0, sx)
    sy = np.where(np.abs(sy) <= edge_tolerance, 0.0, sy)
    sx = np.where(np.abs(sx - (source_width - 1)) <= edge_tolerance, source_width - 1.0, sx)
    sy = np.where(np.abs(sy - (source_height - 1)) <= edge_tolerance, source_height - 1.0, sy)
    valid = (
        mapping_valid
        & np.isfinite(sx)
        & np.isfinite(sy)
        & (sx >= 0.0)
        & (sx <= source_width - 1)
        & (sy >= 0.0)
        & (sy <= source_height - 1)
    )
    indices = np.flatnonzero(valid)
    if indices.size:
        x, y = sx[indices], sy[indices]
        x0 = np.floor(x).astype(np.intp)
        y0 = np.floor(y).astype(np.intp)
        x1 = np.minimum(x0 + 1, source_width - 1)
        y1 = np.minimum(y0 + 1, source_height - 1)
        dx, dy = x - x0, y - y0

        # Explicit float64 intermediate and fixed bilinear evaluation order.
        p00 = image[y0, x0].astype(np.float64)
        p10 = image[y0, x1].astype(np.float64)
        p01 = image[y1, x0].astype(np.float64)
        p11 = image[y1, x1].astype(np.float64)
        if is_gray:
            wx, wy = dx, dy
        else:
            wx, wy = dx[:, None], dy[:, None]
        top = p00 * (1.0 - wx) + p10 * wx
        bottom = p01 * (1.0 - wx) + p11 * wx
        values = np.clip(np.rint(top * (1.0 - wy) + bottom * wy), 0.0, 255.0).astype(np.uint8)
        flat_output = output.reshape((-1,) if is_gray else (-1, channels))
        flat_output[indices] = values
        valid_mask.ravel()[indices] = True

    return RenderResult(image=output, valid_mask=valid_mask)
