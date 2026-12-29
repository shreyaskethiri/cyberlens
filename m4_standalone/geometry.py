"""Validated projective transforms for the standalone M4 package.

Coordinate contract
-------------------
* Points are ``(x, y)`` tuples in continuous image coordinates.
* Integer coordinates denote pixel centers; ``(0, 0)`` is the top-left
  pixel center, x increases rightward, and y increases downward.
* A :class:`Homography` is explicitly forward, ``source_space ->
  destination_space``. Points are column vectors and ``p_dst ~ H @ p_src``.
* ``compose(A_to_B, B_to_C)`` returns ``H_B_to_C @ H_A_to_B``.
* General scale transforms are centered at the origin unless a center is
  supplied. Raster resizing is distinct and uses the approved center-aligned
  formula ``x' = sx * (x + 0.5) - 0.5``.

This module does not infer or convert coordinate conventions. Callers must
name spaces and explicitly supply any convention conversion they need.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from m4_standalone.geometry_conventions import center_aligned_scale_matrix

_FLOAT_EPS = np.finfo(np.float64).eps
_SINGULARITY_FACTOR = 32.0
_HORIZON_FACTOR = 64.0


def _space_name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty coordinate-space name")
    return value


def _as_matrix(matrix: object) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.shape != (3, 3):
        raise ValueError("homogeneous transform must have shape (3, 3)")
    if raw.dtype.kind not in "iuf":
        raise ValueError("homogeneous transform must contain real numeric values")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("homogeneous transform must contain only finite values")
    singular_values = np.linalg.svd(result, compute_uv=False)
    if singular_values[0] == 0.0 or singular_values[-1] <= (
        _SINGULARITY_FACTOR * _FLOAT_EPS * singular_values[0]
    ):
        raise ValueError("homogeneous transform is singular or numerically non-invertible")
    return np.array(result, dtype=np.float64, copy=True)


@dataclass(frozen=True, eq=False)
class Homography:
    """A validated forward 3x3 projective transform between named spaces."""

    matrix: np.ndarray
    source_space: str
    destination_space: str

    def __post_init__(self) -> None:
        matrix = _as_matrix(self.matrix)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "source_space", _space_name(self.source_space, "source_space"))
        object.__setattr__(self, "destination_space", _space_name(self.destination_space, "destination_space"))

    def map_points(self, points_xy: Sequence[Sequence[float]] | Sequence[float] | np.ndarray) -> np.ndarray:
        """Map one ``(2,)`` point or an ``(N, 2)`` array forward.

        Homogeneous normalization is applied per point. Points on or
        numerically too close to the projective horizon are rejected.
        """
        points = np.asarray(points_xy, dtype=np.float64)
        single_point = points.ndim == 1
        if single_point:
            if points.shape != (2,):
                raise ValueError("a single point must have shape (2,)")
            points = points.reshape(1, 2)
        elif points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (2,) or (N, 2)")
        if not np.isfinite(points).all():
            raise ValueError("points must contain only finite coordinates")

        homogeneous = np.column_stack((points, np.ones(points.shape[0], dtype=np.float64)))
        mapped = homogeneous @ self.matrix.T
        if not np.isfinite(mapped).all():
            raise ValueError("homogeneous mapping produced non-finite coordinates")

        denominator = mapped[:, 2]
        denominator_scale = (
            np.abs(points[:, 0] * self.matrix[2, 0])
            + np.abs(points[:, 1] * self.matrix[2, 1])
            + abs(self.matrix[2, 2])
        )
        horizon_tolerance = _HORIZON_FACTOR * _FLOAT_EPS * denominator_scale
        if np.any(np.abs(denominator) <= horizon_tolerance):
            raise ValueError("homography maps a point to or too near the projective horizon")

        result = mapped[:, :2] / denominator[:, None]
        if not np.isfinite(result).all():
            raise ValueError("homogeneous normalization produced non-finite coordinates")
        return result[0] if single_point else result

    def inverse(self) -> "Homography":
        """Return the inverse mapping, with source and destination swapped."""
        try:
            inverse_matrix = np.linalg.inv(self.matrix)
        except np.linalg.LinAlgError as exc:  # Defensive; constructor validates first.
            raise ValueError("homogeneous transform cannot be inverted") from exc
        return Homography(inverse_matrix, self.destination_space, self.source_space)

    def then(self, next_transform: "Homography") -> "Homography":
        """Apply this transform, then ``next_transform``."""
        return compose(self, next_transform)


def projective_transform(
    matrix: object, *, source_space: str, destination_space: str
) -> Homography:
    """Create a validated forward projective transform with named spaces."""
    return Homography(np.asarray(matrix), source_space, destination_space)


def identity_transform(space: str) -> Homography:
    """Return an identity transform within one explicitly named space."""
    return Homography(np.eye(3, dtype=np.float64), space, space)


def translation(
    tx: float, ty: float, *, source_space: str, destination_space: str
) -> Homography:
    """Translate pixel-center coordinates by ``(tx, ty)``."""
    if not np.isfinite([tx, ty]).all():
        raise ValueError("translation values must be finite")
    matrix = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
    return Homography(matrix, source_space, destination_space)


def rotation(
    angle_radians: float,
    *,
    source_space: str,
    destination_space: str,
    center_xy: Sequence[float] = (0.0, 0.0),
) -> Homography:
    """Rotate by radians about ``center_xy``.

    The matrix uses standard x/y algebra. Because image y increases downward,
    a positive angle appears clockwise when viewed on the image.
    """
    center = np.asarray(center_xy, dtype=np.float64)
    if not np.isfinite(angle_radians) or center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("rotation angle and center must be finite; center must have shape (2,)")
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    cx, cy = center
    matrix = np.array(
        [
            [cosine, -sine, cx - cosine * cx + sine * cy],
            [sine, cosine, cy - sine * cx - cosine * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Homography(matrix, source_space, destination_space)


def scale(
    scale_x: float,
    scale_y: float | None = None,
    *,
    source_space: str,
    destination_space: str,
    center_xy: Sequence[float] = (0.0, 0.0),
) -> Homography:
    """Geometrically scale about ``center_xy`` (origin by default).

    This is not raster-resize alignment. Use :func:`center_aligned_resize`
    when changing raster dimensions while preserving pixel-cell boundaries.
    """
    sy = scale_x if scale_y is None else scale_y
    center = np.asarray(center_xy, dtype=np.float64)
    if not np.isfinite([scale_x, sy]).all() or scale_x == 0.0 or sy == 0.0:
        raise ValueError("geometric scale factors must be finite and non-zero")
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("scale center must be a finite (x, y) pair")
    cx, cy = center
    matrix = np.array(
        [[scale_x, 0.0, cx * (1.0 - scale_x)],
         [0.0, sy, cy * (1.0 - sy)],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return Homography(matrix, source_space, destination_space)


def center_aligned_resize(
    scale_x: float,
    scale_y: float | None = None,
    *,
    source_space: str,
    destination_space: str,
) -> Homography:
    """Map coordinates between resized rasters using the approved center formula."""
    return Homography(
        center_aligned_scale_matrix(scale_x, scale_y), source_space, destination_space
    )


def compose(first: Homography, second: Homography) -> Homography:
    """Compose ``source->intermediate`` then ``intermediate->destination``.

    The result matrix is ``second.matrix @ first.matrix`` for column-vector
    coordinates. Coordinate-space labels must match exactly.
    """
    if not isinstance(first, Homography) or not isinstance(second, Homography):
        raise TypeError("compose expects two Homography instances")
    if first.destination_space != second.source_space:
        raise ValueError(
            "cannot compose transforms: first destination_space must equal second source_space"
        )
    return Homography(
        second.matrix @ first.matrix,
        first.source_space,
        second.destination_space,
    )


def invert(transform: Homography) -> Homography:
    """Return the inverse transform with reversed coordinate-space labels."""
    if not isinstance(transform, Homography):
        raise TypeError("invert expects a Homography instance")
    return transform.inverse()
