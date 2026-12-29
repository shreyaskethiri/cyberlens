"""Explicit pixel-center coordinate and homography conventions for M4."""

from __future__ import annotations

import numpy as np


def center_aligned_scale_matrix(scale_x: float, scale_y: float | None = None) -> np.ndarray:
    """Map integer-center coordinates to resized integer-center coordinates.

    x' = scale_x * (x + 0.5) - 0.5; likewise for y. This keeps pixel-cell
    boundaries aligned when changing raster dimensions.
    """
    sy = scale_x if scale_y is None else scale_y
    if not np.isfinite(scale_x) or not np.isfinite(sy) or scale_x <= 0 or sy <= 0:
        raise ValueError("scales must be finite and positive")
    return np.array([[scale_x, 0.0, (scale_x - 1.0) / 2.0],
                     [0.0, sy, (sy - 1.0) / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def transform_points(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Apply a forward source-to-destination homography to pixel-center points."""
    points = np.asarray(points_xy, dtype=np.float64)
    matrix = np.asarray(homography, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or matrix.shape != (3, 3):
        raise ValueError("expected points shape (N,2) and homography shape (3,3)")
    if not np.isfinite(points).all() or not np.isfinite(matrix).all():
        raise ValueError("points and homography must be finite")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ matrix.T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("homography maps a point to infinity")
    return mapped[:, :2] / mapped[:, 2, None]


def scale_homography(homography: np.ndarray, source_scale: np.ndarray,
                     destination_scale: np.ndarray) -> np.ndarray:
    """Convert H after scaling both image grids: H' = S_dst H inv(S_src)."""
    h = np.asarray(homography, dtype=np.float64)
    src = np.asarray(source_scale, dtype=np.float64)
    dst = np.asarray(destination_scale, dtype=np.float64)
    if h.shape != (3, 3) or src.shape != (3, 3) or dst.shape != (3, 3):
        raise ValueError("homography and scale transforms must be 3x3")
    if abs(np.linalg.det(src)) < 1e-15:
        raise ValueError("source scale transform must be invertible")
    return dst @ h @ np.linalg.inv(src)


def center_to_edge_matrix() -> np.ndarray:
    """Map integer-centered coordinates to pixel-edge-origin coordinates."""
    return np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])


def convert_homography_convention(homography: np.ndarray,
                                  source_old_to_new: np.ndarray,
                                  destination_old_to_new: np.ndarray) -> np.ndarray:
    """Convert H when coordinate tuples change: C_dst H inverse(C_src)."""
    h = np.asarray(homography, dtype=np.float64)
    csrc = np.asarray(source_old_to_new, dtype=np.float64)
    cdst = np.asarray(destination_old_to_new, dtype=np.float64)
    if any(matrix.shape != (3, 3) for matrix in (h, csrc, cdst)):
        raise ValueError("homography and convention transforms must be 3x3")
    if abs(np.linalg.det(csrc)) < 1e-15:
        raise ValueError("source convention transform must be invertible")
    return cdst @ h @ np.linalg.inv(csrc)


def backward_warp_matrix(source_to_destination: np.ndarray) -> np.ndarray:
    """Return inverse mapping used by backward samplers for a forward H."""
    h = np.asarray(source_to_destination, dtype=np.float64)
    if h.shape != (3, 3) or abs(np.linalg.det(h)) < 1e-15:
        raise ValueError("forward homography must be an invertible 3x3 matrix")
    return np.linalg.inv(h)
