"""
M4: Transform Precision & Quantization Analysis.
Demonstrates:
1. Exact float64 IEEE-754 serialization preserves sub-pixel accuracy (< 10^-6 pixels).
2. Q16.16 fixed-point quantization destroys perspective components (~10^-6),
   causing > 1.0 pixel shifts at image boundaries.
"""

from typing import List, Tuple
import numpy as np
from cctv_forensics.m4_geometry.schemas import matrix_to_hex_list, hex_list_to_matrix


def quantize_q16_16(val: float) -> float:
    """Quantize a float to Q16.16 fixed-point representation (1/65536 resolution)."""
    step = 1.0 / 65536.0
    return round(val / step) * step


def quantize_matrix_q16_16(mat: np.ndarray) -> np.ndarray:
    """Quantize 3x3 homography matrix to Q16.16 fixed-point."""
    q = np.vectorize(quantize_q16_16)
    return q(np.asarray(mat, dtype=np.float64))


def apply_homography(mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Transform N x 2 points using 3x3 homography matrix.
    pts: (N, 2)
    Returns: (N, 2)
    """
    pts = np.asarray(pts, dtype=np.float64)
    N = len(pts)
    ones = np.ones((N, 1), dtype=np.float64)
    homo = np.hstack([pts, ones])  # (N, 3)
    transformed = (mat @ homo.T).T  # (N, 3)
    # Normalize by w
    w = transformed[:, 2:3]
    # Avoid zero division
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return transformed[:, :2] / w


def compute_projection_displacements(
    mat_exact: np.ndarray,
    mat_tested: np.ndarray,
    width: int,
    height: int
) -> Tuple[float, float]:
    """
    Compute max and mean pixel displacement error across frame boundary corners and center.
    Returns: (max_error_px, mean_error_px)
    """
    test_points = np.array([
        [0.0, 0.0],
        [float(width - 1), 0.0],
        [0.0, float(height - 1)],
        [float(width - 1), float(height - 1)],
        [float(width) / 2.0, float(height) / 2.0]
    ], dtype=np.float64)

    pts_exact = apply_homography(mat_exact, test_points)
    pts_tested = apply_homography(mat_tested, test_points)

    errors = np.linalg.norm(pts_exact - pts_tested, axis=1)
    return float(np.max(errors)), float(np.mean(errors))


def generate_perspective_rotation_matrix(
    angle_deg: float = 2.5,
    tilt_deg: float = 1.5,
    width: int = 1920,
    height: int = 1080
) -> np.ndarray:
    """
    Generate a realistic camera rotation homography matrix with small pan/tilt.
    Produces perspective entries on the order of 10^-5 to 10^-6.
    """
    theta = np.radians(angle_deg)
    phi = np.radians(tilt_deg)
    
    # Intrinsic matrix
    f = 1200.0
    cx, cy = width / 2.0, height / 2.0
    K = np.array([
        [f, 0.0, cx],
        [0.0, f, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    
    # 3D Rotation R = Rx * Ry
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(phi), -np.sin(phi)],
        [0.0, np.sin(phi), np.cos(phi)]
    ], dtype=np.float64)
    
    Ry = np.array([
        [np.cos(theta), 0.0, np.sin(theta)],
        [0.0, 1.0, 0.0],
        [-np.sin(theta), 0.0, np.cos(theta)]
    ], dtype=np.float64)
    
    R = Rx @ Ry
    H = K @ R @ np.linalg.inv(K)
    # Normalize so H[2, 2] = 1.0
    H = H / H[2, 2]
    return H

