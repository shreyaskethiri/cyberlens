"""
M4: Backward Geometric Mapping and Composition Order.
Convention:
Destination (Output Stabilized Raster) -> Source (Raw Sensor Raster):
  x_dest -> H_stab^{-1} -> x_undist -> Lens Distortion -> x_dist -> Rolling Shutter -> x_src

Single-resample: Raw pixels are interpolated at most once.
"""

from typing import Tuple, Optional
import cv2
import numpy as np
from cctv_forensics.m4_geometry.schemas import CameraLensModel, RollingShutterParams


def apply_lens_distortion_to_points(
    pts_undist: np.ndarray,
    lens: CameraLensModel
) -> np.ndarray:
    """
    Transform undistorted pinhole coordinates to distorted sensor coordinates
    using the Brown-Conrady model.
    pts_undist: (N, 2) array of [x, y] in pixel coordinates.
    Returns: (N, 2) distorted coordinates [x_dist, y_dist].
    """
    x = pts_undist[:, 0]
    y = pts_undist[:, 1]

    # Convert to normalized camera coordinates
    u = (x - lens.cx) / lens.fx
    v = (y - lens.cy) / lens.fy
    r2 = u * u + v * v
    r4 = r2 * r2
    r6 = r4 * r2

    radial = 1.0 + lens.k1 * r2 + lens.k2 * r4 + lens.k3 * r6
    dx_tan = 2.0 * lens.p1 * u * v + lens.p2 * (r2 + 2.0 * u * u)
    dy_tan = lens.p1 * (r2 + 2.0 * v * v) + 2.0 * lens.p2 * u * v

    u_dist = u * radial + dx_tan
    v_dist = v * radial + dy_tan

    x_dist = u_dist * lens.fx + lens.cx
    y_dist = v_dist * lens.fy + lens.cy

    return np.column_stack([x_dist, y_dist])


def apply_rolling_shutter_compensation_to_points(
    pts_dist: np.ndarray,
    height: int,
    rs: RollingShutterParams,
    velocity_xy: Tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """
    Adjust coordinates for rolling shutter scanline readout timing.
    t(y) = scan_fraction(y) * readout_time_s; scan_fraction follows scan_direction.
    offset = velocity * t(y)
    """
    if rs.readout_time_s is None or rs.readout_time_s <= 0:
        raise ValueError("Rolling-shutter correction requires a positive calibrated readout time")
    if rs.scan_direction not in {"top_to_bottom", "bottom_to_top"}:
        raise ValueError(f"Unsupported rolling-shutter scan direction: {rs.scan_direction}")

    y = pts_dist[:, 1]
    # Scanline fraction [0, 1]
    scan_fraction = np.clip(y / float(height), 0.0, 1.0)
    if rs.scan_direction == "bottom_to_top":
        scan_fraction = 1.0 - scan_fraction
    delta_t = scan_fraction * rs.readout_time_s

    vx, vy = velocity_xy
    x_src = pts_dist[:, 0] + vx * delta_t
    y_src = pts_dist[:, 1] + vy * delta_t
    return np.column_stack([x_src, y_src])


def invert_lens_and_rolling_shutter_points(
    pts_sensor: np.ndarray,
    height: int,
    lens_model: Optional[CameraLensModel],
    rs_params: RollingShutterParams,
    velocity_xy: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Invert known rolling-shutter motion and Brown-Conrady distortion for points.

    Row-time motion is affine in the distorted sensor y coordinate, so it can be
    inverted analytically before OpenCV inverts the lens model.
    """
    points = np.asarray(pts_sensor, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("pts_sensor must have shape (N, 2)")
    if height <= 0:
        raise ValueError("height must be positive")
    if rs_params.readout_time_s is None or rs_params.readout_time_s <= 0:
        raise ValueError("Inversion requires a positive calibrated readout time")
    if rs_params.scan_direction not in {"top_to_bottom", "bottom_to_top"}:
        raise ValueError(f"Unsupported rolling-shutter scan direction: {rs_params.scan_direction}")
    velocity = velocity_xy if velocity_xy is not None else rs_params.velocity_xy
    if velocity is None:
        raise ValueError("Inversion requires calibrated image-plane motion velocity")

    vx, vy = (float(velocity[0]), float(velocity[1]))
    readout = float(rs_params.readout_time_s)
    if rs_params.scan_direction == "top_to_bottom":
        denominator = 1.0 + vy * readout / float(height)
        if abs(denominator) < 1e-12:
            raise ValueError("Rolling-shutter vertical motion makes inversion singular")
        y_dist = points[:, 1] / denominator
        scan_fraction = np.clip(y_dist / float(height), 0.0, 1.0)
    else:
        denominator = 1.0 - vy * readout / float(height)
        if abs(denominator) < 1e-12:
            raise ValueError("Rolling-shutter vertical motion makes inversion singular")
        y_dist = (points[:, 1] - vy * readout) / denominator
        scan_fraction = 1.0 - np.clip(y_dist / float(height), 0.0, 1.0)
    delta_t = scan_fraction * readout
    distorted = np.column_stack([points[:, 0] - vx * delta_t, y_dist])

    if lens_model is None:
        return distorted
    camera_matrix, distortion = lens_model.to_cv_matrix_and_dist()
    return cv2.undistortPoints(
        distorted.reshape(-1, 1, 2), camera_matrix, distortion, P=camera_matrix
    ).reshape(-1, 2)


def compute_backward_mapping_grid(
    width: int,
    height: int,
    h_stab_matrix: np.ndarray,
    lens_model: Optional[CameraLensModel] = None,
    rs_params: Optional[RollingShutterParams] = None,
    rs_velocity_xy: Optional[Tuple[float, float]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute single-pass backward mapping coordinate maps (map_x, map_y)
    for the entire (height, width) raster following correct forensic composition order:
      x_dest -> H_stab^{-1} -> x_undist -> Lens Distortion -> x_dist -> Rolling Shutter -> x_src
    """
    # 1. Output destination grid coordinates
    grid_y, grid_x = np.indices((height, width), dtype=np.float64)
    flat_pts_dest = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    # 2. Invert stabilization transform H_stab^{-1} to find undistorted scene position.
    # A silent identity substitution would misrepresent an invalid transform as
    # a verified correction, so malformed/singular inputs must fail closed.
    matrix = np.asarray(h_stab_matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Stabilization homography must be a finite 3x3 matrix")
    try:
        h_inv = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Stabilization homography is singular") from exc

    ones = np.ones((len(flat_pts_dest), 1), dtype=np.float64)
    homo_dest = np.hstack([flat_pts_dest, ones])
    mapped_homo = (h_inv @ homo_dest.T).T
    w = mapped_homo[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    pts_undist = mapped_homo[:, :2] / w

    # 3. Apply lens distortion model to find distorted sensor coordinate
    if lens_model is not None and any((
        lens_model.k1, lens_model.k2, lens_model.k3, lens_model.p1, lens_model.p2
    )):
        pts_dist = apply_lens_distortion_to_points(pts_undist, lens_model)
    else:
        pts_dist = pts_undist

    # 4. Rolling shutter readout line timing adjustment
    if rs_velocity_xy is None and rs_params is not None:
        rs_velocity_xy = rs_params.velocity_xy
    if (
        rs_params is not None
        and rs_params.readout_time_s is not None
        and rs_params.readout_time_s > 0
        and rs_velocity_xy is not None
    ):
        pts_src = apply_rolling_shutter_compensation_to_points(
            pts_dist, height, rs_params, rs_velocity_xy
        )
    else:
        pts_src = pts_dist

    map_x = pts_src[:, 0].reshape((height, width)).astype(np.float32)
    map_y = pts_src[:, 1].reshape((height, width)).astype(np.float32)

    return map_x, map_y


def compute_reversed_mapping_grid(
    width: int,
    height: int,
    h_stab_matrix: np.ndarray,
    lens_model: Optional[CameraLensModel] = None,
    rs_params: Optional[RollingShutterParams] = None,
    rs_velocity_xy: Tuple[float, float] = (0.0, 0.0)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    WRONG / REVERSED COMPOSITION ORDER (for testing and proof):
    Applies distortion first before homography inversion.
    Mathematically invalid because lens distortion operates in optical camera coordinates,
    not in stabilized coordinates.
    """
    grid_y, grid_x = np.indices((height, width), dtype=np.float64)
    flat_pts_dest = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    # Wrong order: distort destination directly before homography inversion
    if lens_model is not None:
        pts_dist = apply_lens_distortion_to_points(flat_pts_dest, lens_model)
    else:
        pts_dist = flat_pts_dest

    try:
        h_inv = np.linalg.inv(h_stab_matrix)
    except np.linalg.LinAlgError:
        h_inv = np.eye(3, dtype=np.float64)

    ones = np.ones((len(pts_dist), 1), dtype=np.float64)
    homo = np.hstack([pts_dist, ones])
    mapped_homo = (h_inv @ homo.T).T
    w = mapped_homo[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    pts_src = mapped_homo[:, :2] / w

    map_x = pts_src[:, 0].reshape((height, width)).astype(np.float32)
    map_y = pts_src[:, 1].reshape((height, width)).astype(np.float32)
    return map_x, map_y

