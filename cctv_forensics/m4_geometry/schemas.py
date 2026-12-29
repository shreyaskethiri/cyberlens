"""
M4: Geometric Restoration Schemas.
Defines:
- TransformEntry: frame-by-frame transformation parameters with exact IEEE-754 hex encoding
- CameraLensModel: intrinsic parameters and Brown-Conrady distortion coefficients
- RollingShutterParams: sensor readout timing and scan direction
- TransformTable: complete per-frame transform sequence with validation metadata
- ValidityMask: boolean coverage tracking for un-interpolated borders
"""

import struct
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
import numpy as np


def float64_to_hex(val: float) -> str:
    """Encode float64 into IEEE-754 big-endian 16-character hex string."""
    return struct.pack(">d", float(val)).hex()


def hex_to_float64(h: str) -> float:
    """Decode IEEE-754 big-endian 16-character hex string into float64."""
    return struct.unpack(">d", bytes.fromhex(h))[0]


def matrix_to_hex_list(mat: np.ndarray) -> List[str]:
    """Convert a 3x3 matrix into a list of 9 IEEE-754 hex strings."""
    flat = np.asarray(mat, dtype=np.float64).flatten()
    return [float64_to_hex(v) for v in flat]


def hex_list_to_matrix(hex_list: List[str]) -> np.ndarray:
    """Convert a list of 9 IEEE-754 hex strings into a 3x3 float64 ndarray."""
    if len(hex_list) != 9:
        raise ValueError(f"Expected 9 hex values for 3x3 matrix, got {len(hex_list)}")
    vals = [hex_to_float64(h) for h in hex_list]
    return np.array(vals, dtype=np.float64).reshape((3, 3))


class CameraLensModel(BaseModel):
    """
    Brown-Conrady camera lens intrinsic and distortion model.
    fx, fy: focal length in pixels
    cx, cy: principal point in pixels
    k1, k2, k3: radial distortion coefficients
    p1, p2: tangential distortion coefficients
    provenance: calibration source ('measured_checkerboard', 'unverified_manual', 'calibrated_exif')
    """
    fx: float = 1000.0
    fy: float = 1000.0
    cx: float = 960.0
    cy: float = 540.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    provenance: str = "unverified_manual"

    def to_cv_matrix_and_dist(self) -> Tuple[np.ndarray, np.ndarray]:
        K = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        dist = np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=np.float64)
        return K, dist


class RollingShutterParams(BaseModel):
    """
    CMOS rolling shutter readout parameter.
    readout_time_s: Optional total sensor readout duration in seconds.
    velocity_xy: Optional image-plane motion velocity in pixels per second.
    scan_direction: Sensor line scan direction.
    """
    readout_time_s: Optional[float] = None
    scan_direction: str = "top_to_bottom"
    velocity_xy: Optional[Tuple[float, float]] = None


class TransformEntry(BaseModel):
    """
    Per-frame transformation record.
    Stores the 3x3 homography matrix in exact IEEE-754 64-bit hex strings.
    """
    frame_index: int
    matrix_hex: List[str] = Field(..., description="9 IEEE-754 64-bit hex strings for 3x3 matrix")
    inliers_ratio: float = 1.0
    residual_rms: float = 0.0
    is_reliable: bool = True
    fallback_applied: bool = False
    fallback_reason: Optional[str] = None
    source_pts_s: Optional[float] = None
    timing_status: str = "PTS_UNAVAILABLE"
    segment_id: int = 0
    segment_start_reason: Optional[str] = None
    motion_source: Optional[str] = None
    phase_response: Optional[float] = None

    def get_matrix(self) -> np.ndarray:
        return hex_list_to_matrix(self.matrix_hex)

    @classmethod
    def from_matrix(
        cls,
        frame_index: int,
        mat: np.ndarray,
        inliers_ratio: float = 1.0,
        residual_rms: float = 0.0,
        is_reliable: bool = True,
        fallback_applied: bool = False,
        fallback_reason: Optional[str] = None,
        source_pts_s: Optional[float] = None,
        timing_status: str = "PTS_UNAVAILABLE",
        segment_id: int = 0,
        segment_start_reason: Optional[str] = None,
        motion_source: Optional[str] = None,
        phase_response: Optional[float] = None,
    ) -> "TransformEntry":
        return cls(
            frame_index=frame_index,
            matrix_hex=matrix_to_hex_list(mat),
            inliers_ratio=float(inliers_ratio),
            residual_rms=float(residual_rms),
            is_reliable=is_reliable,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            source_pts_s=source_pts_s,
            timing_status=timing_status,
            segment_id=segment_id,
            segment_start_reason=segment_start_reason,
            motion_source=motion_source,
            phase_response=phase_response,
        )


class TransformTable(BaseModel):
    """
    Complete sequence transform table.
    Ensures mathematical transparency, reproducible D0 replaying, and forensic auditing.
    """
    version: str = "M4-TRANSFORM-v1"
    width: int
    height: int
    coordinate_system: str = "normalized_center"  # [-1, 1] or pixel
    lens_model: Optional[CameraLensModel] = None
    rolling_shutter: Optional[RollingShutterParams] = None
    transforms: List[TransformEntry] = Field(default_factory=list)

