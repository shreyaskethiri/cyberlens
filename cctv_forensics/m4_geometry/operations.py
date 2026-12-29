"""
M4 Operations registered in M3 Recipe Engine.
Defines:
- M4ComposeWarpOperation (D0 replay of single-pass geometric backward mapping)
- M4StabilizeEstimateOperation (D1 feature motion estimation)
- M4DeinterlaceEvidentiaryOperation (D0 field separation)
- M4DeinterlaceInterpolatedOperation (D0 spatial interpolation labeled 'interpolated', Advisory)
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.operations.base import BaseOperation
from cctv_forensics.m4_geometry.schemas import (
    TransformTable,
    CameraLensModel,
    RollingShutterParams,
    hex_list_to_matrix
)
from cctv_forensics.m4_geometry.models import compute_backward_mapping_grid
from cctv_forensics.m4_geometry.resampler import single_resample_warp, GLOBAL_RESAMPLE_AUDITOR
from cctv_forensics.m4_geometry.estimator import MotionEstimator
from cctv_forensics.m4_geometry.deinterlace import (
    deinterlace_field_separation,
    deinterlace_spatial_interpolation,
    detect_interlacing,
)


class M4ComposeWarpOperation(BaseOperation):
    """
    D0 Deterministic Geometric Replayer.
    Applies single-pass backward mapping from a precomputed TransformTable.
    """
    @property
    def name(self) -> str:
        return "m4_compose_warp"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Single-Pass Backward Mapping Composition",
            "formula": "x_dest -> H_stab^-1 -> x_undist -> Lens Distortion -> x_dist -> Rolling Shutter -> x_src",
            "rolling_shutter_model": "t(y) = scan_fraction(y) * readout_time_s; p_src = p_dist + velocity_xy * t(y)",
            "interpolation": "Bicubic / Bilinear single-resample",
            "border_policy": "Strict zero constant border (no replication, no border hallucination)"
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        if "transform_table" not in params and "transforms" not in params:
            raise ValueError("m4_compose_warp requires 'transform_table' or 'transforms' in params")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        if not input_frames:
            return []

        raw_table = params.get("transform_table") or params.get("transforms")
        if isinstance(raw_table, dict):
            table = TransformTable.model_validate(raw_table)
        elif isinstance(raw_table, TransformTable):
            table = raw_table
        else:
            raise ValueError("Invalid transform_table format")

        lens = table.lens_model
        lens_has_distortion = lens is not None and any((
            lens.k1, lens.k2, lens.k3, lens.p1, lens.p2
        ))
        if lens is None:
            lens_report = {
                "status": "SKIPPED",
                "reason": "LENS_CALIBRATION_UNAVAILABLE",
            }
        elif not lens_has_distortion:
            lens_report = {
                "status": "SKIPPED",
                "reason": "ZERO_DISTORTION_COEFFICIENTS",
            }
        else:
            lens_report = {
                "status": "APPLIED",
                "provenance": lens.provenance,
            }

        rolling = table.rolling_shutter
        if rolling is None:
            rolling_report = {
                "status": "SKIPPED",
                "reason": "ROLLING_SHUTTER_CALIBRATION_UNAVAILABLE",
            }
        elif rolling.readout_time_s is None or rolling.readout_time_s <= 0:
            rolling_report = {
                "status": "SKIPPED",
                "reason": "READOUT_TIME_UNAVAILABLE",
            }
        elif rolling.velocity_xy is None:
            rolling_report = {
                "status": "SKIPPED",
                "reason": "MOTION_VELOCITY_UNAVAILABLE",
            }
        elif not any(rolling.velocity_xy):
            rolling_report = {
                "status": "SKIPPED",
                "reason": "ZERO_READOUT_MOTION",
            }
        else:
            rolling_report = {
                "status": "APPLIED",
                "readout_time_s": rolling.readout_time_s,
                "velocity_xy": list(rolling.velocity_xy),
                "scan_direction": rolling.scan_direction,
            }
        params["_geometry_correction_report"] = {
            "lens_distortion": lens_report,
            "rolling_shutter": rolling_report,
        }

        h, w = input_frames[0].shape[:2]
        output_frames = []

        transforms_by_idx = {t.frame_index: t for t in table.transforms}

        for i, frame in enumerate(input_frames):
            entry = transforms_by_idx.get(i)
            if entry is not None:
                H = entry.get_matrix()
            else:
                H = np.eye(3, dtype=np.float64)

            map_x, map_y = compute_backward_mapping_grid(
                width=w,
                height=h,
                h_stab_matrix=H,
                lens_model=table.lens_model,
                rs_params=table.rolling_shutter,
                rs_velocity_xy=(
                    table.rolling_shutter.velocity_xy
                    if table.rolling_shutter else None
                ),
            )

            warped, validity_mask = single_resample_warp(frame, map_x, map_y)
            output_frames.append(warped)

        return output_frames


class M4StabilizeEstimateOperation(BaseOperation):
    """
    D1 Feature-Based Motion Estimator.
    Computes per-frame homography transforms while masking OSD and moving objects.
    """
    @property
    def name(self) -> str:
        return "m4_stabilize_estimate"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D1

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "ORB + RANSAC + ECC refinement with phase-correlation fallback and scene segmentation",
            "determinism": "D1: Fixed RNG seed and single-threaded execution",
            "unreliable_fallback": "Identity matrix for low-texture, duplicate-PTS, or failed estimates",
            "timing": "Optional frame_pts_s classifies duplicates and gaps; gaps start a new segment",
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        pass

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        if not input_frames:
            return []

        active_seed = seed if seed is not None else params.get("seed", 42)
        estimator = MotionEstimator(seed=active_seed)

        osd_mask = params.get("osd_mask")
        moving_masks = params.get("moving_object_masks")

        table = estimator.estimate_transforms(
            frames=input_frames,
            ref_frame_index=params.get("ref_frame_index", 0),
            osd_mask=osd_mask,
            moving_object_masks=moving_masks,
            subject_masks=params.get("subject_masks"),
            frame_pts_s=params.get("frame_pts_s"),
            expected_frame_interval_s=params.get("expected_frame_interval_s"),
            pts_gap_factor=params.get("pts_gap_factor", 1.5),
        )
        params["_estimated_transform_table"] = table.model_dump()
        return input_frames


class M4DeinterlaceEvidentiaryOperation(BaseOperation):
    """
    D0 Field Separation Deinterlacing.
    Forensic Evidentiary default with zero spatial interpolation.
    """
    @property
    def name(self) -> str:
        return "m4_deinterlace_evidentiary"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Temporal Field Separation (2x Rate, H/2 height)",
            "interpolation": "None (0 interpolated pixels)",
            "integrity": "100% authentic raw sensor scanlines"
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        pass

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        top_first = params.get("top_field_first", True)
        output_fields = deinterlace_field_separation(input_frames, top_field_first=top_first)
        params["_deinterlace_metadata"] = {
            "method": "field_separation",
            "label": "captured_scanlines_only",
            "tier": "EVIDENTIARY",
            "synthetic_pixel_count": 0,
            "captured_scanline_count": sum(frame.shape[0] for frame in input_frames),
            "top_field_first": bool(top_first),
        }
        return output_fields


class M4DetectInterlacingOperation(BaseOperation):
    """D0 comb-metric detector that annotates input frames without modifying pixels."""

    @property
    def name(self) -> str:
        return "m4_detect_interlacing"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Field-parity comb energy ratio",
            "formula": "mean(|even_y - odd_y|) / mean(within-field vertical difference)",
            "threshold_parameter": "comb_threshold",
            "output": "Per-frame is_interlaced classification and metric; pixels unchanged",
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        threshold = params.get("comb_threshold", 1.5)
        if not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("comb_threshold must be finite and positive")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None,
    ) -> List[np.ndarray]:
        threshold = params.get("comb_threshold", 1.5)
        params["_interlacing_metadata"] = {
            "method": "field_parity_comb_energy_ratio",
            "threshold": float(threshold),
            "frames": [detect_interlacing(frame, threshold) for frame in input_frames],
        }
        return input_frames


class M4DeinterlaceInterpolatedOperation(BaseOperation):
    """
    D0 Spatial Linear Deinterlacing.
    Generates synthetic scanline pixels. Labeled 'interpolated' and tagged Advisory tier.
    """
    @property
    def name(self) -> str:
        return "m4_deinterlace_interpolated"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.LEAD

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Linear Scanline Spatial Interpolation",
            "interpolation": "I(x, y) = 0.5 * (I(x, y-1) + I(x, y+1))",
            "tier": "LEAD",
            "label": "interpolated"
        }


    def validate_params(self, params: Dict[str, Any]) -> None:
        pass

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        top_first = params.get("top_field_first", True)
        out_frames, metadata = deinterlace_spatial_interpolation(input_frames, top_field_first=top_first)
        params["_deinterlace_metadata"] = metadata
        return out_frames
