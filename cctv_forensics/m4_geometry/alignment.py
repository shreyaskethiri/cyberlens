"""Subject-locked frame alignment API for downstream detail restoration."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from cctv_forensics.m4_geometry.models import compute_backward_mapping_grid
from cctv_forensics.m4_geometry.resampler import single_resample_warp
from cctv_forensics.m4_geometry.schemas import TransformTable


@dataclass(frozen=True)
class SubjectAlignmentResult:
    """Alignment outputs indexed by original frame index; excluded frames are never warped."""

    transform_table: TransformTable
    aligned_frames: Dict[int, np.ndarray]
    accepted_frame_indices: List[int]
    excluded_frame_indices: List[int]
    residual_rms_px: Dict[int, float]


def align_subject_sequence(
    estimator,
    frames: List[np.ndarray],
    subject_masks: List[np.ndarray],
    ref_frame_index: int = 0,
    max_residual_rms: float = 1.0,
    frame_pts_s: Optional[List[float]] = None,
    expected_frame_interval_s: Optional[float] = None,
) -> SubjectAlignmentResult:
    """Estimate transforms from only the supplied subject regions and align accepted frames.

    This API is intended for M6 temporal fusion: masks select the same subject (for
    example a moving vehicle plate), while frames with unreliable estimates, high
    inlier residuals, or a different PTS/scene segment are omitted from ``aligned_frames``.
    """
    if not np.isfinite(max_residual_rms) or max_residual_rms <= 0:
        raise ValueError("max_residual_rms must be finite and positive")
    if not frames:
        raise ValueError("frames must contain at least one frame")
    if len(subject_masks) != len(frames):
        raise ValueError("subject_masks must contain one mask per frame")

    table = estimator.estimate_transforms(
        frames=frames,
        ref_frame_index=ref_frame_index,
        subject_masks=subject_masks,
        frame_pts_s=frame_pts_s,
        expected_frame_interval_s=expected_frame_interval_s,
    )
    reference_index = min(max(0, ref_frame_index), len(frames) - 1)
    reference_segment = table.transforms[reference_index].segment_id
    accepted: List[int] = []
    excluded: List[int] = []
    aligned: Dict[int, np.ndarray] = {}
    residuals: Dict[int, float] = {}

    for index, entry in enumerate(table.transforms):
        residual = float(entry.residual_rms)
        residuals[index] = residual
        if (
            not entry.is_reliable
            or not np.isfinite(residual)
            or residual > max_residual_rms
            or entry.segment_id != reference_segment
        ):
            excluded.append(index)
            continue

        height, width = frames[index].shape[:2]
        map_x, map_y = compute_backward_mapping_grid(
            width=width,
            height=height,
            h_stab_matrix=entry.get_matrix(),
        )
        aligned_frame, _validity_mask = single_resample_warp(frames[index], map_x, map_y)
        aligned[index] = aligned_frame
        accepted.append(index)

    return SubjectAlignmentResult(
        transform_table=table,
        aligned_frames=aligned,
        accepted_frame_indices=accepted,
        excluded_frame_indices=excluded,
        residual_rms_px=residuals,
    )
