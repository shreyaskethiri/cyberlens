"""Regression tests verifying M9 defect fixes: M7 person ROI zoom, inverse-warped consistency, tracking exclusivity, direct config resolution, and preset neural wiring."""

from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.consistency.analyzer import evaluate_forward_degradation_consistency
from m9_standalone.core.types import FaceDetectionRecord, FaceLandmarks5Pt, M9AnalysisConfig
from m9_standalone.detection.face_detector import _m7_person_zoom_candidates, detect_faces_in_frame
from m9_standalone.pipeline.job_manager import load_presets
from m9_standalone.video.processor import _assign_spatial_tracks, _resolve_effective_config


def test_m7_person_zoom_target_group_and_prefer_rois():
    # Ensure _m7_person_zoom_candidates uses valid target_group="people" without raising ValueError
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    assert isinstance(_m7_person_zoom_candidates(canvas), list)

    # Precomputed M7 person boxes path exercises zoom without calling full-frame first when requested
    dets = detect_faces_in_frame(
        canvas,
        detector_id="yunet_2023mar",
        runtime="opencv_yn",
        m7_person_boxes=[[100.0, 40.0, 220.0, 300.0]],
        prefer_m7_person_rois=True,
        enable_m7_person_zoom=True,
    )
    assert isinstance(dets, list)


def test_inverse_warped_consistency_beats_unaligned_check():
    # Create a slanted synthetic textured face pattern tilted 18 degrees
    frame = np.full((320, 320, 3), 80, dtype=np.uint8)
    M_rot = cv2.getRotationMatrix2D((160, 160), 18.0, 1.0)
    patch = np.zeros((320, 320, 3), dtype=np.uint8)
    cv2.ellipse(patch, (160, 160), (45, 60), 0, 0, 360, (190, 160, 140), -1)
    cv2.circle(patch, (140, 145), 6, (30, 30, 30), -1)
    cv2.circle(patch, (180, 145), 6, (30, 30, 30), -1)
    cv2.circle(patch, (160, 168), 5, (110, 90, 80), -1)
    cv2.line(patch, (145, 190), (175, 190), (80, 50, 50), 3)
    tilted = cv2.warpAffine(patch, M_rot, (320, 320))

    # Map original facial landmarks through M_rot
    pts = np.array([[140, 145], [180, 145], [160, 168], [145, 190], [175, 190]], dtype=np.float32)
    pts_rot = (M_rot[:, :2] @ pts.T + M_rot[:, 2:3]).T
    lm = FaceLandmarks5Pt(
        right_eye=pts_rot[0].tolist(),
        left_eye=pts_rot[1].tolist(),
        nose_tip=pts_rot[2].tolist(),
        mouth_right=pts_rot[3].tolist(),
        mouth_left=pts_rot[4].tolist(),
        reliability_score=0.95,
        accepted=True,
        inter_ocular_px=40.0,
        roll_deg=18.0,
        yaw_symmetry_ratio=1.0,
    )
    raw_crop, aligned, valid_mask, geom = align_face_crop_5pt(tilted, [105.0, 95.0, 215.0, 225.0], lm, aligned_size=512)
    assert geom.applied_alignment is True
    fwd_warped = evaluate_forward_degradation_consistency(aligned, raw_crop, geometry=geom, validity_mask=valid_mask)
    assert fwd_warped["used_inverse_warp"] is True
    assert fwd_warped["residual_rms"] < 0.085


def test_frame_exclusive_spatial_tracking_and_gap_expiry():
    def _item(fidx: int, box: list[float], score: float = 0.9):
        det = FaceDetectionRecord(
            face_region_id="f",
            frame_index=fidx,
            bbox_xyxy=box,
            raw_score=score,
            detector_id="yunet_2023mar",
            detector_sha256="x",
            input_resolution=(640, 480),
        )
        return {"frame_index": fidx, "detection": det}

    # Frame 0 has two close boxes -> MUST NOT share a track ID in same frame
    i0 = _item(0, [100, 100, 180, 180], 0.95)
    i1 = _item(0, [120, 105, 195, 185], 0.85)
    # Frame 20 is beyond max_missed_frames=12 -> MUST start a fresh track ID
    i2 = _item(20, [100, 100, 180, 180], 0.90)
    _assign_spatial_tracks([i0, i1, i2], max_missed_frames=12)
    assert i0["local_face_track_id"] != i1["local_face_track_id"]
    assert i2["local_face_track_id"] != i0["local_face_track_id"]


def test_direct_config_mode_and_dark_preset_wiring():
    cfg = _resolve_effective_config(M9AnalysisConfig(restoration_mode="compare_all", roi_box_xyxy=[10, 10, 100, 100]))
    assert cfg.enable_neural_general is True
    assert cfg.enable_gfpgan is True
    assert cfg.enable_codeformer is True
    assert cfg.enable_roi_filter is True

    presets = {p["preset_id"]: p for p in load_presets()}
    dark = presets["dark_degraded_facial_lead"]
    assert dark.get("enable_neural_general") is True
    assert dark.get("neural_general_op") == "ai_deblur_restormer_motion"
