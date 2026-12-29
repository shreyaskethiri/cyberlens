"""M9 Detection, 5-Point Landmark Gating, Similarity Alignment & Inverse Geometry Tests."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.landmarks.validator import validate_5pt_landmarks
from m9_standalone.video.io import decode_single_frame
from m9_standalone.video.samples import ensure_sample_videos


def _get_normal_frame(tmp_path: Path) -> np.ndarray:
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    fr, _, _ = decode_single_frame(samples["cctv_face_normal"], 0)
    return fr


def test_yunet_and_scrfd_multi_runtime_detection(tmp_path: Path):
    fr = _get_normal_frame(tmp_path)
    for rt in ("onnxruntime", "openvino", "opencv_yn"):
        hits = detect_faces_in_frame(fr, detector_id="yunet_2023mar", runtime=rt, score_thresh=0.4)
        assert len(hits) >= 1, f"YuNet failed on runtime {rt}"
        assert hits[0].landmarks is not None and hits[0].landmarks.accepted

    for rt in ("onnxruntime", "openvino"):
        hits = detect_faces_in_frame(fr, detector_id="scrfd_500m_bn", runtime=rt, score_thresh=0.35)
        assert len(hits) >= 1, f"SCRFD failed on runtime {rt}"


def test_roi_zoom_and_manual_box_localization(tmp_path: Path):
    fr = _get_normal_frame(tmp_path)
    roi_hits = detect_faces_in_frame(fr, detector_id="yunet_2023mar", runtime="onnxruntime", roi_xyxy=[240.0, 90.0, 410.0, 270.0])
    assert len(roi_hits) >= 1
    assert roi_hits[0].proposal_source == "manual_roi"

    man_hits = detect_faces_in_frame(fr, detector_id="manual_only", roi_xyxy=[275.0, 125.0, 365.0, 235.0])
    assert len(man_hits) == 1
    assert man_hits[0].detector_id == "manual_only"


def test_landmark_rejection_and_alignment_inverse_roundtrip(tmp_path: Path):
    fr = _get_normal_frame(tmp_path)
    hits = detect_faces_in_frame(fr, detector_id="yunet_2023mar", runtime="onnxruntime")
    det = hits[0]

    raw_crop, aligned, mask, geom = align_face_crop_5pt(fr, det.bbox_xyxy, det.landmarks, aligned_size=512, enable_alignment=True)
    assert aligned.shape == (512, 512, 3)
    assert mask.shape == (512, 512)
    assert geom.applied_alignment is True
    assert geom.alignment_method == "5pt_similarity"
    assert geom.inverse_matrix_2x3 is not None and geom.transform_matrix_2x3 is not None

    # Verify M * M_inv maps eyes accurately back to original coordinates
    M = np.asarray(geom.transform_matrix_2x3, dtype=np.float64)
    Minv = np.asarray(geom.inverse_matrix_2x3, dtype=np.float64)
    re = np.array([det.landmarks.right_eye[0], det.landmarks.right_eye[1], 1.0])
    warped_re = M @ re
    recovered_re = Minv @ np.array([warped_re[0], warped_re[1], 1.0])
    assert np.linalg.norm(recovered_re - re[:2]) < 1.0

    # Implausible inverted mouth/eye coordinates MUST be rejected cleanly and fall back to aspect crop
    bad_lm = validate_5pt_landmarks([300, 220], [340, 220], [320, 140], [305, 130], [335, 130], det.bbox_xyxy)
    assert bad_lm.accepted is False
    assert bad_lm.rejection_reason is not None

    _, bypass, _, geom_b = align_face_crop_5pt(fr, det.bbox_xyxy, bad_lm, aligned_size=512, enable_alignment=True)
    assert bypass.shape == (512, 512, 3)
    assert geom_b.applied_alignment is False
    assert geom_b.alignment_method == "bbox_aspect_crop"
