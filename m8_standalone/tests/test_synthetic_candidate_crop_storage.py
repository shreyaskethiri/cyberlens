"""Synthetic regressions for bounded M8 plate-candidate storage."""

import cv2
import numpy as np
import pytest
from types import SimpleNamespace
from pydantic import ValidationError

from m8_standalone.core.types import M8AnalysisConfig, PlateDetectionRecord
from m8_standalone.core.validation import safe_crop_xyxy
from m8_standalone.video.processor import _candidate_crop_item, _process_peak_memory_mb, evaluate_plate_candidates
from m8_standalone.integration.adapter import M8PlateInput, M8RecognitionConfig, M8StandaloneAdapter
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
from m8_standalone.restoration.plate_restorer import restore_plate_crop_branches
from m8_standalone.tracking.plate_tracker import ShortWindowPlateTracker


def _synthetic_detection():
    return PlateDetectionRecord(
        plate_det_id="synthetic_plate", frame_index=7, pts_us=280000,
        bbox_xyxy=[94.0, 178.0, 226.0, 218.0], raw_score=0.9,
        detector_id="synthetic", detector_sha256="synthetic",
    )


def test_synthetic_candidate_keeps_only_independent_crop():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[178:218, 94:226] = 220
    detection = _synthetic_detection()
    packed = _candidate_crop_item(frame, detection, 7, 280000)
    expected = safe_crop_xyxy(frame, detection.bbox_xyxy, pad_ratio=0.06)
    expected_tight = safe_crop_xyxy(frame, detection.bbox_xyxy, pad_ratio=0.0)
    assert "frame_bgr" not in packed
    assert packed["raw_crop"].nbytes < frame.nbytes // 10
    assert np.array_equal(packed["raw_crop"], expected)
    assert np.array_equal(packed["tight_crop"], expected_tight)
    frame[:] = 0
    assert np.array_equal(packed["raw_crop"], expected)
    assert np.array_equal(packed["tight_crop"], expected_tight)


def test_synthetic_precropped_and_full_frame_evaluations_agree():
    frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    cv2.rectangle(frame, (94, 178), (226, 218), (245, 245, 245), -1)
    cv2.putText(frame, "KA09AB1234", (99, 207), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (15, 15, 15), 2)
    detection = _synthetic_detection()
    cfg = M8AnalysisConfig(
        ocr_engine="tesseract_classic", use_dual_ocr=False,
        include_tesseract_baseline=False, restoration_mode="none",
        enable_multiframe_fusion=False,
    )
    full = evaluate_plate_candidates(
        [{"frame_index": 7, "pts_us": 280000, "frame_bgr": frame, "detection": detection}], cfg
    )
    packed = evaluate_plate_candidates([_candidate_crop_item(frame, detection, 7, 280000)], cfg)
    assert packed.crops_b64["original_crop"] == full.crops_b64["original_crop"]
    assert packed.crops_b64["tight_crop"] == full.crops_b64["tight_crop"]
    assert "tight_crop" in packed.route_comparison
    assert packed.crops_b64["rectified_crop"] == full.crops_b64["rectified_crop"]
    assert packed.quality == full.quality
    assert packed.status == full.status
    assert [c.text for c in packed.candidates] == [c.text for c in full.candidates]
    assert packed.bounding_boxes == full.bounding_boxes

    without_tight = evaluate_plate_candidates(
        [_candidate_crop_item(frame, detection, 7, 280000)],
        cfg.model_copy(update={"use_tight_ocr_route": False}),
    )
    assert "tight_crop" not in without_tight.route_comparison
    assert without_tight.crops_b64["original_crop"] == packed.crops_b64["original_crop"]


def test_synthetic_malformed_tight_crop_is_rejected():
    frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    detection = _synthetic_detection()
    item = _candidate_crop_item(frame, detection, 7, 280000)
    item["tight_crop"] = "not an image"
    with pytest.raises(ValueError, match="tight crop"):
        evaluate_plate_candidates([item], M8AnalysisConfig())


def test_synthetic_unsupported_ocr_never_silently_runs_ppocr():
    crop = np.full((32, 128, 3), 200, dtype=np.uint8)
    with pytest.raises(ValidationError):
        M8RecognitionConfig(ocr_engine="parseq_small")
    with pytest.raises(ValueError, match="Unsupported M8 OCR engine"):
        M8OcrEngineSuite().run_single_engine(crop, "parseq_small")
    assert M8RecognitionConfig(ocr_engine="parseq_tiny").ocr_engine == "parseq_tiny"


def test_synthetic_conservative_restoration_is_not_a_silent_noop():
    crop = np.full((40, 140, 3), 205, dtype=np.uint8)
    cv2.putText(crop, "AB1234", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    result = restore_plate_crop_branches(crop, restoration_mode="conservative")
    assert result["conventional_crop"] is not None
    assert result["ai_lead_crop"] is None
    with pytest.raises(ValueError, match="Unsupported M8 plate restoration mode"):
        restore_plate_crop_branches(crop, restoration_mode="not_a_mode")


def test_synthetic_memory_telemetry_uses_os_high_water_when_available():
    mib = 1024 ** 2
    assert _process_peak_memory_mb(SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=300 * mib, peak_wset=850 * mib))) == 850
    assert _process_peak_memory_mb(SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=300 * mib))) == 300


def test_synthetic_burst_uses_actual_source_frame_indices_and_pts(monkeypatch):
    crop = np.full((24, 80, 3), 160, dtype=np.uint8)

    def check_items(items, *_args, **_kwargs):
        assert [item["frame_index"] for item in items] == [5, 8]
        assert [item["pts_us"] for item in items] == [200000, 320000]
        assert [item["detection"].frame_index for item in items] == [5, 8]
        raise RuntimeError("checked provenance")

    monkeypatch.setattr("m8_standalone.integration.adapter.evaluate_plate_candidates", check_items)
    with pytest.raises(RuntimeError, match="checked provenance"):
        M8StandaloneAdapter().recognize_plate_crop(
            M8PlateInput(burst_frames=[crop, crop], frame_indices=[5, 8], frame_pts_us=[200000, 320000])
        )
    with pytest.raises(ValueError, match="frame_indices must align"):
        M8StandaloneAdapter().recognize_plate_crop(M8PlateInput(burst_frames=[crop, crop], frame_indices=[5]))


def test_synthetic_plate_tracks_never_merge_conflicting_vehicle_ids():
    def detection(frame, box, vehicle_id):
        return PlateDetectionRecord(
            plate_det_id=f"synthetic_{frame}_{vehicle_id}", frame_index=frame,
            bbox_xyxy=box, raw_score=0.9, detector_id="synthetic",
            detector_sha256="synthetic", associated_m7_vehicle_track_id=vehicle_id,
        )

    tracker = ShortWindowPlateTracker()
    first = tracker.update([detection(1, [10, 10, 40, 20], "vehicle_a")], 1)[0][0]
    conflicting = tracker.update([detection(2, [11, 10, 41, 20], "vehicle_b")], 2)[0][0]
    assert conflicting != first
    assert tracker.update([detection(3, [12, 10, 42, 20], "vehicle_a")], 3)[0][0] == first
    far_same_vehicle = tracker.update([detection(4, [200, 200, 230, 210], "vehicle_a")], 4)[0][0]
    assert far_same_vehicle != first

    tracker = ShortWindowPlateTracker()
    unlabeled = tracker.update([detection(1, [10, 10, 40, 20], None)], 1)[0][0]
    assert tracker.update([detection(2, [11, 10, 41, 20], "vehicle_b")], 2)[0][0] == unlabeled
    assert tracker.update([detection(3, [12, 10, 42, 20], "vehicle_a")], 3)[0][0] != unlabeled


def test_synthetic_sampled_plate_track_survives_sparse_observations():
    tracker = ShortWindowPlateTracker(max_gap_frames=20)
    assigned = []
    for frame in (0, 10, 20):
        det = PlateDetectionRecord(
            plate_det_id=f"synthetic_{frame}", frame_index=frame,
            bbox_xyxy=[20.0 + frame / 10, 20, 60.0 + frame / 10, 34],
            raw_score=0.85, detector_id="synthetic", detector_sha256="synthetic",
        )
        assigned.append(tracker.update([det], frame)[0][0])
    assert len(set(assigned)) == 1
