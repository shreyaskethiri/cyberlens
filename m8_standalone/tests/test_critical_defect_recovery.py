"""Synthetic regressions for M7 association and native-script evidence handling."""

from types import SimpleNamespace

import numpy as np
import pytest

from m8_standalone.integration.vehicle_handoff import tracked_vehicle_boxes_by_frame
from m8_standalone.core.types import CharProbabilityInfo, EngineReadRecord, M8AnalysisConfig, PlateDetectionRecord
from m8_standalone.detection.detector import M8PlateDetector
from m8_standalone.integration.adapter import M8PlateInput, M8StandaloneAdapter
from m8_standalone.recognition.native_script import inspect_native_plate_text
from m8_standalone.video.processor import evaluate_plate_candidates


def test_synthetic_m7_links_use_observed_detection_ids_only():
    def detection(name, frame, klass="car"):
        return SimpleNamespace(detection_id=name, frame_index=frame, class_name=klass,
                               bbox_xyxy=[10.0, 10.0, 100.0, 80.0])

    def obs(name, frame, predicted=False):
        return SimpleNamespace(detection_id=name, frame_index=frame, is_predicted=predicted)

    m7 = SimpleNamespace(
        detections=[detection("d1", 0), detection("d2", 1), detection("d3", 2), detection("p1", 0, "person")],
        tracks=[SimpleNamespace(track_id=7, class_name="car", observations=[obs("d1", 0), obs("d2", 1, True)])],
    )
    result = tracked_vehicle_boxes_by_frame(m7)
    assert [box["track_id"] for frame in sorted(result) for box in result[frame]] == ["track_7", None, None]
    assert all(box["m7_detection_id"] != "p1" for boxes in result.values() for box in boxes)


def test_synthetic_conflicting_m7_track_links_fail_closed():
    detection = SimpleNamespace(detection_id="d1", frame_index=0, class_name="car", bbox_xyxy=[0, 0, 100, 80])
    obs = SimpleNamespace(detection_id="d1", frame_index=0, is_predicted=False)
    tracks = [SimpleNamespace(track_id=i, class_name="car", observations=[obs]) for i in (1, 2)]
    result = tracked_vehicle_boxes_by_frame(SimpleNamespace(detections=[detection], tracks=tracks))
    assert result[0][0]["track_id"] is None


@pytest.mark.parametrize("boxes, expected_id, ambiguous", [
    ([{"track_id": "track_7", "class_name": "car", "bbox_xyxy": [0, 0, 100, 80]}], "track_7", False),
    ([{"track_id": "track_7", "class_name": "car", "bbox_xyxy": [0, 0, 100, 80]},
      {"track_id": "track_8", "class_name": "car", "bbox_xyxy": [10, 0, 110, 80]}], None, True),
    ([{"track_id": "track_7", "class_name": "car", "bbox_xyxy": [100, 0, 180, 80]}], None, False),
    ([], None, False),
])
def test_synthetic_plate_association_requires_unique_same_frame_vehicle(monkeypatch, boxes, expected_id, ambiguous):
    detector = M8PlateDetector()

    def fake_inference(image, *_args):
        if image.shape[1] == 200:
            return np.asarray([[20, 20, 40, 30]], dtype=np.float32), np.asarray([0.9], dtype=np.float32), {"sha256": "synthetic"}
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), {"sha256": "synthetic"}

    monkeypatch.setattr(detector, "_run_model_on_bgr", fake_inference)
    monkeypatch.setattr(detector, "_get_m7_adapter", lambda: pytest.fail("Internal M7 must not run when explicit boxes are supplied"))
    recs, telemetry = detector.detect_plates_in_frame(
        np.zeros((100, 200, 3), dtype=np.uint8), M8AnalysisConfig(), m7_vehicle_boxes=boxes,
    )
    assert len(recs) == 1
    assert telemetry["inference_calls"] == 1 + len(boxes)
    assert telemetry["roi_inference_calls"] == len(boxes)
    assert recs[0].associated_m7_vehicle_track_id == expected_id
    assert any("AMBIGUOUS_M7" in warning for warning in recs[0].warnings) == ambiguous


def test_synthetic_invalid_m7_box_is_rejected(monkeypatch):
    detector = M8PlateDetector()
    monkeypatch.setattr(detector, "_run_model_on_bgr", lambda *_args: (
        np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), {},
    ))
    with pytest.raises(ValueError, match="invalid frame-local"):
        detector.detect_plates_in_frame(
            np.zeros((100, 200, 3), dtype=np.uint8), M8AnalysisConfig(),
            m7_vehicle_boxes=[{"track_id": "track_1", "bbox_xyxy": [0, 0, 500, 80]}],
        )


def test_synthetic_single_frame_adapter_requires_geometry_for_m7_link(monkeypatch):
    adapter = M8StandaloneAdapter()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="same-frame vehicle bounding box"):
        adapter.recognize_frame(M8PlateInput(frame=frame, m7_vehicle_track_id="track_1"))

    seen = {}

    def fake_analysis(*_args, **kwargs):
        seen["boxes"] = kwargs["m7_vehicle_boxes"]
        return {"observations": [], "telemetry": {}}

    monkeypatch.setattr("m8_standalone.integration.adapter.analyze_frame_alpr", fake_analysis)
    adapter.recognize_frame(M8PlateInput(
        frame=frame, m7_vehicle_track_id="track_1", m7_vehicle_bbox_xyxy=[0, 0, 100, 80],
    ))
    assert seen["boxes"] == [{"track_id": "track_1", "class_name": "vehicle", "bbox_xyxy": [0.0, 0.0, 100.0, 80.0]}]


def test_synthetic_detached_crop_does_not_assert_unverified_m7_identity(monkeypatch):
    def inspect_input(items, *_args, **_kwargs):
        assert items[0]["detection"].associated_m7_vehicle_track_id is None
        assert items[0]["detection"].m7_vehicle_bbox_xyxy is None
        raise RuntimeError("unverified claim withheld")

    monkeypatch.setattr("m8_standalone.integration.adapter.evaluate_plate_candidates", inspect_input)
    with pytest.raises(RuntimeError, match="unverified claim withheld"):
        M8StandaloneAdapter().recognize_plate_crop(M8PlateInput(
            crop_bgr=np.zeros((30, 100, 3), dtype=np.uint8),
            m7_vehicle_track_id="track_1", m7_vehicle_bbox_xyxy=[0, 0, 100, 80],
        ))


def test_synthetic_native_chinese_shape_is_only_an_unverified_hint():
    plausible = inspect_native_plate_text("京A12345")
    assert plausible["raw_text"] == "京A12345"
    assert plausible["structural_hint"] == "mainland_7_or_8_character_candidate"
    assert plausible["verification_status"] == "UNVERIFIED_OCR_OUTPUT"
    assert inspect_native_plate_text("京A12?45")["structural_hint"] == "unmatched"
    assert inspect_native_plate_text("TN09AB1234")["has_han"] is False


def test_synthetic_han_output_survives_observation_without_confident_latin_read():
    class FakeSuite:
        def run_single_engine(self, *_args, **_kwargs):
            chars = [CharProbabilityInfo(
                pos=i, char=ch, display_char=ch, raw_prob=0.95,
                calibrated_prob=0.95, top2_char="?", top2_prob=0.01,
                margin=0.94, is_uncertain=False, alternatives=[(ch, 0.95)],
            ) for i, ch in enumerate("KA09AB1234")]
            return EngineReadRecord(
                engine_id="ppocr_v4_rec", model_sha256="synthetic-model",
                unconstrained_text="KA09AB1234", native_text_unverified="京A12345",
                pattern_text="KA09AB1234", raw_score=0.95,
                calibrated_confidence=0.95, per_char=chars,
            )

    crop = np.full((55, 180, 3), 230, dtype=np.uint8)
    det = PlateDetectionRecord(
        plate_det_id="synthetic_plate", frame_index=1, bbox_xyxy=[0, 0, 180, 55],
        raw_score=0.9, detector_id="synthetic", detector_sha256="synthetic",
    )
    obs = evaluate_plate_candidates(
        [{"frame_index": 1, "pts_us": 40000, "frame_bgr": crop, "detection": det}],
        M8AnalysisConfig(restoration_mode="none", enable_multiframe_fusion=False,
                         use_dual_ocr=False, include_tesseract_baseline=False),
        ocr_suite=FakeSuite(),
    )
    assert obs.status != "READ_CONFIDENT_CANDIDATE"
    assert obs.native_script_evidence[0]["raw_text"] == "京A12345"
    assert obs.native_script_evidence[0]["verification_status"] == "UNVERIFIED_OCR_OUTPUT"
    assert obs.uncertainty_summary["native_script_conflict"] is True
    assert obs.provenance["ocr_inference_calls"] == len(obs.route_comparison) + len(obs.engine_comparison["engines"])
    assert "京A12345" in obs.model_dump_json()
