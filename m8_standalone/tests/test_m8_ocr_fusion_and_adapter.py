from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from m8_standalone.core.types import M8AnalysisConfig
from m8_standalone.detection.detector import M8PlateDetector
from m8_standalone.fusion.multiframe_plate import fuse_aligned_plate_crops
from m8_standalone.integration import M8PlateInput, M8RecognitionConfig, M8StandaloneAdapter
from m8_standalone.metrics.evaluator import evaluate_alpr_predictions
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite, _decode_native_ctc, aggregate_multiframe_ocr
from m8_standalone.restoration.plate_restorer import restore_plate_crop_branches
from m8_standalone.video.io import decode_single_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
DARK_DEMO = REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_source.mp4"


def test_synthetic_native_ctc_retains_non_latin_model_tokens_without_guessing():
    vocab = ["<blank>", "京", "A", "1"]
    assert _decode_native_ctc([1, 1, 0, 2, 2, 3], vocab) == "京A1"
    with pytest.raises(ValueError, match="vocabulary"):
        _decode_native_ctc([4], vocab)


def _make_plate_crop(text: str = "TN09AB1234", w: int = 260, h: int = 64) -> np.ndarray:
    img = np.full((h, w, 3), 236, dtype=np.uint8)
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (30, 30, 30), 2)
    cv2.putText(img, text, (16, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (20, 20, 20), 3, cv2.LINE_AA)
    return img


@pytest.mark.parametrize(
    ("engine_id", "runtime"),
    [
        ("ppocr_v4_rec", "onnxruntime"),
        ("ppocr_v4_rec", "openvino"),
        ("parseq_tiny", "pytorch"),
        ("parseq_base", "pytorch"),
        ("tesseract_classic", "cpu"),
    ],
)
def test_multi_engine_ocr_reads_exact_and_exposes_probs(engine_id: str, runtime: str) -> None:
    crop = _make_plate_crop("TN09AB1234")
    suite = M8OcrEngineSuite()
    rec = suite.run_single_engine(crop, engine_id, runtime=runtime)
    if engine_id == "tesseract_classic" and not rec.available:
        pytest.skip("Tesseract not installed")
    assert rec.available is True
    assert rec.unconstrained_text in ("TN09AB1234", "TNO9AB1234")
    if engine_id in ("ppocr_v4_rec", "parseq_base"):
        assert rec.unconstrained_text == "TN09AB1234"
    from m8_standalone.recognition.grammar import solve_plate_hypotheses
    gram = solve_plate_hypotheses(rec.per_char, enable_grammar=True)
    assert gram["hypotheses"][0].text == "TN09AB1234"
    assert len(rec.per_char) == 10
    for c in rec.per_char:
        assert 0.0 <= c.raw_prob <= 1.0
        assert c.margin >= 0.0
        assert len(c.alternatives) >= 1


@pytest.mark.parametrize(
    ("detector_id", "runtime"),
    [
        ("yolov9_t384_plate", "onnxruntime"),
        ("yolov9_t384_plate", "openvino"),
        ("yolov9_s608_plate", "onnxruntime"),
        ("plate_rtdetr", "onnxruntime"),
    ],
)
def test_real_plate_detectors_on_vehicle_frame(detector_id: str, runtime: str) -> None:
    if not DARK_DEMO.is_file():
        pytest.skip("Dark demo vehicle video missing")
    frame_dark, _, _ = decode_single_frame(DARK_DEMO, 5)
    # Brighten slightly for base detector test to confirm non-empty car plate scene works across runtimes
    bright = np.clip(frame_dark.astype(np.float32) * 3.8 + 15.0, 0, 255).astype(np.uint8)
    det = M8PlateDetector()
    cfg = M8AnalysisConfig(detector_id=detector_id, detector_runtime=runtime, detector_conf=0.20, use_m7_vehicle_proposals=False)
    recs, tel = det.detect_plates_in_frame(bright, cfg, frame_index=5)
    assert tel["sha256"]
    assert isinstance(recs, list)
    if detector_id == "yolov9_t384_plate":
        assert len(recs) >= 1
        assert recs[0].detector_id == detector_id


def test_multiframe_alignment_outlier_rejection_and_seq_fusion() -> None:
    base = _make_plate_crop("22BH4567CD")
    crops = []
    for dx in (0.0, 1.5, -1.2):
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.5]], dtype=np.float32)
        crops.append(cv2.warpAffine(base, M, (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REPLICATE))
    # Inject severely occluded/corrupted frame 3 -> MUST be rejected!
    occluded = np.full_like(base, 15)
    crops.append(occluded)

    fused = fuse_aligned_plate_crops(crops, reference_index=0, frame_indices=[10, 11, 12, 13], alignment_method="ecc_euclidean", scale_up=2)
    assert fused["applied"] is True
    assert fused["accepted_count"] == 3
    assert fused["rejected_count"] == 1
    assert fused["contributors"][3]["accepted"] is False
    assert fused["contributors"][3]["rejection_reason"] is not None

    suite = M8OcrEngineSuite()
    reads = [(suite.run_single_engine(c, "ppocr_v4_rec", runtime="onnxruntime"), 0.9) for c in crops[:3]]
    seq = aggregate_multiframe_ocr(reads)
    assert seq is not None
    assert seq.unconstrained_text == "22BH4567CD"


def test_restoration_lead_propagation_and_adapter_contract() -> None:
    dark_plate = np.clip(_make_plate_crop("MH12AB9876").astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    rest = restore_plate_crop_branches(dark_plate, restoration_mode="compare_all", is_dark=True)
    assert rest["conventional_crop"] is not None
    assert rest["ai_lead_crop"] is not None
    assert any("LEAD_CLASSIFICATION_PROPAGATED" in w for w in rest["warnings"])

    adapter = M8StandaloneAdapter()
    caps = adapter.get_capabilities()
    assert caps["pii_owner_lookup_enabled"] is False
    res = adapter.recognize_plate_crop(M8PlateInput(crop_bgr=_make_plate_crop("KA09Z4812")), M8RecognitionConfig(restoration_mode="conventional", use_dual_ocr=True))
    assert len(res.observations) == 1
    assert res.observations[0].candidates[0].text == "KA09Z4812"
    assert res.observations[0].classification["human_confirmation_required"] is True


def test_alpr_metrics_evaluator_exact() -> None:
    preds = [{"top_text": "KA09Z4812", "candidates": [{"text": "KA09Z4812"}], "calibrated_confidence": 0.92, "bbox_xyxy": [10, 10, 100, 40]}]
    gts = [{"plate_text": "KA09Z4812", "bbox_xyxy": [10, 10, 100, 40]}]
    m = evaluate_alpr_predictions(preds, gts)
    assert m["sequence_exact_accuracy"] == pytest.approx(1.0)
    assert m["character_error_rate"] == pytest.approx(0.0)
    assert m["top_n_recall"] == pytest.approx(1.0)
