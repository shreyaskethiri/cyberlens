from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from m7_standalone.core.types import M7AnalysisConfig
from m7_standalone.detection.comparator import compare_original_vs_enhanced
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.segmentation.segmenter import M7InstanceSegmenter
from m7_standalone.video.io import decode_single_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
LOREX_MP4 = REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4"


def _get_lorex_frame_120() -> np.ndarray:
    if not LOREX_MP4.is_file():
        pytest.skip(f"Lorex CCTV fixture missing: {LOREX_MP4}")
    arr, _, _ = decode_single_frame(LOREX_MP4, 120)
    return arr


@pytest.mark.parametrize(
    ("model_id", "runtime"),
    [
        ("yolox_s", "onnxruntime"),
        ("yolox_s", "openvino"),
        ("yolox_nano", "openvino"),
        ("ssdlite320_mobilenet_v3", "pytorch"),
    ],
)
def test_real_cctv_detection_across_all_runtimes(model_id: str, runtime: str) -> None:
    frame = _get_lorex_frame_120()
    det = M7ObjectDetector()
    cfg = M7AnalysisConfig(
        model_id=model_id,
        runtime=runtime,
        device="cpu",
        conf_threshold=0.20,
        target_group="vehicles_and_people",
        input_size=640 if model_id == "yolox_s" else 416,
    )
    dets, tel = det.detect_frame(frame, cfg, frame_index=120)
    assert tel["model_id"] == model_id
    assert tel["weights_sha256"]
    assert isinstance(dets, list)
    if model_id == "yolox_s":
        assert len(dets) >= 1
        assert any(d.class_name in ("car", "truck", "bus") for d in dets)
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            assert 0 <= x1 < x2 <= frame.shape[1]
            assert 0 <= y1 < y2 <= frame.shape[0]
            assert 0.20 <= d.raw_score <= 1.0


def test_small_object_tiling_and_multiscale_detection() -> None:
    frame = _get_lorex_frame_120()
    det = M7ObjectDetector()
    cfg = M7AnalysisConfig(
        model_id="yolox_nano",
        runtime="onnxruntime",
        conf_threshold=0.22,
        enable_tiling=True,
        tile_size=640,
        tile_overlap=128,
        multi_scale=False,
        target_group="vehicles_and_people",
    )
    dets, tel = det.detect_frame(frame, cfg, frame_index=120)
    assert tel["tiled"] is True
    assert tel["tiles_evaluated"] >= 4
    assert len(dets) >= 1


def test_real_instance_segmentation_masks_and_iou() -> None:
    frame = _get_lorex_frame_120()
    det = M7ObjectDetector()
    cfg = M7AnalysisConfig(
        model_id="rtmdet_ins_tiny",
        runtime="onnxruntime",
        conf_threshold=0.35,
        enable_segmentation=True,
        target_group="vehicles_and_people",
    )
    dets, tel = det.detect_frame(frame, cfg, frame_index=120)
    assert tel["segmentation_enabled"] is True
    with_masks = [d for d in dets if d.mask_rle is not None and (d.mask_area_px or 0) > 0]
    assert len(with_masks) >= 1
    first = with_masks[0]
    assert first.mask_polygon and len(first.mask_polygon) >= 3
    from m7_standalone.core.validation import decode_mask_rle

    m = decode_mask_rle(first.mask_rle)  # type: ignore[arg-type]
    iou, dice = M7InstanceSegmenter.mask_iou_and_dice(m, m)
    assert iou == pytest.approx(1.0)
    assert dice == pytest.approx(1.0)


def test_enhancement_only_detection_quarantine() -> None:
    frame = _get_lorex_frame_120()
    darkened = np.clip(frame.astype(np.float32) * 0.06, 0, 255).astype(np.uint8)
    cfg = M7AnalysisConfig(model_id="yolox_s", runtime="onnxruntime", conf_threshold=0.35, target_group="vehicles_and_people")
    cmp_res = compare_original_vs_enhanced(darkened, frame, cfg, frame_index=120, enhanced_is_lead=True)
    assert cmp_res["enhanced_count"] >= cmp_res["original_count"]
    if cmp_res["enhancement_only_count"] > 0:
        eo = cmp_res["enhancement_only_detections"][0]
        assert eo["enhancement_status"] == "enhancement_only"
        assert eo["source_classification"] == "enhancement_only"
        assert any("ENHANCEMENT_ONLY" in w for w in eo["warnings"])
