from __future__ import annotations

import numpy as np
import pytest

from m7_standalone.core.types import CountingLineConfig, DetectionRecord, RegionConfig
from m7_standalone.frame_selection.selector import measure_object_crop_quality, select_best_frames_for_tracks
from m7_standalone.metrics.evaluator import evaluate_detection_predictions, evaluate_tracking_predictions
from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer
from m7_standalone.regions.events import analyze_track_events
from m7_standalone.tracking.tracker import MultiObjectTracker


def _det(fid: int, box: list[float], score: float = 0.85, cls: str = "car", cid: int = 2) -> DetectionRecord:
    return DetectionRecord(
        detection_id=f"det_f{fid}_{int(box[0])}",
        frame_index=fid,
        pts_us=fid * 40000,
        class_id=cid,
        class_name=cls,
        bbox_xyxy=box,
        raw_score=score,
        model_id="test_det",
        model_sha256="0" * 64,
        inference_resolution=(640, 480),
        coordinate_space="original_source_pixels",
    )


@pytest.mark.parametrize("tracker_type", ["bytetrack", "botsort"])
def test_tracker_predicted_separation_occlusion_relink_and_scene_cut(tracker_type: str) -> None:
    tracker = MultiObjectTracker(tracker_type=tracker_type, high_thresh=0.4, low_thresh=0.1, max_lost=5, iou_thresh=0.25, relink_enabled=True)
    frames = {}
    for fi in range(10):
        img = np.zeros((300, 500, 3), dtype=np.uint8)
        x = 40 + fi * 22
        img[80:160, x : x + 70] = (180, 200, 210)
        frames[fi] = img

        scene_id = 0 if fi < 7 else 1  # Hard scene cut at frame 7!
        if fi in (3, 4):
            # Detection drop out during occlusion -> should produce PREDICTED_ONLY step
            dets = []
        else:
            dets = [_det(fi, [float(x), 80.0, float(x + 70), 160.0], score=0.85)]

        obs = tracker.update(dets, img, frame_index=fi, pts_us=fi * 40000, scene_id=scene_id, camera_shift_xy=(0.0, 0.0))
        if fi in (3, 4):
            assert any(o.is_predicted and o.observed_status == "PREDICTED_ONLY" for o in obs)

    tracks = tracker.finalize_tracks()
    # Scene cut at frame 7 MUST create separate local track IDs across scenes
    assert len(tracks) >= 2
    assert any(0 in t.scene_ids for t in tracks)
    assert any(1 in t.scene_ids for t in tracks)
    for t in tracks:
        assert not (0 in t.scene_ids and 1 in t.scene_ids), "Tracks must never bridge across scene cuts!"

    select_best_frames_for_tracks(tracks, frames, top_k=3, encode_thumbnails_b64=True)
    assert tracks[0].best_frames
    assert tracks[0].best_frames[0].crop_b64 is not None


@pytest.mark.parametrize("method", ["frame_diff", "mog2", "knn"])
def test_classical_motion_and_flow_never_fabricated_as_semantic_classes(method: str) -> None:
    analyzer = MotionAndFlowAnalyzer(motion_method=method, flow_method="farneback" if method == "frame_diff" else "lucas_kanade", min_area=80)
    prev = np.zeros((200, 320, 3), dtype=np.uint8)
    analyzer.process_frame(prev, 0, 0)
    curr = np.zeros((200, 320, 3), dtype=np.uint8)
    curr[50:110, 120:190] = (240, 240, 240)
    res = analyzer.process_frame(curr, 1, 40000)
    assert len(res["motion_regions"]) >= 1
    for m in res["motion_regions"]:
        assert m.classification == "UNCLASSIFIED_MOTION_REGION"


def test_roi_events_and_line_crossing_ab_ba() -> None:
    tracker = MultiObjectTracker(tracker_type="bytetrack")
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    for fi in range(9):
        x = 50 + fi * 30
        tracker.update([_det(fi, [float(x), 100.0, float(x + 80), 160.0])], img, frame_index=fi, pts_us=fi * 40000)
    tracks = tracker.finalize_tracks()
    zones = [RegionConfig(region_id="z1", name="EntryZone", shape="polygon", zone_type="analytics", points=[[120, 50], [260, 50], [260, 220], [120, 220]])]
    lines = [CountingLineConfig(line_id="l1", name="Gate", p1=(180, 40), p2=(180, 240))]
    ev_res = analyze_track_events(tracks, zones, lines)
    types = [e.event_type for e in ev_res["events"]]
    assert "ENTER" in types
    assert "EXIT" in types
    assert any(t in types for t in ("LINE_CROSS_AB", "LINE_CROSS_BA"))


def test_best_frame_quality_ranks_sharp_above_blurry() -> None:
    sharp = np.full((100, 100, 3), 40, dtype=np.uint8)
    for r in range(0, 100, 6):
        sharp[r : r + 3, :] = 215
    import cv2
    blurry = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    q_sharp = measure_object_crop_quality(sharp, [10, 10, 90, 90], detection_score=0.8)
    q_blur = measure_object_crop_quality(blurry, [10, 10, 90, 90], detection_score=0.8)
    assert q_sharp.laplacian_sharpness > q_blur.laplacian_sharpness
    assert q_sharp.composite_rank_score > q_blur.composite_rank_score


def test_metrics_evaluator_exact_calculations() -> None:
    preds = [
        {"frame_index": 0, "class_name": "car", "raw_score": 0.9, "bbox_xyxy": [10, 10, 50, 50], "track_id": 1},
        {"frame_index": 1, "class_name": "car", "raw_score": 0.85, "bbox_xyxy": [15, 10, 55, 50], "track_id": 1},
    ]
    gts = [
        {"frame_index": 0, "class_name": "car", "bbox_xyxy": [10, 10, 50, 50], "track_id": 10},
        {"frame_index": 1, "class_name": "car", "bbox_xyxy": [15, 10, 55, 50], "track_id": 10},
    ]
    det_m = evaluate_detection_predictions(preds, gts, iou_threshold=0.5)
    assert det_m["map"] == pytest.approx(1.0)
    assert det_m["precision"] == pytest.approx(1.0)
    assert det_m["recall"] == pytest.approx(1.0)

    trk_m = evaluate_tracking_predictions(preds, gts, iou_threshold=0.5)
    assert trk_m["mota"] == pytest.approx(1.0)
    assert trk_m["idf1"] == pytest.approx(1.0)
    assert trk_m["id_switches"] == 0
