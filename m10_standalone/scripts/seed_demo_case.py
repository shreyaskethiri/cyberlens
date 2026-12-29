"""Seed a non-destructive multi-camera M10 demonstration case for standalone & browser review."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("LOCALAPPDATA", tempfile.gettempdir())

from m10_standalone.core.types import CameraTopologyEdge, ClockOffsetConfig
from m10_standalone.pipeline.runner import M10PipelineRunner
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.tests.test_m10_standalone import _build_precomputed_m7_dict, _make_synthetic_camera_video


def main() -> None:
    ws = Path("./m10_standalone/workspace")
    demo_media_dir = ws / "demo_media"
    demo_media_dir.mkdir(parents=True, exist_ok=True)
    vid1 = demo_media_dir / "cam_north_25fps.mp4"
    vid2 = demo_media_dir / "cam_south_15fps_cool.mp4"

    v_red = {"id": "red_sedan", "class_name": "car", "start_x": 60, "end_x": 380, "cy": 120, "w": 124, "h": 76, "body_bgr": (35, 35, 200), "stripe_bgr": (240, 240, 240), "label": "KL07"}
    v_blue = {"id": "blue_suv", "class_name": "truck", "start_x": 400, "end_x": 90, "cy": 210, "w": 150, "h": 92, "body_bgr": (200, 120, 25), "stripe_bgr": (20, 20, 20), "label": "MH12"}

    gt1 = _make_synthetic_camera_video(vid1, 25.0, 20, 480, 300, [v_red, v_blue], lighting_gain=1.0, blue_tint=0.0)
    gt2 = _make_synthetic_camera_video(vid2, 15.0, 18, 480, 300, [v_red, v_blue], lighting_gain=0.72, blue_tint=18.0)

    store = M10CaseStore(ws / "m10_cases.db")
    runner = M10PipelineRunner(store=store, workspace_dir=ws)
    cid = "demo_corridor_01"
    if not store.get_case(cid):
        store.create_case("Corridor Investigation Demo (Controlled Fixture)", description="2-camera variable-FPS controlled M10 prototype demo", case_id=cid)
    store.add_camera(cid, "Cam 01 · North Gate (25fps)", camera_id="cam_north", location_label="Entry Gate")
    store.add_camera(cid, "Cam 02 · South Exit (15fps, Cool Shift)", camera_id="cam_south", location_label="Exit Plaza", clock_config=ClockOffsetConfig(mode="manual_offset", offset_seconds=-5.0))
    rec1 = store.add_recording(cid, "cam_north", vid1, recording_id="rec_demo_north", recording_start_iso="2026-12-05T10:00:00Z")
    rec2 = store.add_recording(cid, "cam_south", vid2, recording_id="rec_demo_south", recording_start_iso="2026-12-05T10:00:15Z")
    store.upsert_topology_edge(CameraTopologyEdge(edge_id="edge_ns", case_id=cid, from_camera_id="cam_north", to_camera_id="cam_south", min_travel_seconds=4.0, max_travel_seconds=20.0))

    m7_map = {
        rec1.recording_id: _build_precomputed_m7_dict(gt1, [v_red, v_blue], include_person=True),
        rec2.recording_id: _build_precomputed_m7_dict(gt2, [v_red, v_blue], include_person=False),
    }
    res = runner.run_full_pipeline(cid, profile="balanced", precomputed_m7_by_recording=m7_map, force_recompute=True)
    cands = store.list_candidates(cid)
    if cands:
        store.submit_review(cid, cands[0].candidate_id, "ASSOCIATION_ACCEPTED", reviewer_id="investigator", note="Demo accepted vehicle pair with compatible 10s transit.")
    print(f"Seeded {cid}: {res['track_count']} tracks, {res['candidate_count']} candidates")


if __name__ == "__main__":
    main()
