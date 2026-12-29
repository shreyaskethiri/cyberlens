"""Comprehensive verification suite for Standalone M10 (Tests A–J & edge/negative checks)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from m10_standalone.api.app import create_m10_app
from m10_standalone.clock.synchronizer import (
    corrected_time_seconds,
    fit_clock_offset_and_drift,
    iso_to_epoch,
    resolve_frame_at_global_time,
)
from m10_standalone.core.types import (
    CameraTopologyEdge,
    ClockOffsetConfig,
    PlateEvidenceRef,
    SyncAnchorRecord,
)
from m10_standalone.export.exporter import (
    export_candidate_contact_sheet_png,
    export_candidates_csv,
    export_case_json,
)
from m10_standalone.ingestion.plate_adapter import compare_plate_evidence
from m10_standalone.ingestion.track_adapter import quality_from_bgr_crop
from m10_standalone.models.extractor import VehicleReIDExtractor
from m10_standalone.models.registry import get_m10_model_spec
from m10_standalone.pipeline.runner import M10PipelineRunner
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.retrieval.faiss_index import CaseFaissIndexManager
from m10_standalone.timeline.engine import build_cross_camera_timeline, build_route_hypotheses


def _draw_textured_car(
    img: np.ndarray,
    cx: int,
    cy: int,
    w: int,
    h: int,
    body_bgr: Tuple[int, int, int],
    stripe_bgr: Tuple[int, int, int],
    plate_label: str,
) -> List[float]:
    x1, y1 = max(2, cx - w // 2), max(2, cy - h // 2)
    x2, y2 = min(img.shape[1] - 2, cx + w // 2), min(img.shape[0] - 2, cy + h // 2)
    # Main chassis + cabin roof + headlights + windshield + textured bumper
    cv2.rectangle(img, (x1, y1 + int(h * 0.25)), (x2, y2), body_bgr, -1)
    cv2.rectangle(img, (x1 + int(w * 0.16), y1), (x2 - int(w * 0.16), y1 + int(h * 0.35)), body_bgr, -1)
    cv2.rectangle(img, (x1 + int(w * 0.22), y1 + 4), (x2 - int(w * 0.22), y1 + int(h * 0.30)), (55, 65, 75), -1)
    cv2.rectangle(img, (x1, y1 + int(h * 0.55)), (x2, y1 + int(h * 0.66)), stripe_bgr, -1)
    # Wheels / headlights
    cv2.circle(img, (x1 + int(w * 0.16), y1 + int(h * 0.45)), max(4, h // 12), (245, 245, 220), -1)
    cv2.circle(img, (x2 - int(w * 0.16), y1 + int(h * 0.45)), max(4, h // 12), (245, 245, 220), -1)
    cv2.rectangle(img, (cx - 26, y2 - 20), (cx + 26, y2 - 6), (240, 240, 240), -1)
    cv2.putText(img, plate_label[:4], (cx - 22, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1)
    return [float(x1), float(y1), float(x2), float(y2)]


def _make_synthetic_camera_video(
    out_path: Path,
    fps: float,
    num_frames: int,
    width: int,
    height: int,
    vehicles: List[Dict],
    lighting_gain: float = 1.0,
    blue_tint: float = 0.0,
) -> Dict[int, Dict[str, List[float]]]:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    gt_boxes: Dict[int, Dict[str, List[float]]] = {}
    for fi in range(num_frames):
        frame = np.full((height, width, 3), 52, dtype=np.uint8)
        # Road markings so Laplacian isn't flat
        cv2.line(frame, (0, height // 2), (width, height // 2), (110, 110, 110), 2)
        gt_boxes[fi] = {}
        for v in vehicles:
            t_norm = fi / max(1, num_frames - 1)
            cx = int(v["start_x"] + t_norm * (v["end_x"] - v["start_x"]))
            cy = int(v["cy"])
            box = _draw_textured_car(
                frame, cx, cy, v["w"], v["h"], v["body_bgr"], v["stripe_bgr"], v["label"]
            )
            gt_boxes[fi][v["id"]] = box
        # Apply controlled camera lighting / white-balance shift
        if lighting_gain != 1.0 or blue_tint != 0.0:
            f_mod = frame.astype(np.float32) * lighting_gain
            f_mod[:, :, 0] += blue_tint
            frame = np.clip(f_mod, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    return gt_boxes


def _build_precomputed_m7_dict(
    gt_boxes: Dict[int, Dict[str, List[float]]],
    track_defs: List[Dict],
    include_person: bool = False,
) -> Dict:
    tracks = []
    for idx, td in enumerate(track_defs, start=1):
        obs = []
        for fi, box_map in sorted(gt_boxes.items()):
            if td["id"] in box_map:
                obs.append(
                    {
                        "frame_index": fi,
                        "bbox_xyxy": box_map[td["id"]],
                        "is_predicted": False,
                        "raw_score": 0.91,
                    }
                )
        tracks.append(
            {
                "track_id": idx,
                "class_name": td.get("class_name", "car"),
                "start_frame": obs[0]["frame_index"],
                "end_frame": obs[-1]["frame_index"],
                "observed_count": len(obs),
                "mean_raw_score": 0.91,
                "observations": obs,
            }
        )
    if include_person:
        tracks.append(
            {
                "track_id": 99,
                "class_name": "person",
                "start_frame": 2,
                "end_frame": 6,
                "observed_count": 5,
                "mean_raw_score": 0.88,
                "observations": [
                    {"frame_index": f, "bbox_xyxy": [10.0, 10.0, 50.0, 95.0], "is_predicted": False, "raw_score": 0.88}
                    for f in range(2, 7)
                ],
            }
        )
    return {"tracks": tracks}


def test_a_and_b_registry_non_destructive_and_clock_drift_pts(tmp_path: Path):
    vid1 = tmp_path / "cam1_25fps.mp4"
    vid2 = tmp_path / "cam2_15fps.mp4"
    _make_synthetic_camera_video(vid1, 25.0, 25, 320, 240, [])
    _make_synthetic_camera_video(vid2, 15.0, 15, 320, 240, [])
    sha_before = hashlib.sha256(vid2.read_bytes()).hexdigest()

    store = M10CaseStore(tmp_path / "m10.db")
    case = store.create_case("Case AB", case_id="case_ab")
    cam1 = store.add_camera(case.case_id, "Gate North", camera_id="cam1")
    cam2 = store.add_camera(case.case_id, "South Plaza", camera_id="cam2")
    rec1 = store.add_recording(case.case_id, cam1.camera_id, vid1, recording_start_iso="2026-12-05T10:00:00Z")
    rec2 = store.add_recording(case.case_id, cam2.camera_id, vid2, recording_start_iso="2026-12-05T10:00:00Z")

    # Test drift fitting with exact offset -10.0s and +5000 ppm (slope=1.005)
    t0 = iso_to_epoch("2026-12-05T10:00:00Z")
    assert t0 is not None
    anchors = [
        SyncAnchorRecord(anchor_id="a1", case_id=case.case_id, camera_id=cam2.camera_id, recording_id=rec2.recording_id, frame_index=0, recorded_time_s=t0 + 0.0, reference_time_s=t0 - 10.0),
        SyncAnchorRecord(anchor_id="a2", case_id=case.case_id, camera_id=cam2.camera_id, recording_id=rec2.recording_id, frame_index=15, recorded_time_s=t0 + 100.0, reference_time_s=t0 + 90.5),
    ]
    cfg, updated_anchors, fit = fit_clock_offset_and_drift(anchors)
    assert abs(cfg.offset_seconds - (-10.0)) < 1e-4
    assert abs(cfg.drift_rate_ppm - 5000.0) < 1.0
    assert fit["rms_residual_ms"] < 1.0
    assert abs(corrected_time_seconds(t0 + 200.0, cfg) - (t0 + 191.0)) < 1e-3

    # Verify global-time lookup & NO_RECORDING_AT_TIME outside window
    in_bounds = resolve_frame_at_global_time(rec1, cam1.clock_config, t0 + 0.40)
    assert in_bounds["status"] == "OK" and abs(in_bounds["frame_index"] - 10) <= 1

    out_bounds = resolve_frame_at_global_time(rec1, cam1.clock_config, t0 + 120.0)
    assert out_bounds["status"] == "NO_RECORDING_AT_TIME"

    # Unknown clock safety
    unk_clock = ClockOffsetConfig(mode="unknown")
    assert resolve_frame_at_global_time(rec2, unk_clock, t0 + 0.5)["status"] == "TIMING_UNKNOWN"

    # Non-destructive camera removal never deletes video file
    assert store.remove_camera(cam2.camera_id) is True
    assert vid2.is_file()
    assert hashlib.sha256(vid2.read_bytes()).hexdigest() == sha_before


def test_c_and_d_quality_biometric_block_and_both_reid_models(tmp_path: Path):
    # Test strict non-biometric refusal
    spec_osnet = get_m10_model_spec("osnet_ain_x1_0_vehicle_reid")
    ext_osnet = VehicleReIDExtractor.get_cached(spec_osnet.model_id)

    tiny_crop = np.zeros((10, 10, 3), dtype=np.uint8)
    assert quality_from_bgr_crop(tiny_crop).quality_grade == "POOR_REJECTED"

    person_crop = np.full((128, 64, 3), 120, dtype=np.uint8)
    with pytest.raises(ValueError, match="biometric block"):
        ext_osnet.extract_embedding(person_crop, class_name="person")

    # Build crisp real car crops (car_red vs shifted lighting car_red vs car_blue)
    c1 = np.full((140, 220, 3), 60, dtype=np.uint8)
    _draw_textured_car(c1, 110, 70, 180, 110, (35, 35, 200), (235, 235, 235), "KL07")
    c1_night = np.clip(c1.astype(np.float32) * 0.65 + np.array([18, 2, 0]), 0, 255).astype(np.uint8)
    c2 = np.full((140, 220, 3), 60, dtype=np.uint8)
    _draw_textured_car(c2, 110, 70, 180, 110, (195, 165, 30), (20, 20, 20), "MH12")

    v1, ms1 = ext_osnet.extract_embedding(c1, class_name="car")
    v1_night, _ = ext_osnet.extract_embedding(c1_night, class_name="car")
    v2, _ = ext_osnet.extract_embedding(c2, class_name="car")
    assert v1.shape == (512,) and ms1 >= 0.0
    assert float(np.dot(v1, v1_night)) > float(np.dot(v1, v2))

    # Verify SigLIP2 NaFlex ONNX model also runs genuine inference cleanly
    ext_sig = VehicleReIDExtractor.get_cached("vehicle_reid_siglip2_naflex_512d")
    s1, _ = ext_sig.extract_embedding(c1, class_name="car")
    s1n, _ = ext_sig.extract_embedding(c1_night, class_name="car")
    s2, _ = ext_sig.extract_embedding(c2, class_name="car")
    assert s1.shape == (512,) and abs(float(np.linalg.norm(s1)) - 1.0) < 1e-4
    assert float(np.dot(s1, s1n)) > float(np.dot(s1, s2))

    # FAISS persistence + version/sha mismatch rejection
    fm = CaseFaissIndexManager(tmp_path / "faiss")
    fm.build_and_persist(
        case_id="case_f",
        model_id=spec_osnet.model_id,
        model_version=spec_osnet.model_version,
        model_sha256=spec_osnet.sha256,
        variant="raw",
        embedding_dim=512,
        entries=[{"embedding_id": "e1", "global_track_uid": "trk1", "vector": v1, "metadata": {"camera_id": "cam1"}}],
    )
    hits = fm.query("case_f", spec_osnet.model_id, spec_osnet.model_version, spec_osnet.sha256, "raw", v1_night, top_k=5)
    assert hits and hits[0]["global_track_uid"] == "trk1"
    with pytest.raises(ValueError, match="mismatch"):
        fm.query("case_f", spec_osnet.model_id, spec_osnet.model_version, "0000badhash", "raw", v1_night, top_k=5)


def test_e_and_f_temporal_and_conservative_plate_checks():
    q_p_unreadable = PlateEvidenceRef(status="UNREADABLE", top_text=None, calibrated_confidence=0.1)
    t_p_good = PlateEvidenceRef(status="READ_CONFIDENT_CANDIDATE", top_text="KL07AB1234", calibrated_confidence=0.92)
    adj, st, _ = compare_plate_evidence(q_p_unreadable, t_p_good)
    assert adj is None and st == "INSUFFICIENT_PLATE_EVIDENCE"

    q_p_conflict = PlateEvidenceRef(status="READ_CONFIDENT_CANDIDATE", top_text="TN01XY9999", calibrated_confidence=0.90)
    adj_c, st_c, _ = compare_plate_evidence(q_p_conflict, t_p_good)
    assert adj_c is not None and adj_c < 0 and st_c == "PLATE_CONFLICT"

    adj_m, st_m, _ = compare_plate_evidence(t_p_good, t_p_good)
    assert adj_m is not None and adj_m > 0 and st_m == "STRONG_PLATE_AGREEMENT"


def test_g_h_i_j_end_to_end_pipeline_reviews_timeline_route_exports_and_api(tmp_path: Path):
    ws = tmp_path / "m10_ws"
    vid1 = tmp_path / "cam1_gate.mp4"
    vid2 = tmp_path / "cam2_exit.mp4"

    # Two distinct cars across Cam1 (t=0..0.8s) and Cam2 (t=10..11.2s) under different lighting
    v_red = {"id": "red_sedan", "class_name": "car", "start_x": 60, "end_x": 380, "cy": 120, "w": 120, "h": 74, "body_bgr": (35, 35, 200), "stripe_bgr": (240, 240, 240), "label": "KL07"}
    v_blue = {"id": "blue_suv", "class_name": "truck", "start_x": 400, "end_x": 90, "cy": 210, "w": 150, "h": 92, "body_bgr": (200, 120, 25), "stripe_bgr": (20, 20, 20), "label": "MH12"}

    gt1 = _make_synthetic_camera_video(vid1, 25.0, 20, 480, 300, [v_red, v_blue], lighting_gain=1.0, blue_tint=0.0)
    gt2 = _make_synthetic_camera_video(vid2, 15.0, 18, 480, 300, [v_red, v_blue], lighting_gain=0.72, blue_tint=18.0)

    store = M10CaseStore(ws / "m10_cases.db")
    runner = M10PipelineRunner(store=store, workspace_dir=ws)
    case = store.create_case("Highway Corridor Investigation", case_id="case_e2e")
    cam1 = store.add_camera(case.case_id, "North Gate", camera_id="cam_north")
    cam2 = store.add_camera(case.case_id, "South Exit", camera_id="cam_south", clock_config=ClockOffsetConfig(mode="manual_offset", offset_seconds=-5.0))
    rec1 = store.add_recording(case.case_id, cam1.camera_id, vid1, recording_start_iso="2026-12-05T10:00:00Z")
    rec2 = store.add_recording(case.case_id, cam2.camera_id, vid2, recording_start_iso="2026-12-05T10:00:15Z")
    # Cam2 raw=10:00:15 + (-5.0s offset) = 10:00:10Z -> +10.0s transit after Cam1!
    store.upsert_topology_edge(
        CameraTopologyEdge(
            edge_id="e_n_s",
            case_id=case.case_id,
            from_camera_id="cam_north",
            to_camera_id="cam_south",
            min_travel_seconds=4.0,
            max_travel_seconds=20.0,
        )
    )

    m7_by_rec = {
        rec1.recording_id: _build_precomputed_m7_dict(gt1, [v_red, v_blue], include_person=True),
        rec2.recording_id: _build_precomputed_m7_dict(gt2, [v_red, v_blue], include_person=False),
    }

    summary = runner.run_full_pipeline(
        case_id=case.case_id,
        profile="balanced",
        model_id="osnet_ain_x1_0_vehicle_reid",
        precomputed_m7_by_recording=m7_by_rec,
    )
    assert summary["track_count"] == 4
    assert summary["person_bookmarks_local_count"] == 1  # Non-biometric local bookmark preserved
    assert summary["candidate_count"] >= 4

    # Verify same-vehicle top-1 match from Cam1 Track#1 (red_sedan) -> Cam2 Track#1 (red_sedan)
    cands_q1 = store.list_candidates(case.case_id, query_global_track_uid=f"{case.case_id}::cam_north::{rec1.recording_id}::trk_1")
    assert cands_q1 and cands_q1[0].target_local_track_id == 1
    assert cands_q1[0].temporal.status == "TEMPORALLY_COMPATIBLE"

    # Submit investigator review and verify append-only audit trail
    top_cand = cands_q1[0]
    rev1 = store.submit_review(case.case_id, top_cand.candidate_id, "ASSOCIATION_ACCEPTED", note="Side stripe & transit delta verified")
    assert rev1.review_status == "ASSOCIATION_ACCEPTED"
    assert len(store.list_review_history(case.case_id, top_cand.candidate_id)) == 1

    # Re-correlation must preserve accepted review
    runner.recompute_sync_and_correlation(case.case_id)
    assert store.get_candidate(top_cand.candidate_id).review_status == "ASSOCIATION_ACCEPTED"

    # Timeline & route checks
    tl = build_cross_camera_timeline(case.case_id, store.list_cameras(case.case_id), store.list_vehicle_tracks(case.case_id), store.list_candidates(case.case_id), [], store.list_person_bookmarks(case.case_id))
    assert tl["counts"]["synchronized"] >= 5

    route = build_route_hypotheses(case.case_id, top_cand.query_global_track_uid, store.list_vehicle_tracks(case.case_id), store.list_candidates(case.case_id), store.list_topology_edges(case.case_id))
    assert route["hypotheses"] and any(s["camera_id"] == "UNKNOWN_INTERVAL" for s in route["hypotheses"][0]["steps"])

    # Exports
    tracks_map = {t.global_track_uid: t for t in store.list_vehicle_tracks(case.case_id)}
    p_json = export_case_json(ws / "out.json", store.get_case(case.case_id), store.list_cameras(case.case_id), store.list_vehicle_tracks(case.case_id), store.list_candidates(case.case_id), store.list_review_history(case.case_id), store.list_person_bookmarks(case.case_id), store.list_topology_edges(case.case_id), tl)
    p_csv = export_candidates_csv(ws / "out.csv", store.list_candidates(case.case_id), tracks_map)
    p_png = export_candidate_contact_sheet_png(ws / "out.png", top_cand, tracks_map[top_cand.query_global_track_uid], tracks_map[top_cand.target_global_track_uid])
    assert p_json.stat().st_size > 200 and p_csv.stat().st_size > 50 and p_png.stat().st_size > 1000

    # FastAPI route contract verification
    client = TestClient(create_m10_app(workspace_dir=ws))
    assert client.get("/api/m10/health").json()["biometric_guardrails"]["person_reid_implemented"] is False
    assert len(client.get(f"/api/m10/cases/{case.case_id}/candidates").json()["candidates"]) >= 4
    exp_resp = client.post(f"/api/m10/cases/{case.case_id}/export/png?candidate_id={top_cand.candidate_id}")
    assert exp_resp.status_code == 200 and len(exp_resp.content) > 1000
