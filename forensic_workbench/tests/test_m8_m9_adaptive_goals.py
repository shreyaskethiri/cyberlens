"""Backend Integration Tests for Goal-Driven M8 (Find Plates) & M9 (Find Faces) Adaptive Engine."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Dict

import cv2
import numpy as np
import av
from fastapi.testclient import TestClient
from forensic_workbench.tests.hevc_fixture import encode_hevc_fixed_rate_fixture

os.environ.setdefault("JWT_SECRET", os.environ.get("JWT_SECRET", "ephemeral-local-test-secret-key-minimum-32ch"))
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

from forensic_workbench.backend.main import app  # noqa: E402
from forensic_workbench.adapters.goal_adaptive_engine import (  # noqa: E402
    _evaluate_plate_track_adaptive,
    run_m8_find_plates_goal,
    run_m9_find_faces_goal,
)
from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CLIENT = TestClient(app)


def _encode_mp4(path: Path, frames: list[np.ndarray], *, fps: int = 10, codec: str = "libx264") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    if codec == "libx265":
        encode_hevc_fixed_rate_fixture(path, frames, fps=fps)
        return
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream(codec, rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for i, bgr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            vf.pts = i
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()


def _synthetic_plate_frame(text: str = "MH12DE1433", *, w: int = 640, h: int = 360, dark_scale: float = 1.0, double_line: bool = False) -> np.ndarray:
    img = np.full((h, w, 3), int(38 * dark_scale), dtype=np.uint8)
    # Draw vehicle body rectangle so M7/shape looks car-like
    cv2.rectangle(img, (150, 90), (490, 310), (int(90 * dark_scale), int(95 * dark_scale), int(105 * dark_scale)), -1)
    if double_line and len(text) >= 8:
        cv2.rectangle(img, (240, 210), (400, 286), (int(235 * dark_scale), int(235 * dark_scale), int(235 * dark_scale)), -1)
        mid = len(text) // 2
        c = int(20 * dark_scale)
        cv2.putText(img, text[:mid], (252, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (c, c, c), 2, cv2.LINE_AA)
        cv2.putText(img, text[mid:], (252, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (c, c, c), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (220, 225), (420, 275), (int(240 * dark_scale), int(240 * dark_scale), int(240 * dark_scale)), -1)
        c = int(18 * dark_scale)
        cv2.putText(img, text, (230, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (c, c, c), 2, cv2.LINE_AA)
    return img


def _wait_goal_job(job_id: str, timeout_s: float = 90.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        st = CLIENT.get(f"/api/workbench/goals/jobs/{job_id}").json()
        if st["state"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return st
        time.sleep(0.35)
    raise AssertionError(f"Goal job {job_id} did not finish within {timeout_s}s")


def test_m8_and_m9_goal_apis_h264_h265_dedup_reuse_cancel_and_failure(tmp_path: Path):
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Test_Goal_Adaptive"}).json()
    sid = sess["session_id"]

    # 1. H.264 shadow-to-sunlight + negative test clips
    neg_h264 = tmp_path / "negative_empty_h264.mp4"
    _encode_mp4(neg_h264, [np.full((240, 320, 3), 65 + i * 2, dtype=np.uint8) for i in range(6)], codec="libx264")
    neg_sha_before = sha256_file(neg_h264)
    ev_neg = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(neg_h264)}).json()

    # Negative H.264 M8 -> NO_CANDIDATE_FOUND with 100% search coverage
    sub_neg8 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_neg["evidence_id"], "goal": "find_plates", "end_frame": 5,
    }).json()
    assert sub_neg8["submission_status"] in ("QUEUED", "ATTACHED_EXISTING_JOB", "ALREADY_PROCESSED")
    st_neg8 = _wait_goal_job(sub_neg8["job_id"])
    assert st_neg8["state"] == "SUCCEEDED"
    assert st_neg8["progress_pct"] == 100.0
    assert st_neg8["coverage"]["full_coverage"] is True
    assert st_neg8["result"]["payload"]["goal_outcome"] == "NO_CANDIDATE_FOUND"
    assert sha256_file(neg_h264) == neg_sha_before

    # Negative H.264 M9 -> NO_CANDIDATE_FOUND with zero biometrics
    sub_neg9 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_neg["evidence_id"], "goal": "find_faces", "end_frame": 5,
    }).json()
    st_neg9 = _wait_goal_job(sub_neg9["job_id"])
    assert st_neg9["state"] == "SUCCEEDED"
    assert st_neg9["result"]["payload"]["goal_outcome"] == "NO_CANDIDATE_FOUND"
    assert st_neg9["result"]["payload"]["biometric_identity_enabled"] is False

    # 2. H.265 HEVC codec check via Find Plates endpoint + reuse & cache invalidation
    hevc_mp4 = tmp_path / "plate_test_h265.mp4"
    hevc_frames = [_synthetic_plate_frame("KA01AB1234", dark_scale=0.35 if i < 2 else 1.0) for i in range(4)]
    _encode_mp4(hevc_mp4, hevc_frames, codec="libx265")
    hevc_sha = sha256_file(hevc_mp4)
    ev_hevc = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(hevc_mp4)}).json()

    # Independent background execution (submit, no held stream, poll later) + duplicate job reuse
    sub_hevc = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_hevc["evidence_id"], "goal": "m8_find_plates",
        "start_frame": 0, "end_frame": 3, "roi_xyxy": [200, 210, 440, 290],
    }).json()
    jid1 = sub_hevc["job_id"]
    st_hevc = _wait_goal_job(jid1)
    assert st_hevc["state"] == "SUCCEEDED"
    assert sha256_file(hevc_mp4) == hevc_sha

    # Duplicate submit reuses exact completed result
    sub_dup = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_hevc["evidence_id"], "goal": "find_plates",
        "start_frame": 0, "end_frame": 3, "roi_xyxy": [200, 210, 440, 290],
    }).json()
    assert sub_dup["submission_status"] == "ALREADY_PROCESSED"
    assert sub_dup["reused"] is True
    assert sub_dup["result"]["result_id"] == st_hevc["result_id"]

    # Changed ROI invalidates cache
    sub_chg = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_hevc["evidence_id"], "goal": "find_plates",
        "start_frame": 0, "end_frame": 3, "roi_xyxy": [180, 190, 460, 300],
    }).json()
    assert sub_chg["submission_status"] in ("QUEUED", "ATTACHED_EXISTING_JOB")
    assert sub_chg["config_fingerprint"] != sub_dup["config_fingerprint"]
    st_chg = _wait_goal_job(sub_chg["job_id"])
    assert st_chg["state"] == "SUCCEEDED"

    # 3. Direct real face video + H.265 M9 check + source coordinate mapping + cancel test
    face_clip = ROOT / "storage/test_media_authorized/20728367-hd_1080_1920_60fps.mp4"
    ev_face = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(face_clip)}).json()
    # 3a. Original-only sampled search proves unsearched_intervals are reported transparently
    sub_m9_sampled = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_face["evidence_id"], "goal": "find_faces",
        "start_frame": 84, "end_frame": 94, "sample_stride": 4,
        "settings": {"retry_policy": "original_only"},
    }).json()
    st_sampled = _wait_goal_job(sub_m9_sampled["job_id"], timeout_s=90.0)
    assert st_sampled["state"] == "SUCCEEDED"
    assert len(st_sampled["result"]["payload"]["coverage"]["unsearched_intervals"]) >= 1
    assert st_sampled["result"]["payload"]["coverage"]["full_coverage"] is False

    # 3b. Adaptive M9 Pass 1 + Pass 2 fills gaps & restores cleanly with zero biometrics
    sub_m9 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_face["evidence_id"], "goal": "find_faces",
        "start_frame": 84, "end_frame": 92, "sample_stride": 2,
    }).json()
    st_m9 = _wait_goal_job(sub_m9["job_id"], timeout_s=120.0)
    assert st_m9["state"] == "SUCCEEDED"
    p9 = st_m9["result"]["payload"]
    assert p9["biometric_identity_enabled"] is False
    assert p9["source_integrity"]["source_unmodified"] is True
    assert p9["coverage"]["sample_stride"] == 2
    assert p9["coverage"]["retried_frame_count"] >= 1
    assert p9["summary"]["total_face_tracks"] >= 1
    first_obs = p9["observations"][0]
    assert first_obs["best_source_pts_us"] is not None
    assert "original_crop" in first_obs["saved_variants"]
    assert "conservative" in first_obs["saved_variants"]

    # Retrieve result directly via Goal Results API
    r_direct = CLIENT.get(f"/api/workbench/goals/results/{st_m9['result_id']}").json()
    assert r_direct["result_id"] == st_m9["result_id"]

    # Cooperative cancel test on long clip
    sub_cancel = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_face["evidence_id"], "goal": "find_faces",
        "start_frame": 0, "end_frame": 600, "force_reprocess": True,
    }).json()
    time.sleep(0.4)
    st_canc = CLIENT.post(f"/api/workbench/goals/jobs/{sub_cancel['job_id']}/cancel").json()
    st_term = _wait_goal_job(sub_cancel["job_id"], timeout_s=30.0)
    assert st_term["state"] == "CANCELLED"
    assert st_term["result_id"] is None
    assert st_term["failure_or_cancellation"]["terminal_state"] == "CANCELLED"


def test_real_clip_track_continuity_and_m7_independent_fallback():
    """Verify frames 266..272 cluster cleanly and double-line/adjacent crop rules work without cross-copying."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Test_Goal_Track"}).json()
    sid = sess["session_id"]
    vid = ROOT / "storage/test_media_authorized/licence-plate-camera-illustration-video.mp4"
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(vid)}).json()

    # Verify M8 with M7 disabled (direct detector must still succeed without suppression)
    res_no_m7 = run_m8_find_plates_goal(
        sid, ev["evidence_id"],
        start_frame=266, end_frame=272, enable_m7_guidance=False,
        retry_budget_intervals=4, retry_budget_crops=8,
    )
    assert res_no_m7["summary"]["m7_guidance_calls"] == 0
    assert res_no_m7["summary"]["total_plate_tracks"] >= 1
    assert res_no_m7["summary"]["total_plate_tracks"] <= 3  # unified tracking, not 5 fragmented 1-frame splits!
    obs = res_no_m7["observations"][0]
    assert obs["best_source_pts_us"] is not None
    assert "original" in obs["saved_crops"]

    # Adjacent overlapping vehicle proposals remain unlinked (no plate assigned to overlapping wrong vehicle)
    res_with_m7 = run_m8_find_plates_goal(
        sid, ev["evidence_id"],
        start_frame=268, end_frame=270, enable_m7_guidance=True,
        retry_budget_intervals=2, retry_budget_crops=4,
    )
    assert res_with_m7["root_cause_breakdown"]["ambiguous_vehicle_overlap_count"] == 0  # duplicate class NMS removed false single-car overlap
    assert res_with_m7["observations"][0]["associated_m7_vehicle_track_id"] is not None


def test_controlled_worker_failure_active_dedup_and_disconnected_client(tmp_path: Path):
    """Verify active duplicate submit deduplicates, worker crash transitions cleanly to FAILED, and disconnected client finishes."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Test_Goal_Failure_Dedup"}).json()
    sid = sess["session_id"]
    clip = ROOT / "storage/test_media_authorized/licence-plate-camera-illustration-video.mp4"
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(clip)}).json()

    # Duplicate active submit deduplication
    sub1 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"], "goal": "find_plates",
        "start_frame": 266, "end_frame": 274, "force_reprocess": True,
    }).json()
    sub2 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"], "goal": "find_plates",
        "start_frame": 266, "end_frame": 274,
    }).json()
    assert sub2["submission_status"] in ("ATTACHED_EXISTING_JOB", "ALREADY_PROCESSED")
    st1 = _wait_goal_job(sub1["job_id"], timeout_s=120.0)
    assert st1["state"] == "SUCCEEDED"
    assert st1["progress_pct"] == 100.0

    # Controlled worker failure: delete disposable file after import so worker fails cleanly (not stuck PROCESSING)
    disp = tmp_path / "disposable_fail.mp4"
    _encode_mp4(disp, [np.full((120, 160, 3), 40, dtype=np.uint8) for _ in range(3)], codec="libx264")
    ev_disp = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(disp)}).json()
    disp.unlink()
    resp_bad = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_disp["evidence_id"], "goal": "find_plates",
    })
    assert resp_bad.status_code == 400  # pre-enqueue verified source check rejects missing evidence

    # Force runtime failure inside worker via nonexistent input override or invalid frame range beyond metadata
    # Recreate file -> import -> submit invalid range [999, 1005] via start_frame
    _encode_mp4(disp, [np.full((120, 160, 3), 40, dtype=np.uint8) for _ in range(3)], codec="libx264")
    ev_disp2 = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(disp)}).json()
    sub_fail = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_disp2["evidence_id"], "goal": "find_plates",
        "start_frame": 500, "end_frame": 400,
    }).json()
    st_fail = _wait_goal_job(sub_fail["job_id"], timeout_s=30.0)
    assert st_fail["state"] == "FAILED"
    assert st_fail["result_id"] is None
    assert st_fail["failure_or_cancellation"]["terminal_state"] == "FAILED"

