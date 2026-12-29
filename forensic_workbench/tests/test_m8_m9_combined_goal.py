"""Stage 2 Integration Tests for Combined Goal (find_faces_and_plates): Shared Decode, M7, H.264/H.265/VFR, Partial Failure & Dedup."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import time
from typing import Any, Dict, List

# Preload torch before PyAV/libx265 so Windows LdrShutdownProcess unloads them in safe reverse order
import torch  # noqa: F401
import av
import cv2
import numpy as np
from fastapi.testclient import TestClient
import pytest
from forensic_workbench.tests.hevc_fixture import encode_hevc_fixed_rate_fixture

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("JWT_SECRET", os.environ.get("JWT_SECRET", "ephemeral-local-test-secret-key-minimum-32ch"))
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

from forensic_workbench.backend.main import app  # noqa: E402
from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CLIENT: Any = None


@pytest.fixture(autouse=True)
def _bind_session_client(client: TestClient):
    global CLIENT
    CLIENT = client
    yield


def _encode_mp4(
    path: Path,
    frames: List[np.ndarray],
    *,
    fps: int = 15,
    codec: str = "libx264",
    pts_us_list: List[int] | None = None,
) -> None:
    from fractions import Fraction
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    w -= w % 2
    h -= h % 2
    if codec == "libx265":
        if pts_us_list is not None:
            raise ValueError("The synthetic FFmpeg HEVC fixture supports fixed-rate PTS only")
        encode_hevc_fixed_rate_fixture(path, frames, fps=fps)
        return
    c = av.open(str(path), mode="w")
    try:
        st = c.add_stream(codec, rate=fps)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        if pts_us_list is not None:
            st.time_base = Fraction(1, 1_000_000)
            st.codec_context.time_base = Fraction(1, 1_000_000)
        for i, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[:h, :w]), format="bgr24")
            if pts_us_list is not None:
                vf.pts = pts_us_list[i]
                vf.time_base = Fraction(1, 1_000_000)
            else:
                vf.pts = i
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    finally:
        c.close()


def _load_real_composite_assets():
    face_vid = ROOT / "storage" / "test_media_authorized" / "20728367-hd_1080_1920_60fps.mp4"
    face_torso = None
    with av.open(str(face_vid)) as c:
        for idx, fr in enumerate(c.decode(video=0)):
            if idx == 90:
                img = cv2.cvtColor(np.array(fr.to_image()), cv2.COLOR_RGB2BGR)
                face_torso = cv2.resize(img[420:960, 420:780], (320, 480))
                break
    assert face_torso is not None
    hsrp = cv2.resize(
        cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg")),
        (520, 250),
    )
    cars59 = cv2.resize(
        cv2.imread(str(ROOT / "forensic_workbench" / "workspace" / "uploads" / "e6c7b782_Cars59.png")),
        (480, 320),
    )
    return face_torso, hsrp, cars59


def _wait_goal_job(job_id: str, timeout_s: float = 120.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        st = CLIENT.get(f"/api/workbench/goals/jobs/{job_id}?include_result=true").json()
        if st["state"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED", "PARTIAL_FAILURE"):
            return st
        time.sleep(0.25)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s")


def test_combined_h264_h265_vfr_missing_hdr_and_shared_counters(tmp_path: Path):
    """Verify H.264, H.265, VFR timing parity, zero probe decodes, shared M7 calls, and zero-header container handling."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage2_Combined_Parity"}).json()
    sid = sess["session_id"]
    face_torso, hsrp, _ = _load_real_composite_assets()

    frames = []
    for i in range(8):
        fr = np.full((540, 960, 3), 55, dtype=np.uint8)
        fr[30:510, 20:340] = face_torso
        fr[180:430, 390:910] = hsrp
        frames.append(fr)

    # Variable PTS spacing (VFR candidate)
    vfr_pts = [0, 33_000, 120_000, 145_000, 290_000, 320_000, 480_000, 515_000]
    for ext, cdc in [("h264", "libx264"), ("h265", "libx265")]:
        vid = tmp_path / f"combined_vfr_{ext}.mp4"
        _encode_mp4(vid, frames, codec=cdc, pts_us_list=vfr_pts if ext == "h264" else None)
        sha_before = sha256_file(vid)
        ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(vid)}).json()

        sub = CLIENT.post("/api/workbench/goals/submit", json={
            "session_id": sid,
            "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
            "force_reprocess": True,
        }).json()
        assert sub["goal"] == "find_faces_and_plates"
        assert sub["operation"] == "m8_m9_find_faces_and_plates"

        st = _wait_goal_job(sub["job_id"])
        assert st["state"] == "SUCCEEDED"
        assert st["branch_statuses"] == {"m8": "COMPLETED", "m9": "COMPLETED"}

        pl = st["result"]["payload"]
        assert pl["source_integrity"]["source_unmodified"] is True
        assert sha256_file(vid) == sha_before
        if ext == "h264":
            assert pl["source_integrity"]["is_vfr_candidate"] is True

        # Shared execution proof: 0 probe decodes, 1x first-pass decodes, joint M7 = searched frames
        dc = pl["shared_execution"]["decode_counters"]
        m7i = pl["shared_execution"]["m7_inference"]
        assert dc["probe_decodes"] == 0
        assert dc["first_pass_decodes"] == 8
        assert m7i["shared_joint_m7_calls"] == 8
        assert m7i["total_actual_m7_calls"] == 8

        # Both M8 & M9 return grounded source-linked results
        assert pl["m8_result"]["summary"]["total_plate_tracks"] >= 1
        assert any("DL7CQ1939" in (t.get("top_candidate_text") or "") for t in pl["m8_result"]["observations"])
        assert pl["m9_result"]["goal_outcome"] == "DETECTED_USABLE_FACES"
        assert pl["m9_result"]["biometric_identity_enabled"] is False
        assert pl["m9_result"]["observations"][0]["best_source_pts_us"] == (vfr_pts[0] if ext == "h264" else pl["m9_result"]["observations"][0]["best_source_pts_us"])

    # Container with header_frame_count == 0 (13191464_1080_1920_30fps.mp4)
    zero_hdr_vid = ROOT / "storage" / "test_media_authorized" / "13191464_1080_1920_30fps.mp4"
    ev_z = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(zero_hdr_vid)}).json()
    sub_z = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_z["evidence_id"],
        "goal": "find_faces_and_plates", "start_frame": 0, "end_frame": 5, "force_reprocess": True,
    }).json()
    st_z = _wait_goal_job(sub_z["job_id"])
    assert st_z["state"] == "SUCCEEDED"
    assert st_z["result"]["payload"]["shared_execution"]["decode_counters"]["probe_decodes"] == 0


def test_combined_brief_2f_and_stationary_stride_regression(tmp_path: Path):
    """Preserve baseline detections on brief 2-frame (f12..13) + stationary (f30..59) targets at stride=1 and stride=5."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage2_Brief_Stride"}).json()
    sid = sess["session_id"]
    _, hsrp, cars59 = _load_real_composite_assets()

    frames = []
    for i in range(60):
        fr = np.full((540, 960, 3), 52, dtype=np.uint8)
        if i in (12, 13):
            fr[130:450, 230:710] = cars59
        elif i >= 30:
            fr[150:400, 220:740] = hsrp
        frames.append(fr)

    vid = tmp_path / "brief2f_stationary_h264.mp4"
    _encode_mp4(vid, frames, codec="libx264")
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(vid)}).json()

    # Stride=1 catches both MH46P1661 (brief 2f) and DL7CQ1939 (stationary)
    sub1 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates", "sample_stride": 1, "force_reprocess": True,
    }).json()
    st1 = _wait_goal_job(sub1["job_id"])
    assert st1["state"] == "SUCCEEDED"
    m8_1 = st1["result"]["payload"]["m8_result"]
    texts1 = [t.get("top_candidate_text", "") for t in m8_1["observations"]]
    assert any("MH4" in x for x in texts1)
    assert any("DL7CQ1939" in x for x in texts1)

    # Stride=5 searches 12/60 -> misses brief f12..13 (NOT_SEARCHED) while catching stationary DL7CQ1939
    sub5 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates", "sample_stride": 5, "force_reprocess": True,
    }).json()
    st5 = _wait_goal_job(sub5["job_id"])
    assert st5["state"] == "SUCCEEDED"
    m8_5 = st5["result"]["payload"]["m8_result"]
    assert m8_5["coverage"]["coverage_pct"] == 20.0
    assert m8_5["summary"]["total_plate_tracks"] == 1
    assert "DL7CQ1939" in (m8_5["observations"][0].get("top_candidate_text") or "")


def test_combined_dedup_settings_invalidation_cancel_and_partial_failure(tmp_path: Path, monkeypatch):
    """Verify active/completed dedup, M8/M9 settings invalidation, cancel, and one-branch-fails partial preservation."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage2_Job_Behavior"}).json()
    sid = sess["session_id"]
    face_torso, hsrp, _ = _load_real_composite_assets()

    frames = []
    for _ in range(12):
        fr = np.full((540, 960, 3), 55, dtype=np.uint8)
        fr[30:510, 20:340] = face_torso
        fr[180:430, 390:910] = hsrp
        frames.append(fr)
    vid = tmp_path / "job_behavior_h264.mp4"
    _encode_mp4(vid, frames, codec="libx264")
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(vid)}).json()

    # 1. Active duplicate submission deduplicates; disconnect/fresh Client polls completion
    s1 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates", "force_reprocess": True,
    }).json()
    s2 = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates",
    }).json()
    assert s2["submission_status"] in ("ATTACHED_EXISTING_JOB", "ALREADY_PROCESSED")
    st1 = _wait_goal_job(s1["job_id"])
    assert st1["state"] == "SUCCEEDED"

    # Fresh client poll ("disconnect & reconnect") without tearing down app lifespan
    fresh_client = TestClient(app)
    try:
        res_check = fresh_client.get(f"/api/workbench/goals/jobs/{s1['job_id']}?include_result=true").json()
        assert res_check["state"] == "SUCCEEDED"
        assert res_check["result_id"] == st1["result_id"]

        # Exact duplicate post-completion reuses ALREADY_PROCESSED
        s3 = fresh_client.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
        }).json()
        assert s3["submission_status"] == "ALREADY_PROCESSED"

        # 2. Settings change in M9 invalidates fingerprint cleanly
        s4 = fresh_client.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
            "settings": {"m9": {"enable_multiframe_fusion": False}},
        }).json()
        assert s4["submission_status"] == "QUEUED"
        assert s4["config_fingerprint"] != s1["config_fingerprint"]
        assert _wait_goal_job(s4["job_id"])["state"] == "SUCCEEDED"
    finally:
        fresh_client.close()

    # 3. Cancel combined job on longer real clip
    face_clip = ROOT / "storage" / "test_media_authorized" / "20728367-hd_1080_1920_60fps.mp4"
    ev_c = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(face_clip)}).json()
    sc = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev_c["evidence_id"],
        "goal": "find_faces_and_plates", "end_frame": 400, "force_reprocess": True,
    }).json()
    time.sleep(0.35)
    CLIENT.post(f"/api/workbench/goals/jobs/{sc['job_id']}/cancel")
    stc = _wait_goal_job(sc["job_id"], timeout_s=45.0)
    assert stc["state"] == "CANCELLED"
    assert stc["result_id"] is None

    # 4. Simulated one-branch failure (M9 crashes while M8 completes cleanly -> PARTIAL_FAILURE)
    import m9_standalone.detection.face_detector as m9_fd
    orig_detect = m9_fd.detect_faces_in_frame

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated M9 detector crash for Stage 2 partial-failure test")

    monkeypatch.setattr(m9_fd, "detect_faces_in_frame", _boom)
    try:
        sp = CLIENT.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
            "settings": {"m8": {"retry_budget_ocr_calls": 48}},  # distinct fp
            "force_reprocess": True,
        }).json()
        stp = _wait_goal_job(sp["job_id"])
    finally:
        monkeypatch.setattr(m9_fd, "detect_faces_in_frame", orig_detect)

    assert stp["state"] == "PARTIAL_FAILURE"
    assert stp["result_id"] is not None
    assert stp["result"]["status"] == "PARTIAL_FAILURE"
    assert stp["branch_statuses"] == {"m8": "COMPLETED", "m9": "FAILED"}
    assert "Simulated M9 detector crash" in (stp["result"]["payload"]["m9_result"]["error"] or "")
    assert any("DL7CQ1939" in (t.get("top_candidate_text") or "") for t in stp["result"]["payload"]["m8_result"]["observations"])

    # Verify PARTIAL_FAILURE result is NOT reused as ALREADY_PROCESSED when resubmitted!
    sp_retry = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sid, "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates",
        "settings": {"m8": {"retry_budget_ocr_calls": 48}},
    }).json()
    assert sp_retry["submission_status"] == "QUEUED"
    stp_ok = _wait_goal_job(sp_retry["job_id"])
    assert stp_ok["state"] == "SUCCEEDED"
