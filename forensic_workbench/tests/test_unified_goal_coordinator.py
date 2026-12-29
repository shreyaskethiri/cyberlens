"""Stage 1-4 Acceptance Tests for Cyberlens Unified Goal Coordinator & Accuracy Comparison."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import time
from typing import List

import pytest
import torch  # noqa: F401
import av
import cv2
import numpy as np
from fastapi.testclient import TestClient
from forensic_workbench.tests.hevc_fixture import encode_hevc_fixed_rate_fixture

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("JWT_SECRET", os.environ.get("JWT_SECRET", "ephemeral-local-test-secret-key-minimum-32ch"))
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402
from forensic_workbench.adapters.unified_goal_coordinator import normalize_objectives  # noqa: E402
from forensic_workbench.backend.main import app  # noqa: E402
from forensic_workbench.backend.job_manager import shutdown_job_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _encode_clip(path: Path, frames: List[np.ndarray], *, fps: int = 12, codec: str = "libx264") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    w -= w % 2
    h -= h % 2
    if codec == "libx265":
        encode_hevc_fixed_rate_fixture(path, frames, fps=fps)
        return
    container = av.open(str(path), mode="w")
    try:
        st = container.add_stream(codec, rate=fps)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        for idx, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[:h, :w]), format="bgr24")
            vf.pts = idx
            for pkt in st.encode(vf):
                container.mux(pkt)
        for pkt in st.encode():
            container.mux(pkt)
    finally:
        container.close()


def _poll_job(client, job_id: str, timeout_s: float = 120.0) -> dict:
    rg = client.get(f"/api/workbench/goals/jobs/{job_id}?include_result=false")
    assert rg.status_code == 200
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = client.get(f"/api/workbench/jobs/{job_id}?include_result=true")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("SUCCEEDED", "PARTIAL_FAILURE", "FAILED", "CANCELLED", "INTERRUPTED"):
            return body
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} timed out")


@pytest.fixture(scope="module")
def prebuilt_clips(tmp_path_factory):
    base = tmp_path_factory.mktemp("unified_goal_clips")
    dark_frames = [np.full((240, 320, 3), 18, dtype=np.uint8) for _ in range(8)]
    dark_path = base / "dark_clip.mp4"
    _encode_clip(dark_path, dark_frames, codec="libx264")

    cars59 = next(iter((ROOT / "forensic_workbench" / "workspace" / "uploads").glob("*Cars59.png")), None)
    if cars59 and cars59.is_file():
        img = cv2.imread(str(cars59))
        frames = [img.copy() for _ in range(6)]
    else:
        img = np.full((360, 640, 3), 120, dtype=np.uint8)
        frames = [img for _ in range(6)]
    hevc_path = base / "hsrp_test_h265.mp4"
    _encode_clip(hevc_path, frames, codec="libx265")
    return {"dark": dark_path, "hevc": hevc_path, "has_cars59": bool(cars59 and cars59.is_file())}


def test_normalize_objectives_and_lowlight_gating(prebuilt_clips, client):
    assert normalize_objectives(["objects_people", "plates", "faces"]) == ["objects_people", "plates", "faces"]
    assert normalize_objectives(["People", "Plate"]) == ["objects_people", "plates"]

    s = client.post("/api/workbench/sessions", json={"session_name": "UnifiedGate", "case_label": "UG-1"}).json()
    sid = s["session_id"]

    dark_path = prebuilt_clips["dark"]
    sha_b = sha256_file(dark_path)
    ev = client.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(dark_path)}).json()

    sub = client.post("/api/workbench/goals/submit", json={
        "session_id": sid,
        "evidence_id": ev["evidence_id"],
        "goal": "unified_analysis",
        "objectives": ["objects_people"],
        "mode": "automatic",
        "start_frame": 0,
        "end_frame": 7,
        "sample_stride": 2,
        "force_reprocess": True,
    })
    assert sub.status_code == 200
    done = _poll_job(client, sub.json()["job_id"])
    assert done["status"] == "SUCCEEDED"
    res = done["result"]["payload"]
    trace_decisions = [d["decision"] for d in res["decision_trace"]]
    assert "APPLIED_GLOBAL_M5_FOR_LOW_LIGHT" in trace_decisions, res["decision_trace"]
    assert res["preprocessing_summary"]["applied"] is True
    stage_states = {step["id"]: step["status"] for step in res["stage_steps"]}
    assert stage_states["m4"] == "skipped"
    assert stage_states["m5"] == "done"
    assert stage_states["m6"] == "skipped"
    assert res["source_integrity"]["source_unmodified"] is True
    assert sha256_file(dark_path) == sha_b


def test_unified_manual_reuse_check_config_and_partial_failure(prebuilt_clips, client):
    s = client.post("/api/workbench/sessions", json={"session_name": "UnifiedManual", "case_label": "UG-2"}).json()
    sid = s["session_id"]

    hevc_path = prebuilt_clips["hevc"]
    sha_b = sha256_file(hevc_path)
    ev = client.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(hevc_path)}).json()
    eid = ev["evidence_id"]

    # Manual preview
    prev = client.post("/api/workbench/preprocess/preview", json={
        "session_id": sid,
        "evidence_id": eid,
        "frame_index": 0,
        "mode": "manual",
        "steps": [{"module": "M5", "operation": "gamma", "enabled": True, "params": {"gamma": 1.3, "luminance_only": True}}],
    })
    assert prev.status_code == 200
    assert prev.json().get("processed_url")

    # Unified run on manual recipe
    m_steps = [{"module": "M5", "operation": "gamma", "enabled": True, "params": {"gamma": 1.3, "luminance_only": True}}]
    sub = client.post("/api/workbench/goals/submit", json={
        "session_id": sid,
        "evidence_id": eid,
        "goal": "unified_analysis",
        "objectives": ["objects_people", "plates"],
        "mode": "manual",
        "manual_steps": m_steps,
        "start_frame": 0,
        "end_frame": 5,
        "sample_stride": 2,
        "force_reprocess": True,
    })
    assert sub.status_code == 200
    done = _poll_job(client, sub.json()["job_id"])
    assert done["status"] == "SUCCEEDED"

    # Identical resubmit must reuse
    sub_re = client.post("/api/workbench/goals/submit", json={
        "session_id": sid,
        "evidence_id": eid,
        "goal": "unified_analysis",
        "objectives": ["objects_people", "plates"],
        "mode": "manual",
        "manual_steps": m_steps,
        "start_frame": 0,
        "end_frame": 5,
        "sample_stride": 2,
        "force_reprocess": False,
    }).json()
    assert sub_re["reused"] is True
    assert sub_re["result"]["result_id"] == done["result"]["result_id"]

    # Check-config on edited parameter must flag SETTINGS_CHANGED
    chk = client.post("/api/workbench/results/check-config", json={
        "session_id": sid,
        "evidence_id": eid,
        "operation": "unified_goal",
        "params": {
            "objectives": ["objects_people", "plates"],
            "mode": "manual",
            "manual_steps": [{"module": "M5", "operation": "gamma", "enabled": True, "params": {"gamma": 1.8, "luminance_only": True}}],
            "start_frame": 0,
            "end_frame": 5,
            "sample_stride": 2,
        },
        "scope_mode": "frame_range",
    }).json()
    assert chk["match_status"] == "SETTINGS_CHANGED"

    # Simulated partial failure preserves sibling result
    sub_pf = client.post("/api/workbench/goals/submit", json={
        "session_id": sid,
        "evidence_id": eid,
        "goal": "unified_analysis",
        "objectives": ["objects_people", "plates"],
        "mode": "automatic",
        "start_frame": 0,
        "end_frame": 5,
        "sample_stride": 2,
        "settings": {"simulate_branch_failure": "plates", "enable_auto_restoration": False},
        "force_reprocess": True,
    })
    assert sub_pf.status_code == 200
    done_pf = _poll_job(client, sub_pf.json()["job_id"])
    assert done_pf["status"] == "PARTIAL_FAILURE"
    assert done_pf["result"]["payload"]["branch_statuses"]["plates"] == "FAILED"
    assert done_pf["result"]["payload"]["objects_people_result"] is not None
    assert sha256_file(hevc_path) == sha_b


def test_manual_preprocessing_without_verified_derivative_fails_closed(prebuilt_clips, client, monkeypatch, tmp_path):
    from forensic_workbench.adapters import m5_m9_adapter

    source = prebuilt_clips["dark"]
    before = sha256_file(source)
    session = client.post("/api/workbench/sessions", json={"session_name": "Manual Fail Closed"}).json()
    evidence = client.post("/api/workbench/evidence/import", json={
        "session_id": session["session_id"], "file_path": str(source),
    }).json()
    untrusted_playback = tmp_path / "synthetic-untrusted-playback.mp4"
    untrusted_playback.write_bytes(b"synthetic untrusted playback")
    monkeypatch.setattr(m5_m9_adapter, "run_manual_preprocess_evidence", lambda *_a, **_k: {
        "eligible_for_detection": True,
        "frame_mapping_available": True,
        "artifacts": [{"path": str(untrusted_playback), "usable_as_input": False}],
        "applied_operations": [{"module": "M4", "operation": "m4_stabilize"}],
        "skipped_operations": [],
    })
    submitted = client.post("/api/workbench/goals/submit", json={
        "session_id": session["session_id"], "evidence_id": evidence["evidence_id"],
        "goal": "unified_analysis", "objectives": ["plates"], "mode": "manual",
        "manual_steps": [{"module": "M5", "operation": "gamma", "enabled": True, "params": {"gamma": 1.3}}],
        "force_reprocess": True,
    })
    assert submitted.status_code == 200
    completed = _poll_job(client, submitted.json()["job_id"])
    assert completed["status"] == "FAILED"
    assert sha256_file(source) == before
