"""Phase 7A verification: sequential non-destructive lineage, FFV1 chaining, and upstream invalidation."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

import pytest
from fastapi.testclient import TestClient

from forensic_workbench.adapters.media_proxy import generate_synthetic_workbench_clip


def _poll_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/workbench/jobs/{job_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("SUCCEEDED", "FAILED", "CANCELLED", "PARTIAL_FAILURE"):
            return body
        time.sleep(0.35)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_sequential_ffv1_chaining_invalidation_and_overlay_guard(client: TestClient):
    clip = generate_synthetic_workbench_clip("shake_grid", num_frames=18, fps=10.0)
    assert clip.is_file()

    # 1. Create session & import Source V0
    s_res = client.post("/api/workbench/sessions", json={"session_name": "Phase 7A Lineage Test"})
    assert s_res.status_code == 200
    session_id = s_res.json()["session_id"]

    imp_res = client.post(
        "/api/workbench/evidence/import",
        json={"session_id": session_id, "file_path": str(clip)},
    )
    assert imp_res.status_code == 200
    ev = imp_res.json()
    evidence_id = ev["evidence_id"]

    # 2. M5 V1 on V0 (export_formats=None -> exports both H264 MP4 + lossless FFV1 MKV)
    j1_res = client.post(
        "/api/workbench/jobs/submit",
        json={
            "session_id": session_id,
            "evidence_id": evidence_id,
            "operation": "m5_video",
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 11, "steps": [{"operation": "gamma", "params": {"gamma": 1.25}}]},
            "force_reprocess": True,
        },
    )
    assert j1_res.status_code == 200
    j1_done = _poll_job(client, j1_res.json()["job"]["job_id"])
    assert j1_done["status"] == "SUCCEEDED", j1_done
    m5_v1_id = j1_done["result"]["result_id"]
    m5_arts = j1_done["result"]["output_artifacts"]
    assert any(str(a.get("path", "")).lower().endswith(".mkv") for a in m5_arts), f"Expected lossless FFV1 MKV intermediate: {m5_arts}"
    assert any(str(a.get("path", "")).lower().endswith(".mp4") for a in m5_arts)

    # 3. M6 V1 chained onto M5 V1 -> backend resolve_input_source MUST receive the lossless .mkv intermediate, not .mp4!
    j2_res = client.post(
        "/api/workbench/jobs/submit",
        json={
            "session_id": session_id,
            "evidence_id": evidence_id,
            "operation": "m6_video",
            "input_artifact_id": m5_v1_id,
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 11, "steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.4}}]},
            "force_reprocess": True,
        },
    )
    assert j2_res.status_code == 200
    j2_done = _poll_job(client, j2_res.json()["job"]["job_id"])
    assert j2_done["status"] == "SUCCEEDED", j2_done
    m6_res = j2_done["result"]
    m6_v1_id = m6_res["result_id"]
    assert m6_res["input_artifact_id"] == m5_v1_id
    assert str(m6_res["input_path"]).lower().endswith(".mkv"), f"Expected M6 to chain from M5 lossless FFV1 MKV, got {m6_res['input_path']}"

    # 4. M7 analysis chained onto M6 V1 -> MUST run on clean M6 .mkv, and M7 overlay MP4 MUST be blocked from downstream chaining
    j3_res = client.post(
        "/api/workbench/jobs/submit",
        json={
            "session_id": session_id,
            "evidence_id": evidence_id,
            "operation": "m7_analyze",
            "input_artifact_id": m6_v1_id,
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 8, "sample_stride": 4, "conf_threshold": 0.35},
            "force_reprocess": True,
        },
    )
    assert j3_res.status_code == 200
    j3_done = _poll_job(client, j3_res.json()["job"]["job_id"])
    assert j3_done["status"] == "SUCCEEDED", j3_done
    m7_v1_id = j3_done["result"]["result_id"]
    assert str(j3_done["result"]["input_path"]).lower().endswith(".mkv")

    # Attempting to feed annotated M7 output into downstream M8 MUST fail with 400!
    bad_chain = client.post(
        "/api/workbench/jobs/submit",
        json={
            "session_id": session_id,
            "evidence_id": evidence_id,
            "operation": "m8_find_plates",
            "input_artifact_id": m7_v1_id,
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 8, "sample_stride": 4},
        },
    )
    assert bad_chain.status_code == 400
    assert "cannot be fed into downstream" in bad_chain.json()["detail"].lower()

    # Check derived_inputs excludes m7_analyze!
    summary = client.get(f"/api/workbench/evidence/{session_id}/{evidence_id}/status-summary").json()
    derived_ops = {d["operation"] for d in summary["derived_inputs"]}
    assert "m5_video" in derived_ops
    assert "m6_video" in derived_ops
    assert "m7_analyze" not in derived_ops

    # 5. Re-run M5 under Source V0 with changed parameter -> older M5 V1 and children (M6 V1, M7 V1) MUST become outdated=True while preserved!
    j1b_res = client.post(
        "/api/workbench/jobs/submit",
        json={
            "session_id": session_id,
            "evidence_id": evidence_id,
            "operation": "m5_video",
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 11, "steps": [{"operation": "gamma", "params": {"gamma": 1.45}}]},
            "force_reprocess": True,
        },
    )
    assert j1b_res.status_code == 200
    j1b_done = _poll_job(client, j1b_res.json()["job"]["job_id"])
    assert j1b_done["status"] == "SUCCEEDED"
    m5_v2_id = j1b_done["result"]["result_id"]

    lineage_res = client.get(f"/api/workbench/lineage/{session_id}/{evidence_id}")
    assert lineage_res.status_code == 200
    lineage = lineage_res.json()
    by_id = {n["node_id"]: n for n in lineage["nodes"]}
    assert by_id[m5_v1_id]["outdated"] is True
    assert by_id[m5_v1_id]["superseded_by_result_id"] == m5_v2_id
    assert by_id[m6_v1_id]["outdated"] is True
    assert by_id[m7_v1_id]["outdated"] is True
    assert by_id[m5_v2_id]["outdated"] is False
    assert lineage["active_input_artifact_id"] == m5_v2_id
