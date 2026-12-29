"""Integration tests for M10 mounted inside PS-09 Forensic Workbench & Protected Baseline Check."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from forensic_workbench.adapters.reports_adapter import verify_protected_preservation
from forensic_workbench.backend.main import app


def test_m10_workbench_routes_and_protected_preservation(tmp_path: Path):
    client = TestClient(app)

    # 1. Protected baseline preservation check (must remain 0 modified protected files)
    pres = verify_protected_preservation()
    assert pres["modified_count"] == 0, f"Protected files modified: {pres}"

    # 2. M10 capabilities & biometric guardrails
    caps = client.get("/api/workbench/m10/capabilities")
    assert caps.status_code == 200
    caps_data = caps.json()
    assert caps_data["biometric_guardrails"]["vehicle_reid_only"] is True
    assert caps_data["biometric_guardrails"]["person_reid_implemented"] is False

    # 3. Create transient session, register 2 cameras & topology, check overview & timeline
    sess_res = client.post(
        "/api/workbench/sessions",
        json={"session_name": "M10 Workbench Pytest Session", "case_label": "M10-TEST", "notes": "automated integration check"},
    )
    assert sess_res.status_code == 200
    sid = sess_res.json()["session_id"]

    sync_res = client.post(f"/api/workbench/m10/sessions/{sid}/sync")
    assert sync_res.status_code == 200

    c1 = client.post(f"/api/workbench/m10/sessions/{sid}/cameras", json={"name": "Entrance Cam", "location_label": "North"}).json()["camera"]
    c2 = client.post(f"/api/workbench/m10/sessions/{sid}/cameras", json={"name": "Exit Cam", "location_label": "South"}).json()["camera"]
    topo = client.post(
        f"/api/workbench/m10/sessions/{sid}/topology",
        json={"from_camera_id": c1["camera_id"], "to_camera_id": c2["camera_id"], "min_travel_seconds": 3, "max_travel_seconds": 30},
    )
    assert topo.status_code == 200

    # Sync real local fixture clip from project disk cleanly read-only
    from m10_standalone.tests.test_m10_standalone import _make_synthetic_camera_video
    v1 = tmp_path / "wb_cam1.mp4"
    v2 = tmp_path / "wb_cam2.mp4"
    _make_synthetic_camera_video(v1, 25.0, 10, 320, 240, [])
    _make_synthetic_camera_video(v2, 25.0, 10, 320, 240, [])

    r1 = client.post(f"/api/workbench/m10/sessions/{sid}/recordings", json={"camera_id": c1["camera_id"], "file_path": str(v1), "recording_start_iso": "2026-12-05T12:00:00Z"})
    r2 = client.post(f"/api/workbench/m10/sessions/{sid}/recordings", json={"camera_id": c2["camera_id"], "file_path": str(v2), "recording_start_iso": "2026-12-05T12:00:05Z"})
    assert r1.status_code == 200 and r2.status_code == 200

    # Run background job & verify clean status polling
    run_res = client.post(
        f"/api/workbench/m10/sessions/{sid}/run",
        json={"profile": "fast", "detector_id": "yolox_nano", "background": True, "sample_stride": 5},
    )
    assert run_res.status_code == 200
    jid = run_res.json()["job"]["job_id"]
    for _ in range(125):
        st = client.get(f"/api/workbench/m10/jobs/{jid}").json()["job"]
        if st["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(0.2)
    assert st["status"] == "COMPLETED", f"Unexpected job status: {st}"
    assert st["progress_pct"] == 100

    ov = client.get(f"/api/workbench/m10/sessions/{sid}/overview").json()
    assert len(ov["cameras"]) == 2 and len(ov["recordings"]) == 2
