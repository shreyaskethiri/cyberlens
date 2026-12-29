"""Integration tests verifying Stage 3 & Stage 4 CyberLens fixes (no mocks)."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

from forensic_workbench.backend.main import app


def test_m2_recompute_and_reports_and_model_hub_m10():
    with TestClient(app) as client:
        # 1. Unified Model Hub includes M10 alongside M5-M9
        hub = client.get("/api/workbench/models?check_hash=true").json()
        assert "M10" in hub["by_module"]
        assert hub["by_module"]["M10"] == 3
        m10_models = [m for m in hub["models"] if m["module"] == "M10"]
        osnet = next(m for m in m10_models if m["model_id"] == "osnet_ain_x1_0_vehicle_reid")
        assert osnet["exists"] is True
        assert osnet["verified"] is True
        assert osnet["is_biometric_identity"] is False

        un = client.post("/api/workbench/models/unload", json={"target_module": "M10"})
        assert un.status_code == 200
        assert un.json()["status"] in ("UNLOADED", "DEFERRED_ACTIVE_JOB")

        # 2. Reports listing gracefully handles excluded reports/ directory
        rep_list = client.get("/api/workbench/reports").json()["reports"]
        avail = [r for r in rep_list if r.get("exists")]
        assert len(avail) >= 5
        first_read = client.get("/api/workbench/reports/read", params={"path": avail[0]["relative_path"]})
        assert first_read.status_code == 200
        assert len(first_read.json()["content"]) > 50

        pres = client.get("/api/workbench/diagnostics/preservation").json()
        assert pres["present_checked_count"] > 200
        assert "excluded_distribution_count" in pres

        # 3. Create session, generate synthetic video, run M1 + M2 (verifies packet recompute!)
        sess = client.post(
            "/api/workbench/sessions",
            json={"session_name": "AuditFixTest", "case_label": "AF-1"},
        ).json()
        sid = sess["session_id"]
        ev = client.post(
            "/api/workbench/evidence/generate-synthetic",
            json={"session_id": sid, "scenario": "shake_grid", "num_frames": 10, "fps": 25},
        ).json()
        eid = ev["evidence_id"]

        r1 = client.post("/api/workbench/m1/analyze", json={"session_id": sid, "evidence_id": eid, "run_disposable_intake": False})
        assert r1.status_code == 200
        assert r1.json()["accepted"] is True

        r2 = client.post("/api/workbench/m2/verify-bundle", json={"session_id": sid, "evidence_id": eid})
        assert r2.status_code == 200
        m2_body = r2.json()
        assert m2_body["verifier_result"]["verdict"] in ("VERIFIED", "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT", "TIMESTAMP_NOT_INDEPENDENT")
        assert m2_body["independent_recompute_ok"] is True
        assert m2_body["independent_recompute"]["parsed"]["packet_mismatch_count"] == 0

        # 4. Annotations create / list / delete
        ann_res = client.post(
            "/api/workbench/annotations",
            json={
                "session_id": sid,
                "evidence_id": eid,
                "frame_index": 3,
                "note": "Vehicle enters frame <script>alert(1)</script>",
                "author": "QA Reviewer",
            },
        )
        assert ann_res.status_code == 200
        ann_id = ann_res.json()["annotation_id"]

        ann_list = client.get("/api/workbench/annotations", params={"session_id": sid, "evidence_id": eid}).json()["annotations"]
        assert any(a["annotation_id"] == ann_id for a in ann_list)

        # 5. M10 Category B offline guard
        sync_res = client.post(f"/api/workbench/m10/sessions/{sid}/sync")
        assert sync_res.status_code == 200
        bad_m10 = client.post(
            f"/api/workbench/m10/sessions/{sid}/run",
            json={"profile": "maximum_recovery", "background": True},
        )
        assert bad_m10.status_code == 400
        assert "not installed offline" in bad_m10.json()["detail"].lower()

        # 6. Consolidated M1-M10 Case Summary Export (JSON, MD, HTML) + Sec 63 disclaimer
        s_json = client.get(f"/api/workbench/sessions/{sid}/summary").json()
        assert s_json["official_bsa_sec_63_certificate"] is False
        assert "NOT AN OFFICIAL BSA 2023 SECTION 63" in s_json["disclaimer"]
        assert len(s_json["evidence_items"]) == 1
        assert s_json["evidence_items"][0]["m1_latest"] is not None
        assert s_json["evidence_items"][0]["m2_latest"] is not None
        assert s_json["evidence_items"][0]["m2_latest"]["findings"]["independent_recompute_ok"] is True
        assert len(s_json["annotations"]) == 1

        exp_md = client.get(f"/api/workbench/sessions/{sid}/export-summary?fmt=md")
        assert exp_md.status_code == 200
        assert "NOT AN OFFICIAL BSA 2023 SECTION 63" in exp_md.text
        assert "Vehicle enters frame" in exp_md.text

        exp_html = client.get(f"/api/workbench/sessions/{sid}/export-summary?fmt=html")
        assert exp_html.status_code == 200
        assert "NOT AN OFFICIAL BSA 2023 SECTION 63" in exp_html.text
        assert "<script>alert(1)</script>" not in exp_html.text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in exp_html.text

        del_res = client.delete(f"/api/workbench/annotations/{ann_id}")
        assert del_res.status_code == 200


def test_m10_collect_precomputed_unified_goal_and_m8_goal_results(tmp_path):
    from forensic_workbench.adapters.m10_adapter import collect_precomputed_m7_m8_for_case, sync_workbench_session_to_m10
    from forensic_workbench.backend.job_manager import record_sync_result

    with TestClient(app) as client:
        sess = client.post("/api/workbench/sessions", json={"session_name": "M10GoalReuse"}).json()
        sid = sess["session_id"]
        ev = client.post(
            "/api/workbench/evidence/generate-synthetic",
            json={"session_id": sid, "scenario": "clean_static", "num_frames": 8, "fps": 25},
        ).json()
        eid = ev["evidence_id"]

        record_sync_result(
            sid,
            eid,
            "unified_goal",
            {"objectives": ["objects_people", "plates"], "mode": "automatic"},
            {
                "objects_people_result": {"tracks": [{"track_id": 1, "class_name": "car"}]},
                "m8_result": {"observations": [{"best_text": "TN09AB1234", "frame_index": 0}]},
            },
            10.0,
        )
        sync_workbench_session_to_m10(sid)
        pre_m7, pre_m8 = collect_precomputed_m7_m8_for_case(sid)
        rec_id = f"rec_wb_{eid}"
        assert rec_id in pre_m7 and pre_m7[rec_id]["tracks"][0]["class_name"] == "car"
        assert rec_id in pre_m8 and pre_m8[rec_id]["observations"][0]["best_text"] == "TN09AB1234"


def test_synchronizer_has_no_z_drive_fallback():
    src = Path(r"D:\CYBERLENS_WORK\CYBERLENS_PROJECT\m10_standalone\clock\synchronizer.py").read_text(encoding="utf-8")
    assert "Z:\\" not in src
