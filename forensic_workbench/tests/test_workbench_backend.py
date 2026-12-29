"""Integration and negative tests for PS-09 Forensic Workbench backend & adapters."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import httpx
import pytest

from forensic_workbench.backend.main import app


class _ASGIClient:
    def request(self, method: str, url: str, **kwargs):
        async def _send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8765",
            ) as client:
                return await client.request(method, url, **kwargs)

        if sys.platform != "win32":
            return asyncio.run(_send())

        class _ImmediateSelector:
            def select(self, timeout=None):
                if timeout is None or timeout > 0:
                    time.sleep(0.002 if timeout is None else min(timeout, 0.005))
                return []

            def get_map(self):
                return {}

            def close(self):
                return None

        class _Loop(asyncio.SelectorEventLoop):
            def __init__(self):
                super().__init__(selector=_ImmediateSelector())

            def _make_self_pipe(self):
                self._ssock = None
                self._csock = None
                self._internal_fds = 0

            def _write_to_self(self):
                return None

            def _close_self_pipe(self):
                return None

        loop = _Loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(_send())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def get(self, url: str, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self.request("POST", url, **kwargs)


client = _ASGIClient()


def test_workbench_health_overview_m0_m4_roadmap_and_reports():
    assert client.get("/api/workbench/health").status_code == 200
    ov = client.get("/api/workbench/overview")
    assert ov.status_code == 200
    assert {m["id"] for m in ov.json()["modules"]} == {"M0", "M1", "M2", "M3", "M4"}

    m0 = client.get("/api/workbench/m0/environment")
    assert m0.status_code == 200
    assert m0.json()["binaries"]["ffmpeg"]["available"] is True

    m3_ops = client.get("/api/workbench/m3/operations")
    assert m3_ops.status_code == 200
    assert any(op["name"] == "clahe_gamma" for op in m3_ops.json()["operations"])

    roadmap = client.get("/api/workbench/m4/roadmap")
    assert roadmap.status_code == 200
    assert len(roadmap.json()["phases"]) == 14  # P0 through P13

    p3 = client.get("/api/workbench/m4/p3/songdo")
    assert p3.status_code == 200
    assert p3.json()["formal_verdict"] == "NO-GO"
    assert len(p3.json()["failed_pairs_4_of_72"]) == 4

    reps = client.get("/api/workbench/reports")
    assert reps.status_code == 200
    assert len(reps.json()["reports"]) >= 10


def test_workbench_full_workflow_m1_to_m4_and_negative_cases(tmp_path):
    # 1. Create demonstration session
    sess_res = client.post("/api/workbench/sessions", json={"session_name": "Test Audit Session"})
    assert sess_res.status_code == 200
    sid = sess_res.json()["session_id"]

    # 2. Generate synthetic video cleanly inside workbench workspace
    syn_res = client.post(
        "/api/workbench/evidence/generate-synthetic",
        json={"session_id": sid, "scenario": "shake_grid", "num_frames": 10, "fps": 25.0},
    )
    assert syn_res.status_code == 200, syn_res.text
    ev = syn_res.json()
    eid = ev["evidence_id"]
    orig_sha = ev["sha256"]

    # 3. Extract frame & export derived snapshot + annotation
    fr_res = client.get(f"/api/workbench/evidence/{sid}/{eid}/frame/0")
    assert fr_res.status_code == 200
    snap_res = client.post(
        "/api/workbench/tools/export-snapshot",
        json={"session_id": sid, "evidence_id": eid, "source_image_url": fr_res.json()["url"], "label": "frame0", "frame_index": 0},
    )
    assert snap_res.status_code == 200

    ann_res = client.post(
        "/api/workbench/annotations",
        json={"session_id": sid, "evidence_id": eid, "frame_index": 0, "note": "Synthetic check"},
    )
    assert ann_res.status_code == 200

    # 4. M1 inspection (read-only + disposable intake) & fail-closed on unsupported garbage file
    m1_ok = client.post("/api/workbench/m1/analyze", json={"session_id": sid, "evidence_id": eid, "run_disposable_intake": True})
    assert m1_ok.status_code == 200, m1_ok.text
    assert m1_ok.json()["accepted"] is True
    assert m1_ok.json()["source_preserved"] is True
    assert m1_ok.json()["disposable_intake"]["chain_root"]

    bad_file = tmp_path / "unsupported_fake.bin"
    bad_file.write_bytes(b"NOT_A_VALID_CCTV_FORMAT_0123456789")
    bad_imp = client.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(bad_file)})
    assert bad_imp.status_code == 200
    m1_bad = client.post("/api/workbench/m1/analyze", json={"session_id": sid, "evidence_id": bad_imp.json()["evidence_id"]})
    assert m1_bad.status_code == 200
    assert m1_bad.json()["accepted"] is False
    assert m1_bad.json()["rejection_reason"]

    # 5. M2 create & verify disposable bundle + independent recompute
    m2_res = client.post("/api/workbench/m2/verify-bundle", json={"session_id": sid, "evidence_id": eid})
    assert m2_res.status_code == 200, m2_res.text
    assert m2_res.json()["verifier_result"]["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert m2_res.json()["independent_recompute_ok"] is True

    # 6. M3 single operation, pixel diff, and LEAD rejection in evidentiary tier
    m3_ok = client.post(
        "/api/workbench/m3/execute",
        json={"session_id": sid, "evidence_id": eid, "operation": "clahe_gamma", "params": {"clip_limit": 2.5, "gamma": 1.2, "tile_size": 8}, "tier": "evidentiary", "max_frames": 4},
    )
    assert m3_ok.status_code == 200, m3_ok.text
    diff_res = client.post(
        "/api/workbench/tools/pixel-diff",
        json={"image_a_url": m3_ok.json()["original_image"]["url"], "image_b_url": m3_ok.json()["processed_image"]["url"]},
    )
    assert diff_res.status_code == 200
    assert diff_res.json()["max_abs_diff"] > 0

    m3_lead_reject = client.post(
        "/api/workbench/m3/execute",
        json={"session_id": sid, "evidence_id": eid, "operation": "lead_generative_sr_stub", "params": {"scale": 2}, "tier": "evidentiary", "max_frames": 2},
    )
    assert m3_lead_reject.status_code == 400

    # 7. M4 P1, P2, P4, P5, P6, P7 live execution checks
    p1 = client.post("/api/workbench/m4/p1/transform", json={"use_synthetic": True, "tx": 10.0, "ty": -5.0, "angle_deg": 2.0})
    assert p1.status_code == 200 and p1.json()["round_trip_max_error_px"] < 0.01

    p2 = client.post("/api/workbench/m4/p2/register", json={"use_synthetic": True, "detector": "sift"})
    assert p2.status_code == 200 and p2.json()["status"] == "ESTIMATED"

    p4 = client.post("/api/workbench/m4/p4/evaluate", json={"use_synthetic": True, "force_wrong_estimate": True})
    assert p4.status_code == 200 and p4.json()["reliable"] is False

    p5 = client.post("/api/workbench/m4/p5/temporal", json={"session_id": sid, "evidence_id": eid, "max_frames": 8})
    assert p5.status_code == 200 and p5.json()["frames_analyzed"] == 8

    p6 = client.post("/api/workbench/m4/p6/stabilize", json={"session_id": sid, "evidence_id": eid, "max_frames": 6})
    assert p6.status_code == 200 and p6.json()["frames_total"] == 6

    p7 = client.post("/api/workbench/m4/p7/interlace", json={"session_id": sid, "evidence_id": eid, "frame_index": 0, "declared_order": "tff"})
    assert p7.status_code == 200 and p7.json()["order_status"] == "DECLARED_NOT_INDEPENDENTLY_VERIFIED"

    # 8. Preservation & source integrity
    assert client.get("/api/workbench/diagnostics/preservation").json()["intact"] is True
    from forensic_workbench.adapters.media_proxy import sha256_file
    assert sha256_file(Path(ev["source_path"])) == orig_sha
