"""End-to-end verification tests for Pro Workbench Architecture: Tests A through K (no mocks)."""

from __future__ import annotations

from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient

from forensic_workbench.backend.job_manager import (
    _DB_LOCK as _JOBS_LOCK,
    _get_conn as _get_jobs_conn,
    recover_orphaned_jobs,
    safe_unload_models,
)
from forensic_workbench.backend.main import app


def _poll_job_until_done(client: TestClient, job_id: str, timeout_s: float = 45.0) -> tuple[dict, list[dict]]:
    snapshots: list[dict] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = client.get(f"/api/workbench/jobs/{job_id}")
        assert r.status_code == 200, r.text
        data = r.json()
        snapshots.append(data)
        if data["status"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return data, snapshots
        time.sleep(0.12)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s: last={snapshots[-1]}")


def test_pro_workbench_tests_a_through_k():
    with TestClient(app) as client:
        # Setup session + Video A (24 frames) + Video B (18 frames)
        sess = client.post(
            "/api/workbench/sessions",
            json={"session_name": "Arch Audit Suite", "case_label": "Case-A-K"},
        ).json()
        sid = sess["session_id"]

        ev_a = client.post(
            "/api/workbench/evidence/generate-synthetic",
            json={"session_id": sid, "scenario": "shake_grid", "num_frames": 24, "fps": 25},
        ).json()
        eid_a = ev_a["evidence_id"]

        ev_b = client.post(
            "/api/workbench/evidence/generate-synthetic",
            json={"session_id": sid, "scenario": "clean_static", "num_frames": 18, "fps": 25},
        ).json()
        eid_b = ev_b["evidence_id"]

        base_steps = [
            {"operation": "gamma", "params": {"gamma": 1.41}},
            {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}},
        ]

        # ── TEST A & TEST F: Initial run + Real monotonic 0-100% progress + Identical Reuse ──
        eval0 = client.post(
            "/api/workbench/results/check-config",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert eval0["match_status"] == "NOT_PROCESSED"

        sub1 = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert sub1["submission_status"] == "QUEUED"
        jid1 = sub1["job"]["job_id"]

        # Test K (Concurrent duplicate submission prevention): submit identical config while jid1 active or completing
        sub_dup = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        if sub_dup["submission_status"] == "ATTACHED_EXISTING_JOB":
            assert sub_dup["deduplicated"] is True
            assert sub_dup["job"]["job_id"] == jid1
        else:
            # If jid1 already finished inside milliseconds, duplicate reuses completed result
            assert sub_dup["reused"] is True

        final1, snaps1 = _poll_job_until_done(client, jid1)
        assert final1["status"] == "SUCCEEDED", final1
        assert final1["progress_pct"] == 100.0
        assert final1["result_id"]
        v1_id = final1["result_id"]

        # Verify monotonic progress (Test F): never goes backwards, never reaches 100 before terminal SUCCEEDED
        pcts = [s["progress_pct"] for s in snaps1]
        assert pcts == sorted(pcts), f"Non-monotonic progress observed: {pcts}"
        for s in snaps1[:-1]:
            if s["status"] != "SUCCEEDED":
                assert s["progress_pct"] < 100.0

        # Verify Test A reuse on identical settings (even with float representation 1.410)
        reuse_eval = client.post(
            "/api/workbench/results/check-config",
            json={
                "session_id": sid,
                "evidence_id": eid_a,
                "operation": "m5_video",
                "params": {"steps": [{"operation": "gamma", "params": {"gamma": 1.410}}, {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}}]},
                "scope_mode": "full_video",
            },
        ).json()
        assert reuse_eval["match_status"] == "ALREADY_PROCESSED"
        assert reuse_eval["matching_result"]["result_id"] == v1_id

        reuse_sub = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert reuse_sub["submission_status"] == "ALREADY_PROCESSED"
        assert reuse_sub["reused"] is True
        assert reuse_sub["job"] is None
        assert reuse_sub["result"]["result_id"] == v1_id

        # ── TEST B: Parameter Change & Revert -> Preserves v1 & v2, Revert Reuses v1 ──
        mod_steps = [{"operation": "gamma", "params": {"gamma": 1.82}}, {"operation": "clahe", "params": {"clip_limit": 2.5, "tile_size": 8}}]
        chg_eval = client.post(
            "/api/workbench/results/check-config",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": mod_steps}, "scope_mode": "full_video"},
        ).json()
        assert chg_eval["match_status"] == "SETTINGS_CHANGED"

        sub2 = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": mod_steps}, "scope_mode": "full_video"},
        ).json()
        assert sub2["submission_status"] == "QUEUED"
        final2, _ = _poll_job_until_done(client, sub2["job"]["job_id"])
        assert final2["status"] == "SUCCEEDED"
        v2_id = final2["result_id"]
        assert v2_id != v1_id

        vers = client.get(f"/api/workbench/results?session_id={sid}&evidence_id={eid_a}&operation=m5_video").json()["results"]
        assert len(vers) >= 2
        assert {v["version_label"] for v in vers} >= {"v1", "v2"}

        # Revert back to base_steps -> restores v1 match cleanly without reprocessing
        rev_eval = client.post(
            "/api/workbench/results/check-config",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert rev_eval["match_status"] == "ALREADY_PROCESSED"
        assert rev_eval["matching_result"]["result_id"] == v1_id

        # ── TEST G: Multiple-Video Isolation ──
        eval_b = client.post(
            "/api/workbench/results/check-config",
            json={"session_id": sid, "evidence_id": eid_b, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert eval_b["match_status"] == "NOT_PROCESSED"

        # ── TEST H: Scope Separation (single_frame vs frame_range vs full_video) ──
        p_single = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_preview", "params": {"frame_index": 0, "steps": base_steps}, "scope_mode": "single_frame"},
        ).json()
        f_single, _ = _poll_job_until_done(client, p_single["job"]["job_id"])
        assert f_single["status"] == "SUCCEEDED"

        p_range = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"start_frame": 0, "end_frame": 8, "steps": base_steps}, "scope_mode": "frame_range"},
        ).json()
        f_range, _ = _poll_job_until_done(client, p_range["job"]["job_id"])
        assert f_range["status"] == "SUCCEEDED"
        assert f_range["result"]["scope"] == "frame_range"
        assert f_single["result"]["scope"] == "single_frame"
        assert final1["result"]["scope"] == "full_video"
        assert len({f_single["result"]["config_fingerprint"], f_range["result"]["config_fingerprint"], final1["result"]["config_fingerprint"]}) == 3

        # ── TEST C & TEST E: Long-Running Navigation Survival + Concurrent Multitasking Queueing ──
        sub_m7 = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m7_analyze", "params": {"model_id": "yolox_nano", "start_frame": 0, "end_frame": 12}, "scope_mode": "frame_range"},
        ).json()
        sub_m8 = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m8_alpr", "params": {"start_frame": 0, "end_frame": 10}, "scope_mode": "frame_range"},
        ).json()
        sub_m1 = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m1_format_check", "params": {}},
        ).json()

        # Verify workspace context switching across modules preserves job IDs seamlessly (Test C)
        client.post("/api/workbench/context", json={"active_workspace": "restore", "active_restore_tab": "visibility", "current_frame": 7})
        client.post("/api/workbench/context", json={"active_workspace": "analyze", "active_analyze_tab": "m9"})
        ctx_saved = client.get("/api/workbench/context").json()["context"]
        assert ctx_saved["active_workspace"] == "analyze"
        assert ctx_saved["current_frame"] == 7

        # While M7/M8 are active, light M1 should complete without starvation and active models protected
        m1_done, _ = _poll_job_until_done(client, sub_m1["job"]["job_id"])
        assert m1_done["status"] == "SUCCEEDED"
        m7_done, _ = _poll_job_until_done(client, sub_m7["job"]["job_id"])
        assert m7_done["status"] == "SUCCEEDED"
        m8_done, _ = _poll_job_until_done(client, sub_m8["job"]["job_id"])
        assert m8_done["status"] == "SUCCEEDED"

        # ── TEST D: Orphaned Job Restart Recovery (No Phantom Active Jobs) ──
        orphan_id = f"job_orphan_{uuid.uuid4().hex[:8]}"
        with _JOBS_LOCK:
            with _get_jobs_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO workbench_jobs (
                        job_id, session_id, evidence_id, source_sha256, input_artifact_id, input_sha256, input_path, input_label,
                        config_fingerprint, module, operation, display_name, scope, scope_summary, frame_range_json,
                        roi_json, selected_track, model_id, model_weight_hash, runtime, version_tag, seed, determinism_mode,
                        normalized_params_json, spec_json, status, stage, progress_pct,
                        frames_processed, frames_accepted, frames_rejected, frames_failed, frames_total,
                        elapsed_sec, fps, eta_sec, rss_mb, concurrency_class, queue_reason, worker_mode,
                        result_id, error_message, cancel_requested, created_utc, started_utc, completed_utc, updated_utc
                    ) VALUES (
                        ?, ?, ?, 'deadbeef', NULL, 'deadbeef', 'missing.mp4', 'Original',
                        ?, 'M5', 'm5_video', 'Orphan Test', 'full_video', 'Full', '{}',
                        NULL, NULL, NULL, NULL, 'cpu', '1.0', NULL, 'D0', '{}', '{}',
                        'PROCESSING', 'Running before simulated restart', 42.0,
                        10, 10, 0, 0, 24, 1.0, 10.0, 1.4, 250.0, 'heavy', '', 'backend_thread_pool',
                        NULL, NULL, 0, '2026-12-05T00:00:00Z', '2026-12-05T00:00:00Z', NULL, '2026-12-05T00:00:00Z'
                    )
                    """,
                    (orphan_id, sid, eid_a, f"fp_{orphan_id}"),
                )
                conn.commit()
        recovered = recover_orphaned_jobs()
        assert recovered >= 1
        orphan_row = client.get(f"/api/workbench/jobs/{orphan_id}").json()
        assert orphan_row["status"] == "INTERRUPTED"

        # ── Derived Artifact Chaining ("Use as input": M5 v2 -> M6 detail restoration) ──
        chain_sub = client.post(
            "/api/workbench/jobs/submit",
            json={
                "session_id": sid,
                "evidence_id": eid_a,
                "operation": "m6_video",
                "params": {"start_frame": 0, "end_frame": 6, "steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}]},
                "scope_mode": "frame_range",
                "input_artifact_id": v2_id,
            },
        ).json()
        chain_done, _ = _poll_job_until_done(client, chain_sub["job"]["job_id"])
        assert chain_done["status"] == "SUCCEEDED"
        assert chain_done["result"]["input_artifact_id"] == v2_id
        assert len(chain_done["result"]["provenance"]["upstream_chain"]) >= 1

        # ── TEST I: Deleted / Corrupted Derived Artifact Invalidates Reuse Cleanly ──
        v1_vid_path = Path(reuse_sub["result"]["primary_video_path"])
        assert v1_vid_path.is_file()
        v1_vid_path.unlink()

        broken_eval = client.post(
            "/api/workbench/results/check-config",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m5_video", "params": {"steps": base_steps}, "scope_mode": "full_video"},
        ).json()
        assert broken_eval["match_status"] == "RESULT_UNAVAILABLE"

        # ── TEST J: Explicit Cancellation Does Not Save Partial Result ──
        sub_cancel = client.post(
            "/api/workbench/jobs/submit",
            json={"session_id": sid, "evidence_id": eid_a, "operation": "m6_video", "params": {"steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}]}, "scope_mode": "full_video"},
        ).json()
        cjid = sub_cancel["job"]["job_id"]
        client.post(f"/api/workbench/jobs/{cjid}/cancel")
        c_done, _ = _poll_job_until_done(client, cjid)
        assert c_done["status"] in ("CANCELLED", "SUCCEEDED")
        if c_done["status"] == "CANCELLED":
            assert c_done["result_id"] is None
            assert c_done["progress_pct"] < 100.0

        # Active model unload API reports idle safely
        unld = safe_unload_models()
        assert unld["status"] in ("UNLOADED", "PARTIAL")

        # Cleanup synthetic summary check
        summary = client.get(f"/api/workbench/evidence/{sid}/{eid_a}/status-summary").json()
        assert summary["total_results"] >= 4
        assert len(summary["derived_inputs"]) >= 1
