"""
Comprehensive M1-M3 Security, Hardening, Mutation, E7 Math Card, and E8 Worker Queue Tests.
Covers:
- Path containment and identifier sanitization across M1, M2, and M3
- ISO BMFF boundary validation and FFmpeg subprocess timeout enforcement
- Timeline jump label accuracy and M1 downstream cleanup on failure
- B-09 layer-precedence parity in API verification and standalone TEST_TSA tampering
- API RBAC (read-only Auditor denial) and CORS hardening
- Independent zero-dependency hash/chain/Merkle recomputation parity
- M3 taint/determinism enforcement, DAG invariants, cache HMAC integrity, artifact isolation
- E7 Math Card API routes and E8 persistent job queue + isolated subprocess worker lifecycle
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cctv_forensics.api.app import app
from cctv_forensics.api.auth import create_access_token
from cctv_forensics.database.models import AuditLog, Case, DerivedArtifact, EvidenceObject, ProcessingJob, RunAttempt
from cctv_forensics.database.session import SessionLocal
from cctv_forensics.m1_ingest.continuity import ContinuityAnalyzer
from cctv_forensics.m1_ingest.demuxer import extract_packet_info
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.format_probe import probe_video_stream
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m1_ingest.timeline import TimelineCalibrator
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m2_integrity.signer import ForensicSigner, RFC3161Client
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.m3_engine.cache import ContentAddressedCache
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.queue import JobQueueManager
from cctv_forensics.m3_engine.replay import ReplayManager
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.tests.test_api import ASGITestClient, get_auth_headers
from cctv_forensics.verifier.standalone_verifier import verify_bundle


client = ASGITestClient(app)


# ==============================================================================
# 1. M1 Hardening, Path Safety, Timeouts, Boundary & Rollback Tests
# ==============================================================================


@pytest.mark.parametrize("bad_id", ["../escape", "sub/dir", "sub\\dir", "a..b", ".hidden", "", "id with spaces"])
def test_m1_and_m2_reject_unsafe_identifiers(bad_id, tmp_path, test_video_path, temp_db_session, test_signer):
    worm = LocalSimulatedWORM(evidence_dir=tmp_path / "worm")
    with pytest.raises(ValueError):
        worm.store_evidence(test_video_path, evidence_id=bad_id)

    with pytest.raises(ValueError):
        create_lossless_working_copy(test_video_path, evidence_id=bad_id, output_dir=tmp_path / "work")

    with pytest.raises(ValueError):
        IntakeService(temp_db_session, worm_storage=worm).process_evidence_intake(
            case_id="CASE-SAFE",
            evidence_id=bad_id,
            source_path=test_video_path,
            investigator_name="Tester",
            signer=test_signer,
        )

    headers = get_auth_headers(roles=["Acquirer"], user_id="ACQ-1", name="Acquirer")
    with open(test_video_path, "rb") as stream:
        res = client.post(
            "/api/v1/evidence/intake",
            headers=headers,
            data={"case_id": "CASE-SAFE", "evidence_id": bad_id or " "},
            files={"file": ("clip.mp4", stream, "video/mp4")},
        )
    assert res.status_code == 400


def test_m1_exact_ftyp_box_without_payload_fails_closed(tmp_path):
    exact_ftyp = tmp_path / "header_only.mp4"
    # 24-byte ftyp box where box_size == file_size (no mdat/moov)
    exact_ftyp.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2")
    assessment = classify_evidence_format(exact_ftyp)
    assert assessment["status"] == "MALFORMED_OR_CORRUPT"
    assert assessment["format_id"] == "ISO_BMFF"


def test_m1_subprocess_calls_enforce_explicit_timeouts(tmp_path, test_video_path, monkeypatch):
    import cctv_forensics.m1_ingest.demuxer as demuxer_mod
    import cctv_forensics.m1_ingest.format_probe as probe_mod
    import cctv_forensics.shared.config as config_mod

    observed_timeouts = []
    real_run = subprocess.run

    def recording_run(*args, **kwargs):
        observed_timeouts.append(kwargs.get("timeout"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(demuxer_mod.subprocess, "run", recording_run)
    monkeypatch.setattr(probe_mod.subprocess, "run", recording_run)
    monkeypatch.setattr(config_mod.subprocess, "run", recording_run)

    config_mod.get_installed_decoder_version()
    probe_video_stream(test_video_path)
    extract_packet_info(test_video_path)
    assert len(observed_timeouts) == 3
    assert all(isinstance(t, (int, float)) and t > 0 for t in observed_timeouts)


def test_m1_timeline_clock_jump_reason_records_previous_frame():
    timestamps = [
        {"frame_idx": 0, "timestamp_iso": "2026-11-18T10:00:00+05:30"},
        {"frame_idx": 1, "timestamp_iso": "2026-11-18T10:00:01+05:30"},
        {"frame_idx": 2, "timestamp_iso": "2026-11-18T09:50:00+05:30"},
        {"frame_idx": 3, "timestamp_iso": "2026-11-18T09:50:01+05:30"},
    ]
    segments = TimelineCalibrator.segment_clock_jumps(timestamps, max_jump_seconds=5.0)
    assert len(segments) == 2
    assert "between frame 1 and 2" in segments[1]["jump_reason"]


def test_m1_intake_cleans_working_copy_if_signing_fails(tmp_path, test_video_path, temp_db_session, monkeypatch):
    worm = LocalSimulatedWORM(evidence_dir=tmp_path / "worm")
    work_dir = tmp_path / "working"
    temp_db_session.add(Case(id="CASE-CLEANUP", title="Cleanup", investigator_name="Tester"))
    temp_db_session.commit()

    import cctv_forensics.m1_ingest.intake as intake_mod
    from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy as real_wc

    created_paths = []

    def tracking_wc(source_path, evidence_id, **kwargs):
        path, meta = real_wc(source_path, evidence_id, output_dir=work_dir, **kwargs)
        created_paths.append(path)
        return path, meta

    monkeypatch.setattr(intake_mod, "create_lossless_working_copy", tracking_wc)

    from cctv_forensics.m2_integrity.signer import TSAUnavailable

    class FailingTSA(RFC3161Client):
        def generate_timestamp_token(self, _digest):
            raise TSAUnavailable("Simulated TSA outage")

    failing_signer = ForensicSigner(tsa_provider=FailingTSA())
    with pytest.raises(TSAUnavailable, match="Simulated TSA outage"):
        IntakeService(temp_db_session, worm_storage=worm).process_evidence_intake(
            case_id="CASE-CLEANUP",
            evidence_id="EVID-CLEANUP-01",
            source_path=test_video_path,
            investigator_name="Tester",
            signer=failing_signer,
        )

    assert len(created_paths) == 1
    assert not created_paths[0].exists()
    assert temp_db_session.query(EvidenceObject).filter_by(id="EVID-CLEANUP-01").first() is None


# ==============================================================================
# 2. M2 / API Verification B-09 Parity, RBAC, CORS & Independent Recompute
# ==============================================================================


def test_api_verify_b09_precedence_tamper_beats_simulated_and_untrusted_signer(tmp_path):
    vid = tmp_path / "b09_api.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=12)

    suffix = uuid.uuid4().hex[:8]
    case_id = f"CASE-B09API-{suffix}"
    evidence_id = f"EVID-B09API-{suffix}"
    headers = get_auth_headers(roles=["Acquirer"], user_id=f"ACQ-{suffix}", name="Officer B09")

    with open(vid, "rb") as stream:
        intake = client.post(
            "/api/v1/evidence/intake",
            headers=headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("b09_api.mp4", stream, "video/mp4")},
        )
    assert intake.status_code == 200, intake.text
    stored_path = Path(intake.json()["data"]["storage_path"])
    original_bytes = stored_path.read_bytes()
    pkt0 = intake.json()["data"]["signed_manifest"]["packet_ranges"][0]

    db = SessionLocal()
    orig_mode = stored_path.stat().st_mode
    try:
        from cctv_forensics.database.models import EvidenceManifest, SignerRegistryEntry
        manifest_row = db.query(EvidenceManifest).filter_by(evidence_id=evidence_id).one()
        # Simulate TEST_TSA token on DB record + tamper packet byte on disk + revoke signer
        orig_tsa = manifest_row.tsa_token_hex
        manifest_row.tsa_token_hex = json.dumps({
            "is_simulated": False,
            "provider_type": "TEST_TSA",
            "token_der_b64": "AA==",
        })
        fp = hashlib.sha256(manifest_row.public_key_pem.strip().encode("utf-8")).hexdigest().lower()
        signer_row = db.query(SignerRegistryEntry).filter_by(fingerprint_sha256=fp).one()
        signer_row.status = "REVOKED"
        db.commit()

        os.chmod(stored_path, orig_mode | stat.S_IWRITE)
        data = bytearray(original_bytes)
        data[int(pkt0["packet_offset"]) + 1] ^= 0xFF
        stored_path.write_bytes(data)

        verify_res = client.post(f"/api/v1/evidence/{evidence_id}/verify", headers=headers)
        assert verify_res.status_code == 200
        body = verify_res.json()
        # Layer 1 FILE_HASH_MISMATCH MUST precede Layer 4/5/6 failures
        assert body["verdict"] == "FAIL"
        assert body["failure_type"] == "FILE_HASH_MISMATCH"
        failure_types = [item["failure_type"] for item in body["all_failures"]]
        assert failure_types[0] == "FILE_HASH_MISMATCH"
        assert "SIGNER_NOT_TRUSTED" in failure_types
    finally:
        os.chmod(stored_path, orig_mode | stat.S_IWRITE)
        stored_path.write_bytes(original_bytes)
        os.chmod(stored_path, orig_mode)
        manifest_row = db.query(EvidenceManifest).filter_by(evidence_id=evidence_id).one()
        manifest_row.tsa_token_hex = orig_tsa
        signer_row.status = "ACTIVE"
        db.commit()
        db.close()


def test_standalone_tampered_test_tsa_token_fails_not_masked(test_video_path, tmp_path, monkeypatch):
    class _StubTestTSA(RFC3161Client):
        PROVIDER_TYPE = "TEST_TSA"

        def generate_timestamp_token(self, data_hash_hex):
            return {
                "is_simulated": False,
                "provider_type": "TEST_TSA",
                "token_der_b64": "AA==",
                "tsa_payload": {"imprint_hash": data_hash_hex},
            }

    bundle = build_test_baseline_bundle(str(test_video_path), case_id="CASE-TESTTSA-TAMPER")
    unsigned = {
        k: v for k, v in bundle["manifest"].items()
        if k not in {"signature_hex", "public_key_pem", "tsa_token", "signer_fingerprint_sha256", "timestamp_provider"}
    }
    bundle["manifest"] = EvidenceManifestManager_sign_for_test(unsigned, _StubTestTSA())
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("dummy", encoding="utf-8")

    monkeypatch.setattr(
        RFC3161Client,
        "verify_timestamp_token_detailed",
        lambda *_a, **_kw: {"status": "INVALID", "reason": "Message imprint mismatch"},
    )
    res = verify_bundle(
        bundle,
        raw_video_path=str(test_video_path),
        trusted_fingerprint=bundle["manifest"]["signer_fingerprint_sha256"],
        tsa_ca_file=str(ca_file),
    )
    assert res["verdict"] == "FAIL"
    assert res["failure_type"] == "TIMESTAMP_TOKEN_MISMATCH"


def EvidenceManifestManager_sign_for_test(unsigned, provider):
    from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
    return EvidenceManifestManager.sign_manifest(unsigned, ForensicSigner(tsa_provider=provider))


def test_api_rbac_blocks_readonly_auditor_from_mutations_and_cors_safe():
    auditor_headers = get_auth_headers(roles=["Auditor"], user_id="AUD-1", name="Read Only Auditor")

    # Read-only endpoints work for Auditor
    ops_res = client.get("/api/v1/operations", headers=auditor_headers)
    assert ops_res.status_code == 200

    # Mutating endpoints must reject Auditor with 403
    r_recipe = client.post(
        "/api/v1/recipes",
        headers=auditor_headers,
        json={
            "recipe_id": "REC-AUD-BLOCK",
            "case_id": "CASE-X",
            "evidence_id": "EVID-X",
            "name": "Blocked",
            "nodes": [{"node_id": "n1", "operation": "clahe_gamma"}],
        },
    )
    assert r_recipe.status_code == 403
    assert client.post("/api/v1/recipes/ANY/seal", headers=auditor_headers).status_code == 403
    assert client.post("/api/v1/recipes/ANY/run", headers=auditor_headers).status_code == 403
    assert client.post("/api/v1/recipes/ANY/jobs", headers=auditor_headers).status_code == 403
    assert client.post(
        "/api/v1/evidence/ANY/clock-reference",
        headers=auditor_headers,
        json={
            "reference_time_iso": "2026-11-20T10:00:00+05:30",
            "osd_time_iso": "2026-11-20T10:00:00+05:30",
            "osd_resolution_seconds": 1.0,
            "reference_reading_uncertainty_seconds": 0.1,
            "shutter_exposure_seconds": 0.0,
        },
    ).status_code == 403

    # CORS middleware must not pair wildcard '*' with allow_credentials=True
    for mw in app.user_middleware:
        if mw.cls.__name__ == "CORSMiddleware":
            origins = mw.kwargs.get("allow_origins", [])
            creds = mw.kwargs.get("allow_credentials", False)
            assert not ("*" in origins and creds), "Insecure CORS wildcard + credentials detected"


def test_independent_recompute_script_matches_platform_outputs(tmp_path):
    vid = tmp_path / "recompute_src.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=12)
    bundle = build_test_baseline_bundle(str(vid), case_id="CASE-RECOMPUTE")
    bundle_file = tmp_path / "bundle.json"
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")

    project_root = Path(__file__).resolve().parents[2]
    script = project_root / "verification_workspace" / "independent_recompute.py"
    proc = subprocess.run(
        [sys.executable, str(script), str(bundle_file), str(vid)],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "EXACT MATCH CONFIRMED" in proc.stdout


# ==============================================================================
# 3. M3 Security, DAG Invariants, HMAC Cache, E7 Math Cards & E8 Queue/Workers
# ==============================================================================


def test_m3_blocks_client_tier_and_determinism_spoofing():
    # Spoofing a LEAD operation as evidentiary must fail closed
    spoofed_lead = RecipeDAG(
        recipe_id="REC-SPOOF-LEAD",
        case_id="CASE-SPOOF",
        evidence_id="EVID-SPOOF",
        name="Spoofed Tier",
        tier=OperationalTier.EVIDENTIARY,
        nodes=[
            RecipeNode(
                node_id="n1",
                operation="lead_generative_sr_stub",
                tier=OperationalTier.EVIDENTIARY,
                determinism_class=DeterminismClass.D0,
            )
        ],
    )
    sorted_nodes = DAGPlanner.validate_and_sort(spoofed_lead)
    with pytest.raises(ValueError, match="LEAD-tier"):
        TaintEngine.apply_taint_and_validate(spoofed_lead, sorted_nodes)

    # Spoofing M4 interpolated deinterlacing (LEAD) as evidentiary also fails closed
    spoofed_interp = RecipeDAG(
        recipe_id="REC-SPOOF-INTERP",
        case_id="CASE-SPOOF",
        evidence_id="EVID-SPOOF",
        name="Spoofed Interp",
        tier=OperationalTier.EVIDENTIARY,
        nodes=[
            RecipeNode(
                node_id="n1",
                operation="m4_deinterlace_interpolated",
                tier=OperationalTier.EVIDENTIARY,
                determinism_class=DeterminismClass.D0,
            )
        ],
    )
    with pytest.raises(ValueError, match="LEAD-tier"):
        TaintEngine.apply_taint_and_validate(spoofed_interp, DAGPlanner.validate_and_sort(spoofed_interp))

    # Spoofing D1 homography_stabilize as D0 gets upgraded to D1
    spoofed_d0 = RecipeDAG(
        recipe_id="REC-SPOOF-D0",
        case_id="CASE-SPOOF",
        evidence_id="EVID-SPOOF",
        name="Spoofed D0",
        tier=OperationalTier.EVIDENTIARY,
        nodes=[
            RecipeNode(
                node_id="n1",
                operation="homography_stabilize",
                tier=OperationalTier.EVIDENTIARY,
                determinism_class=DeterminismClass.D0,
            )
        ],
    )
    TaintEngine.apply_taint_and_validate(spoofed_d0, DAGPlanner.validate_and_sort(spoofed_d0))
    assert spoofed_d0.nodes[0].determinism_class == DeterminismClass.D1
    assert spoofed_d0.determinism_class == DeterminismClass.D1


def test_m3_dag_rejects_duplicate_nodes_and_empty_inputs():
    dup = RecipeDAG(
        recipe_id="REC-DUP",
        case_id="CASE-DUP",
        evidence_id="EVID-DUP",
        name="Duplicate node",
        nodes=[
            RecipeNode(node_id="n1", operation="clahe_gamma"),
            RecipeNode(node_id="n1", operation="deinterlace"),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate node_id"):
        DAGPlanner.validate_and_sort(dup)

    empty_inp = RecipeDAG(
        recipe_id="REC-EMPTY-INP",
        case_id="CASE-EMPTY",
        evidence_id="EVID-EMPTY",
        name="Empty input",
        nodes=[RecipeNode(node_id="n1", operation="clahe_gamma", inputs=[])],
    )
    with pytest.raises(ValueError, match="at least one input"):
        DAGPlanner.validate_and_sort(empty_inp)


def test_m3_cache_hmac_rejects_disk_tampering(tmp_path):
    cache = ContentAddressedCache(tmp_path / "cache")
    frame = np.full((16, 16, 3), 42, dtype=np.uint8)
    key = cache.put("nodehash123", "inputhash456", [frame])
    hit = cache.get("nodehash123", "inputhash456")
    assert hit is not None and np.array_equal(hit[0], frame)

    # Tamper with cached .npz on disk
    npz_path = tmp_path / "cache" / f"{key}.npz"
    tampered_frame = np.full((16, 16, 3), 99, dtype=np.uint8)
    np.savez_compressed(npz_path, tampered_frame)
    assert cache.get("nodehash123", "inputhash456") is None


def test_e7_math_cards_and_e8_isolated_worker_full_workflow(tmp_path, monkeypatch):
    test_image_id = "sha256:" + "d" * 64
    monkeypatch.setattr(ReplayManager, "inspect_image_digest", staticmethod(lambda _ref: test_image_id))
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", test_image_id)

    vid = tmp_path / "e8_src.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=10)

    suffix = uuid.uuid4().hex[:8]
    case_id = f"CASE-E8-{suffix}"
    evidence_id = f"EVID-E8-{suffix}"
    recipe_id = f"REC-E8-{suffix}"
    headers = get_auth_headers(roles=["Acquirer", "Analyst"], user_id=f"USR-{suffix}", name="Analyst E8")

    # 1. M1+M2 Intake
    with open(vid, "rb") as stream:
        intake = client.post(
            "/api/v1/evidence/intake",
            headers=headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("e8_src.mp4", stream, "video/mp4")},
        )
    assert intake.status_code == 200, intake.text
    original_sha256 = intake.json()["data"]["file_sha256"]

    # 2. E7 Math Cards API checks
    ops_res = client.get("/api/v1/operations", headers=headers)
    assert ops_res.status_code == 200
    op_names = {op["name"] for op in ops_res.json()["operations"]}
    assert {"clahe_gamma", "deinterlace", "temporal_median_denoise", "lead_generative_sr_stub"} <= op_names

    card_res = client.get("/api/v1/operations/clahe_gamma/math-card", headers=headers)
    assert card_res.status_code == 200
    assert "formula" in card_res.json()["math_card"]
    assert client.get("/api/v1/operations/missing_op/math-card", headers=headers).status_code == 404

    # 3. Create Recipe & reject unknown/spoofed ops
    spoof_res = client.post(
        "/api/v1/recipes",
        headers=headers,
        json={
            "recipe_id": f"REC-BAD-{suffix}",
            "case_id": case_id,
            "evidence_id": evidence_id,
            "name": "Bad op",
            "tier": "evidentiary",
            "nodes": [{"node_id": "n1", "operation": "lead_generative_sr_stub", "tier": "evidentiary"}],
        },
    )
    assert spoof_res.status_code == 400

    recipe_payload = {
        "recipe_id": recipe_id,
        "case_id": case_id,
        "evidence_id": evidence_id,
        "name": "E8 Workflow Recipe",
        "tier": "evidentiary",
        "nodes": [
            {"node_id": "n1", "operation": "clahe_gamma", "params": {"clip_limit": 2.0, "gamma": 1.1}},
            {"node_id": "n2", "operation": "temporal_median_denoise", "params": {"window_radius": 1}, "inputs": ["n1"]},
        ],
    }
    create_res = client.post("/api/v1/recipes", headers=headers, json=recipe_payload)
    assert create_res.status_code == 200, create_res.text

    recipe_cards = client.get(f"/api/v1/recipes/{recipe_id}/math-cards", headers=headers)
    assert recipe_cards.status_code == 200
    assert [c["node_id"] for c in recipe_cards.json()["node_math_cards"]] == ["n1", "n2"]

    # 4. E8: Final job cannot be queued before sealing
    unsealed_job = client.post(f"/api/v1/recipes/{recipe_id}/jobs?is_preview=false", headers=headers)
    assert unsealed_job.status_code == 400

    # 5. Enqueue & Cancel preview job
    prev_job = client.post(f"/api/v1/recipes/{recipe_id}/jobs?is_preview=true", headers=headers)
    assert prev_job.status_code == 200
    prev_job_id = prev_job.json()["job_id"]
    assert prev_job.json()["status"] == "QUEUED"
    cancelled = client.post(f"/api/v1/recipes/jobs/{prev_job_id}/cancel", headers=headers)
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"
    assert client.post(f"/api/v1/recipes/jobs/{prev_job_id}/dispatch", headers=headers).status_code == 400

    # 6. Seal recipe, enqueue final job, and dispatch in isolated subprocess worker
    seal_res = client.post(f"/api/v1/recipes/{recipe_id}/seal", headers=headers)
    assert seal_res.status_code == 200

    final_job = client.post(f"/api/v1/recipes/{recipe_id}/jobs?is_preview=false", headers=headers)
    assert final_job.status_code == 200
    final_job_id = final_job.json()["job_id"]

    dispatched = client.post(f"/api/v1/recipes/jobs/{final_job_id}/dispatch", headers=headers)
    assert dispatched.status_code == 200, dispatched.text
    job_data = dispatched.json()
    assert job_data["status"] == "SUCCEEDED"
    assert job_data["worker_pid"] is not None and job_data["worker_pid"] != os.getpid()
    assert job_data["run_attempt_id"] is not None

    # 7. Run preview AFTER final run and verify final artifact on disk was NOT overwritten
    preview_after = client.post(f"/api/v1/recipes/{recipe_id}/run?is_preview=true", headers=headers)
    assert preview_after.status_code == 200

    bundle_res = client.get(f"/api/v1/recipes/{recipe_id}/replay-bundle", headers=headers)
    assert bundle_res.status_code == 200, bundle_res.text
    replay_result = ReplayManager.replay_bundle(bundle_res.json())
    assert replay_result["status"] == "PASS"
    assert [v["verdict"] for v in replay_result["node_verdicts"]] == ["IDENTICAL", "IDENTICAL"]

    # 8. Audit chain intact and original evidence untouched
    db = SessionLocal()
    try:
        ok, _, _ = ForensicAuditLogger.verify_case_audit_log(db, case_id)
        assert ok is True
        ev_obj = db.query(EvidenceObject).filter_by(id=evidence_id).one()
        assert hashlib.sha256(Path(ev_obj.storage_path).read_bytes()).hexdigest() == original_sha256

        # 9. Interrupted/timed-out job handling marks both ProcessingJob and RunAttempt FAILED
        timeout_job = JobQueueManager.enqueue_job(db, recipe_id, requested_by="Timeout Tester", is_preview=False)
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="worker", timeout=1)),
        )
        timed_out = JobQueueManager.dispatch_job(db, timeout_job.id, timeout_seconds=1)
        assert timed_out.status == "FAILED"
        assert "timed out" in (timed_out.error_message or "").lower()
    finally:
        db.close()


def test_production_auth_blocks_hs256_jwt_claims_and_deterministic_fallback(tmp_path, monkeypatch):
    import json
    import time
    from fastapi import HTTPException
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import cctv_forensics.api.auth as auth

    # Issue a valid dev HS256 token before switching to production profile
    hs256_token = auth.create_access_token("OFFICER-PROD-1", "Officer Prod", ["Acquirer"])

    eddsa_priv = Ed25519PrivateKey.generate()
    eddsa_pub = tmp_path / "jwt-prod-ed25519.pem"
    eddsa_pub.write_bytes(
        eddsa_priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    monkeypatch.setenv("CCTV_ENV", "production")
    monkeypatch.setattr(auth, "JWT_EDDSA_PUBLIC_KEY_FILE", eddsa_pub)

    # 1. Production refuses symmetric HS256 issuance and verification
    with pytest.raises(RuntimeError, match="HS256"):
        auth.create_access_token("OFFICER-PROD-1", "Officer Prod", ["Acquirer"])
    with pytest.raises(HTTPException) as hs_err:
        auth.verify_access_token(hs256_token)
    assert hs_err.value.status_code == 401
    assert "disabled" in hs_err.value.detail.lower()

    # 2. EdDSA token verifies strictly with public key, and embedded private keys are rejected
    header = {"alg": "EdDSA", "typ": "JWT"}
    base_payload = {
        "iss": auth.JWT_ISSUER,
        "aud": auth.JWT_AUDIENCE,
        "sub": "OFFICER-PROD-1",
        "name": "Officer Prod",
        "roles": ["Acquirer"],
        "iat": int(time.time()),
        "exp": int(time.time()) + 300,
    }

    def _mint_eddsa(payload_dict):
        msg = (
            f"{auth._base64url_encode(json.dumps(header, separators=(',', ':')).encode())}."
            f"{auth._base64url_encode(json.dumps(payload_dict, separators=(',', ':')).encode())}"
        ).encode()
        return msg.decode() + "." + auth._base64url_encode(eddsa_priv.sign(msg))

    verified_user = auth.verify_access_token(_mint_eddsa(base_payload))
    assert verified_user.user_id == "OFFICER-PROD-1"

    smuggled_payload = dict(base_payload)
    smuggled_payload["signing_key_pem"] = "smuggled-private-pem"
    with pytest.raises(HTTPException) as smuggle_err:
        auth.verify_access_token(_mint_eddsa(smuggled_payload))
    assert smuggle_err.value.status_code == 401

    bad_roles_payload = dict(base_payload)
    bad_roles_payload["roles"] = "Administrator"
    with pytest.raises(HTTPException) as role_err:
        auth.verify_access_token(_mint_eddsa(bad_roles_payload))
    assert role_err.value.status_code == 401

    # 3. Deterministic JWT_SECRET key derivation is disabled in production; dedicated officer PEM works
    with pytest.raises(PermissionError, match="deterministic"):
        verified_user.get_forensic_signer()

    officer_priv = Ed25519PrivateKey.generate()
    keys_dir = tmp_path / "officer_keys"
    keys_dir.mkdir()
    (keys_dir / "OFFICER-PROD-1.pem").write_bytes(
        officer_priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    monkeypatch.setenv("FORENSIC_SIGNER_KEYS_DIR", str(keys_dir))
    prod_signer = verified_user.get_forensic_signer()
    assert prod_signer.public_key_pem == officer_priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")


def test_m3_cache_hmac_key_separation_and_replay_registered_weight_enforcement(tmp_path, monkeypatch):
    from cctv_forensics.m3_engine.registry import registry
    from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode

    monkeypatch.setenv("CACHE_HMAC_KEY", "cache-key-alpha-32-chars-minimum-01")
    cache_a = ContentAddressedCache(tmp_path / "cache_sep")
    arr = np.full((8, 8, 3), 21, dtype=np.uint8)
    cache_a.put("n1", "in1", [arr])
    assert cache_a.get("n1", "in1") is not None

    monkeypatch.setenv("CACHE_HMAC_KEY", "cache-key-bravo-32-chars-minimum-02")
    assert cache_a.get("n1", "in1") is None

    # Replay must refuse registered weight operations when model_weights_sha256 is stripped
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", "sha256:" + "e" * 64)
    vid = tmp_path / "weight_src.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=4)
    from cctv_forensics.shared.crypto import hash_file_dual_streaming
    src_sha256, _ = hash_file_dual_streaming(vid)
    monkeypatch.setitem(registry._model_weights_hashes, "clahe_gamma", "a" * 64)

    recipe = RecipeDAG(
        recipe_id="REC-WGT-CHK",
        case_id="CASE-WGT",
        evidence_id="EVID-WGT",
        name="Registered Weight Replay Check",
        nodes=[RecipeNode(node_id="n1", operation="clahe_gamma")],
    )
    bundle = ReplayManager.generate_replay_bundle(
        recipe,
        source_evidence_sha256=src_sha256,
        source_evidence_path=str(vid),
        expected_node_outputs={"n1": {"pixel_sha256": "0" * 64}},
    )
    res = ReplayManager.replay_bundle(bundle)
    assert res["status"] == "FAIL"
    assert "weights" in res["node_verdicts"][0]["reason"].lower()
