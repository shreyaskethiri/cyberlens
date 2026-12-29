"""Local regression tests for implemented components.

These tests do not establish every project-level acceptance criterion. In
particular, the packet-tamper examples below alter bundle metadata rather than
stored video bytes; full raw-packet binding, TSA trust-chain verification,
container replay, OCR clock calibration, and live service integration remain
separate requirements.
"""

import os
import copy
import hashlib
import pytest
import numpy as np
from pathlib import Path

from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.shared.crypto import hash_file_dual_streaming, sign_data_ed25519, verify_signature_ed25519
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m1_ingest.timeline import TimelineCalibrator
from cctv_forensics.m1_ingest.continuity import ContinuityAnalyzer
from cctv_forensics.m2_integrity.storage import WORMStorage
from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.chain import build_frame_chain
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m3_engine.replay import ReplayManager
from cctv_forensics.verifier.standalone_verifier import verify_bundle
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video


def test_criterion_1_original_hash_and_storage_lock_unchanged(tmp_path, test_video_path, temp_db_session, test_signer):
    """CRITERION 1: Original file hash and storage lock unchanged after any workload."""
    worm = WORMStorage(evidence_dir=tmp_path / "worm_crit1")
    intake_svc = IntakeService(temp_db_session, worm_storage=worm)

    intake_res = intake_svc.process_evidence_intake(
        case_id="CASE-CRIT-1",
        evidence_id="EVID-CRIT-1",
        source_path=test_video_path,
        investigator_name="Insp. Sharma",
        signer=test_signer
    )

    locked_path = Path(intake_res["storage_path"])
    original_sha256 = intake_res["file_sha256"]

    # Verify on-read confirms bitstream match
    assert worm.verify_on_read(locked_path, original_sha256) is True

    # Run workload: deinterlace + CLAHE
    n1 = RecipeNode(node_id="n1", operation="deinterlace", inputs=["SOURCE_EVIDENCE"])
    recipe = RecipeDAG(
        recipe_id="REC-WORKLOAD-1",
        case_id="CASE-CRIT-1",
        evidence_id="EVID-CRIT-1",
        name="Workload Run",
        nodes=[n1]
    )
    from cctv_forensics.m3_engine.execution import ExecutionEngine
    engine = ExecutionEngine(temp_db_session)
    engine.execute_recipe(recipe, operator="Insp. Sharma", is_preview=True)

    # Re-verify that raw evidence file hash is completely unchanged after workload
    current_sha256, _ = hash_file_dual_streaming(locked_path)
    assert current_sha256 == original_sha256


def test_criterion_2_reingesting_same_file_gives_identical_hashes_and_roots(tmp_path, test_video_path, temp_db_session, test_signer):
    """CRITERION 2: Re-ingesting the same file gives identical hashes, chain root and Merkle root."""
    worm1 = WORMStorage(evidence_dir=tmp_path / "worm_c2_1")
    worm2 = WORMStorage(evidence_dir=tmp_path / "worm_c2_2")

    intake1 = IntakeService(temp_db_session, worm_storage=worm1).process_evidence_intake(
        case_id="CASE-C2",
        evidence_id="EVID-C2-A",
        source_path=test_video_path,
        investigator_name="Insp. Sharma",
        signer=test_signer
    )

    intake2 = IntakeService(temp_db_session, worm_storage=worm2).process_evidence_intake(
        case_id="CASE-C2",
        evidence_id="EVID-C2-B",
        source_path=test_video_path,
        investigator_name="Insp. Sharma",
        signer=test_signer
    )

    assert intake1["file_sha256"] == intake2["file_sha256"]
    assert intake1["file_sha3_256"] == intake2["file_sha3_256"]
    assert intake1["chain_root"] == intake2["chain_root"]
    assert intake1["merkle_root"] == intake2["merkle_root"]


def test_verifier_rejects_bundle_metadata_and_whole_file_mismatch(tmp_path):
    """Reject altered frame metadata and a supplied video with a different file hash."""
    vid = tmp_path / "crit3_vid.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=30)
    bundle = build_test_baseline_bundle(str(vid), case_id="CASE-CRIT-3")

    # 1. Change the declared decoded-frame hash at frame 11 (metadata only).
    b1 = copy.deepcopy(bundle)
    b1["frames"][11]["decoded_hash"] = "0" * 64
    r1 = verify_bundle(b1)
    assert r1["verdict"] == "FAIL" and r1["first_failing_index"] == 11

    # 2. Delete frame 14 from the bundle's frame records (metadata only).
    b2 = copy.deepcopy(bundle)
    del b2["frames"][14]
    r2 = verify_bundle(b2)
    assert r2["verdict"] == "FAIL" and r2["first_failing_index"] == 14

    # 3. Swap frame records 6 and 7 (metadata only).
    b3 = copy.deepcopy(bundle)
    b3["frames"][6], b3["frames"][7] = b3["frames"][7], b3["frames"][6]
    r3 = verify_bundle(b3)
    assert r3["verdict"] == "FAIL" and r3["first_failing_index"] == 6

    # 4. Trim the bundle's frame records (metadata only).
    b4 = copy.deepcopy(bundle)
    b4["frames"] = b4["frames"][:22]
    r4 = verify_bundle(b4)
    assert r4["verdict"] == "FAIL" and r4["first_failing_index"] == 22

    # 5. Supply a different video file and check the whole-file digest.
    alt_vid = tmp_path / "alt.mp4"
    generate_synthetic_cctv_video(str(alt_vid), num_frames=5)
    r5 = verify_bundle(bundle, raw_video_path=str(alt_vid))
    assert r5["verdict"] == "FAIL" and r5["failure_type"] == "FILE_HASH_MISMATCH" and r5["localization"]["index"] == 6

    # 6. Change declared frame metadata, rebuild its chain, and check signature rejection.
    b6 = copy.deepcopy(bundle)
    b6["frames"][5]["decoded_hash"] = "1" * 64
    rebuilt = build_frame_chain(
        case_id=b6["manifest"]["case_id"],
        file_sha256_hex=b6["manifest"]["file_sha256"],
        stream_params_hash_hex=b6["manifest"]["stream_params_hash"],
        frames_data=b6["frames"]
    )
    for i, h in enumerate(rebuilt.chain_hashes):
        b6["frames"][i]["chain_hash"] = h.hex()
    b6["manifest"]["chain_root"] = rebuilt.chain_root
    b6["manifest"]["merkle_root"] = rebuilt.merkle_root
    r6 = verify_bundle(b6)
    assert r6["verdict"] == "FAIL" and r6["failure_type"] == "MANIFEST_SIGNATURE_INVALID" and r6["first_failing_index"] is None


def test_changed_manifest_chain_root_invalidates_signature(tmp_path, test_signer):
    """A changed manifest chain root no longer matches the manifest signature."""
    vid = tmp_path / "crit4.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=10)
    bundle = build_test_baseline_bundle(str(vid), case_id="CASE-CRIT-4")

    # Change only the manifest root; this does not recompute a chain or test TSA verification.
    tampered_manifest = dict(bundle["manifest"])
    tampered_manifest["chain_root"] = "e" * 64  # Altered root
    assert EvidenceManifestManager.verify_manifest_signature(tampered_manifest, test_signer.public_key_pem) is False


def test_timestamp_token_digest_mismatch_fails():
    """Prove that any mismatch between the manifest digest and simulated token imprint is rejected."""
    from cctv_forensics.m2_integrity.signer import SimulatedTimeStampProvider
    manifest_hash = "abcdef0123456789" * 4
    corrupted_hash = "0000000000000000" * 4

    # 1. Test with Simulated TSA
    sim_tsa = SimulatedTimeStampProvider()
    token = sim_tsa.generate_timestamp_token(manifest_hash)
    assert sim_tsa.verify_timestamp_token(token, manifest_hash) is True
    assert sim_tsa.verify_timestamp_token(token, corrupted_hash) is False

@pytest.mark.integration
@pytest.mark.tsa
def test_rfc3161_full_token_cms_and_eku_verification(tmp_path):
    """Verify a complete CMS token against a supplied TSA trust store."""
    from cctv_forensics.m2_integrity.signer import RFC3161Client
    from cctv_forensics.tests.test_h3_rfc3161 import _generate_openssl_token

    manifest_hash = "beef" * 16
    client = RFC3161Client()
    token, ca_file = _generate_openssl_token(tmp_path / "local-tsa", manifest_hash)
    assert token["is_simulated"] is False
    assert token["provider_type"] == "TEST_TSA"
    assert token["tsa_payload"]["tsa_url"] == "local://TEST_TSA"

    assert client.verify_timestamp_token(token, manifest_hash, tsa_ca_file=str(ca_file)) is True
    assert client.verify_timestamp_token(token, "00" * 32, tsa_ca_file=str(ca_file)) is False


@pytest.mark.network
def test_rfc3161_public_tsa_network_request():
    """Task A5: Real network test against a public RFC 3161 TSA server."""
    import socket
    try:
        socket.create_connection(("timestamp.digicert.com", 80), timeout=2.0)
    except Exception:
        pytest.skip("Public TSA network endpoint unreachable in current environment")

    from cctv_forensics.m2_integrity.signer import RFC3161Client
    import requests
    client = RFC3161Client(tsa_url="http://timestamp.digicert.com")
    token = client.generate_timestamp_token("abcd" * 16)
    assert token["is_simulated"] is False
    ca_file = os.getenv("TSA_CA_FILE") or requests.certs.where()
    assert client.verify_timestamp_token(token, "abcd" * 16, tsa_ca_file=ca_file) is True


def test_bundle_verifier_accepts_explicit_trusted_fingerprint(tmp_path):
    """The bundle verification helper accepts a valid bundle with an explicit fingerprint."""
    vid = tmp_path / "crit5.mp4"
    generate_synthetic_cctv_video(str(vid), num_frames=15)
    bundle = build_test_baseline_bundle(str(vid), case_id="CASE-CRIT-5")

    # Offline verifier check
    res = verify_bundle(
        bundle,
        str(vid),
        trusted_fingerprint=bundle["manifest"]["signer_fingerprint_sha256"],
    )
    assert res["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert res["timestamp_trust_status"] == "SIMULATED"
    assert res["total_frames_verified"] == 15


def test_clahe_operation_is_bit_identical_when_repeated_in_process():
    """Repeated CLAHE calls in this process produce identical output arrays."""
    frame = np.full((120, 120, 3), 75, dtype=np.uint8)
    frames = [frame, frame.copy()]

    op = registry.get("clahe_gamma")
    run1 = op.execute(frames, {"clip_limit": 2.5, "gamma": 1.1})
    run2 = op.execute(frames, {"clip_limit": 2.5, "gamma": 1.1})

    res = ReplayManager.compare_frames(run1, run2, DeterminismClass.D0)
    assert res["verdict"] == "IDENTICAL"
    assert res["max_pixel_diff"] == 0
    assert res["is_bit_identical"] is True


def test_editing_one_sealed_recipe_parameter_invalidates_hash_and_signature(test_signer):
    """Editing the tested recipe parameter changes its digest and invalidates its signature."""
    n1 = RecipeNode(node_id="n1", operation="clahe_gamma", params={"gamma": 1.2})
    recipe = RecipeDAG(
        recipe_id="REC-SEAL-TEST",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Sealed Recipe",
        nodes=[n1]
    )
    original_hash = recipe.compute_recipe_hash()
    recipe.recipe_hash = original_hash
    sig_hex = test_signer.sign_manifest(original_hash.encode("utf-8"))
    recipe.signature_hex = sig_hex

    # Edit parameter
    recipe.nodes[0].params["gamma"] = 1.5
    tampered_hash = recipe.compute_recipe_hash()

    assert tampered_hash != original_hash
    # Signature no longer verifies against the new hash
    assert verify_signature_ed25519(test_signer.pub_key, sig_hex, tampered_hash.encode("utf-8")) is False


def test_lead_node_sets_lead_tier_and_d2_is_rejected():
    """A lead node sets the recipe tier to LEAD and an evidentiary D2 recipe is rejected."""
    # Part A: Lead node in recipe forces recipe tier to LEAD; this does not execute it.
    n_lead = RecipeNode(node_id="n_lead", operation="lead_generative_sr_stub", tier=OperationalTier.LEAD)
    recipe_lead = RecipeDAG(
        recipe_id="REC-LEAD-TEST",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Lead Test",
        tier=OperationalTier.LEAD,
        nodes=[n_lead]
    )
    sorted_lead = DAGPlanner.validate_and_sort(recipe_lead)
    TaintEngine.apply_taint_and_validate(recipe_lead, sorted_lead)
    assert recipe_lead.tier == OperationalTier.LEAD

    # Part B: Evidentiary recipe containing D2 node must be rejected
    n_d2 = RecipeNode(
        node_id="n_d2",
        operation="deinterlace",
        determinism_class=DeterminismClass.D2,
        tier=OperationalTier.EVIDENTIARY
    )
    recipe_ev = RecipeDAG(
        recipe_id="REC-EV-TEST",
        case_id="CASE-01",
        evidence_id="EVID-01",
        name="Evidentiary D2 Test",
        tier=OperationalTier.EVIDENTIARY,
        nodes=[n_d2]
    )
    with pytest.raises(ValueError, match="Evidentiary recipe cannot contain D2"):
        TaintEngine.apply_taint_and_validate(recipe_ev, [n_d2])


def test_criterion_9_model_weights_wrong_hash_refused(tmp_path):
    """CRITERION 9: Model weights with a wrong hash are refused."""
    import hashlib
    registered_id = "lead_sr_weights_v1"
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"expected model weights")
    registry.register_model_weights(registered_id, hashlib.sha256(weights.read_bytes()).hexdigest())
    assert registry.verify_model_weights_file(registered_id, weights) is True
    tampered = tmp_path / "weights-tampered.bin"
    tampered.write_bytes(b"changed model weights")
    assert registry.verify_model_weights_file(registered_id, tampered) is False
    assert registry.verify_model_weights("unknown-model", hashlib.sha256(weights.read_bytes()).hexdigest()) is False


def test_clock_uncertainty_components_bound_a_numeric_reference():
    """Uncertainty components bound a numeric reference example; this is not an OCR clip test."""
    # Example reference: OSD ticks in 1.0s increments (sigma_osd = +/- 0.5s).
    # True event occurred at 10:00:07.380, OSD displayed 10:00:00 (true offset is 7.380s).
    # Reference clock photo reading error: +/- 0.05s. Camera shutter: +/- 0.02s.
    ref_time = "2026-11-18T10:00:07.380000+05:30"
    osd_time = "2026-11-18T10:00:00+05:30"
    true_offset = 7.380

    calib = TimelineCalibrator.calculate_clock_offset(
        reference_time_iso=ref_time,
        osd_time_iso=osd_time,
        osd_resolution_seconds=1.0,
        reference_reading_uncertainty_seconds=0.05,
        shutter_exposure_seconds=0.02
    )
    # Check components
    comps = calib["uncertainty_components"]
    assert comps["osd_quantization_seconds"] == 0.5
    assert comps["reference_reading_seconds"] == 0.05
    assert comps["shutter_exposure_seconds"] == 0.02

    # Expected RSS: sqrt(0.5^2 + 0.05^2 + 0.02^2) = 0.50289s
    expected_sigma = (0.5**2 + 0.05**2 + 0.02**2)**0.5
    assert abs(calib["uncertainty_seconds"] - expected_sigma) < 1e-4

    # Ground truth offset must strictly fall within computed uncertainty bounds
    lower_bound, upper_bound = calib["bounds_seconds"]
    assert lower_bound <= true_offset <= upper_bound
    assert lower_bound <= calib["offset_seconds"] <= upper_bound


def test_continuity_analyzer_reports_synthetic_frame_metadata_anomalies():
    """Report gaps, duplicate timestamps, and zero-size packet metadata in a synthetic list."""
    frames_meta = [
        {"frame_index": 0, "pts": 0, "packet_size": 200},
        {"frame_index": 1, "pts": 40000, "packet_size": 200},
        {"frame_index": 3, "pts": 120000, "packet_size": 200},  # Gap (frame 2 missing)
        {"frame_index": 4, "pts": 120000, "packet_size": 200},  # Duplicate PTS
        {"frame_index": 5, "pts": 200000, "packet_size": 0},    # Corrupt packet (0 bytes)
    ]

    report = ContinuityAnalyzer.analyze_continuity(frames_meta, expected_fps=25.0)
    assert report["has_anomalies"] is True
    assert len(report["gaps"]) >= 1
    assert len(report["duplicates"]) >= 1
    assert len(report["corrupt_packets"]) == 1


def test_d0_operation_output_matches_across_fresh_processes():
    """The same D0 operation on the same synthetic frame matches across fresh processes."""
    import sys
    import subprocess
    import hashlib

    # Subprocess script: runs clahe_gamma on synthetic frame and outputs MD5/SHA256 hex of resulting array
    worker_script = (
        "import numpy as np, hashlib\n"
        "from cctv_forensics.m3_engine.registry import registry\n"
        "frame = np.full((64, 64, 3), 100, dtype=np.uint8)\n"
        "op = registry.get('clahe_gamma')\n"
        "out = op.execute([frame], {'clip_limit': 2.0, 'gamma': 1.2})[0]\n"
        "print(hashlib.sha256(out.tobytes()).hexdigest())\n"
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    res1 = subprocess.run([sys.executable, "-c", worker_script], capture_output=True, text=True, env=env, check=True)
    res2 = subprocess.run([sys.executable, "-c", worker_script], capture_output=True, text=True, env=env, check=True)

    hash1 = res1.stdout.strip()
    hash2 = res2.stdout.strip()
    assert len(hash1) == 64
    assert hash1 == hash2, f"Discrepancy across separate processes: {hash1} != {hash2}"


def test_worm_storage_scrub_replicas_detects_mismatch(tmp_path):
    """Task 2: Prove that WORM storage scrub job detects bit rot / tampering across replicas."""
    primary_dir = tmp_path / "primary"
    primary_dir.mkdir()
    replica1_dir = tmp_path / "replica1"
    replica1_dir.mkdir()
    replica2_dir = tmp_path / "replica2"
    replica2_dir.mkdir()

    prim_file = primary_dir / "evidence.raw"
    prim_file.write_bytes(b"AUTHENTIC_CCTV_STREAM_PAYLOAD_EVID01")

    rep1_file = replica1_dir / "evidence.raw"
    rep1_file.write_bytes(b"AUTHENTIC_CCTV_STREAM_PAYLOAD_EVID01")

    rep2_file = replica2_dir / "evidence.raw"
    # Tampered byte in replica 2
    rep2_file.write_bytes(b"CORRUPTED_CCTV_STREAM_PAYLOAD_EVID01")

    worm = WORMStorage(evidence_dir=primary_dir)
    scrub_result = worm.scrub_replicas(prim_file, [rep1_file, rep2_file])

    assert scrub_result["is_healthy"] is False
    assert scrub_result["valid_replicas_count"] == 1
    assert len(scrub_result["discrepancies"]) == 1
    assert scrub_result["discrepancies"][0]["expected_sha256"] != scrub_result["discrepancies"][0]["actual_sha256"]


def test_timeline_drift_and_clock_jump_segmentation():
    """Task 9: Verify 2-point drift calculation in PPM and clock-jump segmentation."""
    pt1 = {"osd_time": "2026-11-18T10:00:00+05:30", "ref_time": "2026-11-18T10:00:02+05:30"}
    pt2 = {"osd_time": "2026-11-18T11:00:00+05:30", "ref_time": "2026-11-18T11:00:05.6+05:30"}
    drift = TimelineCalibrator.calculate_two_point_drift(
        pt1, pt2, point1_uncertainty_seconds=0.50289, point2_uncertainty_seconds=0.50289
    )

    assert "drift_ppm" in drift
    assert drift["elapsed_osd_seconds"] == 3600.0
    assert abs(drift["drift_seconds"] - 3.6) < 1e-5
    assert abs(drift["drift_ppm"] - 1000.0) < 1e-2

    # Test clock jump segmentation (e.g. DVR clock stepped back by 10 minutes)
    timestamps = [
        {"frame_idx": 0, "timestamp_iso": "2026-11-18T10:00:00+05:30"},
        {"frame_idx": 1, "timestamp_iso": "2026-11-18T10:00:01+05:30"},
        {"frame_idx": 2, "timestamp_iso": "2026-11-18T09:50:00+05:30"},  # -10 min jump backwards
        {"frame_idx": 3, "timestamp_iso": "2026-11-18T09:50:01+05:30"},
    ]
    segments = TimelineCalibrator.segment_clock_jumps(timestamps, max_jump_seconds=5.0)
    assert len(segments) == 2
    assert segments[0]["end_frame"] == 1
    assert segments[1]["start_frame"] == 2


def test_streaming_upload_hash_matches_independent_hash(tmp_path):
    """Task 10: Verify on-the-fly streaming hash matches independent hash calculation."""
    content = b"TEST_STREAMING_VIDEO_BYTES_CHUNK_" * 1024
    test_file = tmp_path / "streaming_test.bin"
    test_file.write_bytes(content)

    h_sha256 = hashlib.sha256()
    h_sha3_256 = hashlib.sha3_256()

    with open(test_file, "rb") as f:
        while True:
            chunk = f.read(512)
            if not chunk:
                break
            h_sha256.update(chunk)
            h_sha3_256.update(chunk)

    expected_sha256, expected_sha3_256 = hash_file_dual_streaming(test_file)
    assert h_sha256.hexdigest() == expected_sha256
    assert h_sha3_256.hexdigest() == expected_sha3_256

