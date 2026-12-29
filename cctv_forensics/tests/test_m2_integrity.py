"""
Unit & Integration Tests: M2 Evidence Integrity & Chain of Custody.
"""

import copy
import pytest
from pathlib import Path
from cctv_forensics.shared.crypto import hash_file_dual_streaming
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM, WORMStorage
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader
from cctv_forensics.m2_integrity.hasher import (
    compute_genesis_hash,
    compute_frame_chain_hash,
    hash_raw_packet,
    hash_decoded_frame
)
from cctv_forensics.m2_integrity.chain import build_frame_chain, verify_frame_chain
from cctv_forensics.shared.merkle import MerkleTree, verify_merkle_proof
from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.database.models import AuditLog


def test_dual_streaming_hash_consistency(test_video_path):
    h1_256, h1_3256 = hash_file_dual_streaming(test_video_path)
    h2_256, h2_3256 = hash_file_dual_streaming(test_video_path)
    assert h1_256 == h2_256
    assert h1_3256 == h2_3256
    assert len(h1_256) == 64
    assert len(h1_3256) == 64


def test_worm_storage_lock_and_verify(tmp_path, test_video_path):
    worm = WORMStorage(evidence_dir=tmp_path / "worm")
    res = worm.store_evidence(test_video_path, evidence_id="EVID-LOCK-01")

    assert res["lock_status"] == "locked_simulated_read_only"
    assert res["compliance_mode"] is False
    assert "SIMULATION" in res["notice"]
    stored_path = Path(res["storage_path"])
    assert stored_path.exists()

    # Verify on read
    assert worm.verify_on_read(stored_path, res["sha256"]) is True


def test_local_worm_rejects_duplicate_and_confirms_readonly(tmp_path, test_video_path):
    import os
    import stat

    source2 = tmp_path / "different.mp4"
    source2.write_bytes(b"different evidence bytes")
    worm = LocalSimulatedWORM(evidence_dir=tmp_path / "immutable")
    stored = worm.store_evidence(test_video_path, evidence_id="EVID-UNIQUE")
    stored_path = Path(stored["storage_path"])
    original_bytes = stored_path.read_bytes()

    assert stored["lock_status"] == "locked_simulated_read_only"
    assert not (stat.S_IMODE(stored_path.stat().st_mode) & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    with pytest.raises(FileExistsError):
        worm.store_evidence(source2, evidence_id="EVID-UNIQUE")
    assert stored_path.read_bytes() == original_bytes
    with pytest.raises(PermissionError):
        with open(stored_path, "wb") as f:
            f.write(b"tampered")
    with pytest.raises(PermissionError):
        os.unlink(stored_path)
    assert stored_path.read_bytes() == original_bytes
    assert worm.verify_on_read(stored_path, "0" * 64) is False


def test_evidence_reader_refuses_modified_stored_file(tmp_path, test_video_path):
    import os
    import stat

    worm = LocalSimulatedWORM(evidence_dir=tmp_path / "reader_evidence")
    stored = worm.store_evidence(test_video_path, evidence_id="EVID-READER")
    stored_path = Path(stored["storage_path"])
    reader = EvidenceReader(worm)
    assert reader.verify_path(stored_path, stored["sha256"]) == stored_path

    os.chmod(stored_path, stat.S_IREAD | stat.S_IWRITE)
    with open(stored_path, "r+b") as evidence:
        evidence.seek(0)
        evidence.write(b"tampered")
    with pytest.raises(IOError, match="hash mismatch"):
        reader.verify_path(stored_path, stored["sha256"])


def test_execution_engine_uses_evidence_reader_for_decode():
    from pathlib import Path

    execution_source = Path(__file__).parents[1] / "m3_engine" / "execution.py"
    source = execution_source.read_text(encoding="utf-8")
    assert "EvidenceReader().open_video" in source
    assert "cv2.VideoCapture(" not in source


def test_frame_hash_chain_and_merkle_tree():
    case_id = "CASE-CHAIN-01"
    file_sha256 = "a" * 64
    stream_params_hash = "b" * 64

    frames_data = [
        {
            "frame_index": i,
            "pts": i * 40000,
            "packet_hash": f"{i:02d}" * 32,
            "decoded_hash": f"{i:02d}" * 32,
        }
        for i in range(10)
    ]

    res = build_frame_chain(case_id, file_sha256, stream_params_hash, frames_data)
    assert len(res.chain_hashes) == 10
    assert len(res.chain_root) == 64
    assert len(res.merkle_root) == 64

    # Verification passes
    is_valid, fail_idx, reason = verify_frame_chain(
        case_id=case_id,
        file_sha256_hex=file_sha256,
        stream_params_hash_hex=stream_params_hash,
        frames_data=frames_data,
        expected_chain_root_hex=res.chain_root,
        expected_merkle_root_hex=res.merkle_root
    )
    assert is_valid is True
    assert fail_idx is None


def test_merkle_clip_inclusion_proof():
    hashes = [bytes.fromhex(f"{i:02d}" * 32) for i in range(16)]
    tree = MerkleTree(hashes)

    # Generate proof for frame index 5
    proof = tree.get_proof(5)
    assert verify_merkle_proof(5, hashes[5], proof, tree.root_hex) is True

    # Altering hash fails proof
    altered_hash = bytes.fromhex("ff" * 32)
    assert verify_merkle_proof(5, altered_hash, proof, tree.root_hex) is False


def test_manifest_signing_and_verification(test_signer):
    unsigned = EvidenceManifestManager.create_manifest_dict(
        evidence_id="EVID-SIG-01",
        case_id="CASE-SIG-01",
        file_sha256="c" * 64,
        file_sha3_256="d" * 64,
        stream_params_hash="e" * 64,
        chain_root="f" * 64,
        merkle_root="1" * 64,
        total_frames=100,
        pinned_decoder="pinned-v1"
    )
    signed = EvidenceManifestManager.sign_manifest(unsigned, test_signer)
    assert EvidenceManifestManager.verify_manifest_signature(signed, test_signer.public_key_pem) is True

    # Mutating signed data invalidates signature
    tampered = dict(signed)
    tampered["total_frames"] = 99
    assert EvidenceManifestManager.verify_manifest_signature(tampered, test_signer.public_key_pem) is False


def test_trusted_signer_key_and_fingerprint_enforcement(tmp_path, test_video_path):
    """An untrusted self-signature is reported only after real packet bytes match."""
    from cctv_forensics.verifier.standalone_verifier import verify_bundle
    from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle

    bundle = build_test_baseline_bundle(test_video_path, case_id="CASE-TRUST-01")
    raw_video_path = bundle["video_path"]
    auth_fp = bundle["manifest"]["signer_fingerprint_sha256"]
    assert len(auth_fp) == 64

    res_missing_video = verify_bundle(bundle)
    assert res_missing_video["failure_type"] == "PACKET_BYTES_UNVERIFIED"

    # A self-consistent signature is unverified only when the actual bytes match.
    res_unverified = verify_bundle(bundle, raw_video_path=raw_video_path)
    assert res_unverified["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"
    assert res_unverified["signer_fingerprint"] == auth_fp

    # Verification with the registered fingerprint succeeds for the same bytes.
    res_pass = verify_bundle(bundle, raw_video_path=raw_video_path, trusted_fingerprint=auth_fp)
    assert res_pass["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert res_pass["timestamp_trust_status"] == "SIMULATED"

    # Re-sign the same byte-matching bundle with a different key.
    attacker_signer = ForensicSigner()
    original = bundle["manifest"]
    attacker_manifest = EvidenceManifestManager.create_manifest_dict(
        evidence_id=original["evidence_id"],
        case_id=original["case_id"],
        file_sha256=original["file_sha256"],
        file_sha3_256=original["file_sha3_256"],
        stream_params_hash=original["stream_params_hash"],
        chain_root=original["chain_root"],
        merkle_root=original["merkle_root"],
        total_frames=original["total_frames"],
        pinned_decoder="attacker-selected-decoder-label",
        retention_policy=original["retention_policy"],
        packet_ranges=original["packet_ranges"],
    )
    attacker_bundle = copy.deepcopy(bundle)
    attacker_bundle["manifest"] = EvidenceManifestManager.sign_manifest(attacker_manifest, attacker_signer)

    res_unanchored_attacker = verify_bundle(attacker_bundle, raw_video_path=raw_video_path)
    assert res_unanchored_attacker["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"
    assert res_unanchored_attacker["signer_fingerprint"] != auth_fp

    # A trust anchor mismatch fails after packet byte validation.
    res_fail_fp = verify_bundle(attacker_bundle, raw_video_path=raw_video_path, trusted_fingerprint=auth_fp)
    assert res_fail_fp["verdict"] == "FAIL"
    assert res_fail_fp["failure_type"] == "SIGNER_NOT_TRUSTED"
    assert res_fail_fp["first_failing_index"] is None

    # 5. Verification fails with SIGNER_NOT_TRUSTED against trusted key file
    trusted_key_file = tmp_path / "trusted_officer.pem"
    trusted_key_file.write_text(original["public_key_pem"], encoding="utf-8")

    res_fail_file = verify_bundle(attacker_bundle, raw_video_path=raw_video_path, trusted_key_path=str(trusted_key_file))
    assert res_fail_file["verdict"] == "FAIL"
    assert res_fail_file["failure_type"] == "SIGNER_NOT_TRUSTED"
    assert res_fail_file["first_failing_index"] is None



def test_append_only_audit_log_and_trigger_enforcement(temp_db_session):
    case_id = "CASE-AUDIT-TEST"
    logger = ForensicAuditLogger(temp_db_session, case_id)

    log1 = logger.log_event("INTAKE_BEGUN", "Analyst-1", {"file": "video.mp4"})
    log2 = logger.log_event("MANIFEST_SEALED", "Reviewer-1", {"chain_root": "abc..."})

    assert log2.seq == 2
    assert log2.prev_entry_hash == log1.entry_hash

    # Audit log verification passes
    is_valid, fail_seq, msg = ForensicAuditLogger.verify_case_audit_log(temp_db_session, case_id)
    assert is_valid is True

    # Database Trigger Enforcement: UPDATE or DELETE must raise Exception
    import sqlalchemy.exc
    with pytest.raises(sqlalchemy.exc.DatabaseError):
        temp_db_session.query(AuditLog).filter(AuditLog.id == log1.id).update({"actor": "Mallory"})
        temp_db_session.commit()
    temp_db_session.rollback()

    with pytest.raises(sqlalchemy.exc.DatabaseError):
        temp_db_session.query(AuditLog).filter(AuditLog.id == log1.id).delete()
        temp_db_session.commit()
    temp_db_session.rollback()


def test_merkle_tree_all_sizes_solitary_promotion_and_forged_proofs():
    """Task 11: Validate Merkle tree edge cases: N=1, odd (3, 5, 7), power-of-two (2, 4, 8, 16) and forged proofs."""
    test_sizes = [1, 2, 3, 4, 5, 7, 8, 16]

    for n in test_sizes:
        hashes = [bytes.fromhex(f"{i:02x}" * 32) for i in range(n)]
        tree = MerkleTree(hashes)
        root = tree.root_hex
        assert len(root) == 64

        # Verify inclusion proof for every single element
        for i in range(n):
            proof = tree.get_proof(i)
            assert verify_merkle_proof(i, hashes[i], proof, root) is True

            # Forged element hash must fail
            forged_hash = bytes.fromhex("ee" * 32) if hashes[i] != bytes.fromhex("ee" * 32) else bytes.fromhex("dd" * 32)
            assert verify_merkle_proof(i, forged_hash, proof, root) is False

            # Forged proof sibling must fail if proof non-empty
            if proof:
                tampered_proof = copy.deepcopy(proof)
                tampered_proof[0] = {
                    "direction": "right" if tampered_proof[0]["direction"] == "left" else "left",
                    "hash": "99" * 32
                }
                assert verify_merkle_proof(i, hashes[i], tampered_proof, root) is False


def test_worm_storage_deletion_prohibited(tmp_path, test_video_path):
    """Task 2: Verify deletion is prohibited on both LocalSimulatedWORM and S3MinIOObjectLockStorage."""
    from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM, S3MinIOObjectLockStorage

    # 1. LocalSimulatedWORM
    local_worm = LocalSimulatedWORM(evidence_dir=tmp_path / "local_worm")
    res = local_worm.store_evidence(test_video_path, evidence_id="EVID-DEL-01")
    stored_path = Path(res["storage_path"])

    with pytest.raises(PermissionError, match="WORM Violation"):
        local_worm.delete_evidence(stored_path)

    # 2. S3MinIOObjectLockStorage
    s3_worm = S3MinIOObjectLockStorage(access_key="test-access-key", secret_key="test-secret-key")
    with pytest.raises(PermissionError, match="strictly blocks deletion"):
        s3_worm.delete_evidence("s3://cctv-evidence-locked/EVID-DEL-01.mp4")


def test_s3_storage_requires_service_retention_and_readback(tmp_path):
    import io
    from cctv_forensics.m2_integrity.storage import S3MinIOObjectLockStorage

    class FakeS3:
        def __init__(self, mode="COMPLIANCE", corrupt_readback=False):
            self.mode = mode
            self.corrupt_readback = corrupt_readback
            self.data = b""
            self.retain_until = None
            self.exists = False

        def head_bucket(self, **kwargs):
            return {}

        def get_object_lock_configuration(self, **kwargs):
            return {"ObjectLockConfiguration": {"ObjectLockEnabled": "Enabled"}}

        def list_object_versions(self, **kwargs):
            return {"Versions": [], "DeleteMarkers": [], "IsTruncated": False}

        def put_object(self, **kwargs):
            self.data = kwargs["Body"].read()
            self.retain_until = kwargs["ObjectLockRetainUntilDate"]
            self.exists = True
            return {}

        def head_object(self, **kwargs):
            if not self.exists:
                class MissingObject(Exception):
                    response = {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}}
                raise MissingObject("object not found")
            return {
                "ObjectLockMode": self.mode,
                "ObjectLockRetainUntilDate": self.retain_until,
                "ContentLength": len(self.data),
            }

        def get_object(self, **kwargs):
            data = self.data + b"corrupt" if self.corrupt_readback else self.data
            return {"Body": io.BytesIO(data)}

    source = tmp_path / "evidence.bin"
    source.write_bytes(b"raw-evidence")
    fake_s3 = FakeS3()
    storage = S3MinIOObjectLockStorage(
        access_key="test-access-key", secret_key="test-secret-key", s3_client=fake_s3
    )
    result = storage.store_evidence(source, "CASE-H2-01", retention_days=3)
    assert result["compliance_mode"] is True
    assert result["lock_status"] == "locked_compliance_verified"
    assert result["readback_sha256"] == result["sha256"]

    governance_s3 = FakeS3(mode="GOVERNANCE")
    governance_storage = S3MinIOObjectLockStorage(
        access_key="test-access-key", secret_key="test-secret-key", s3_client=governance_s3
    )
    with pytest.raises(RuntimeError, match="Object retention was not confirmed"):
        governance_storage.store_evidence(source, "CASE-H2-02", retention_days=3)

    corrupt_s3 = FakeS3(corrupt_readback=True)
    corrupt_storage = S3MinIOObjectLockStorage(
        access_key="test-access-key", secret_key="test-secret-key", s3_client=corrupt_s3
    )
    with pytest.raises(ValueError, match="read-back hash mismatch"):
        corrupt_storage.store_evidence(source, "CASE-H2-03", retention_days=3)


def test_s3_verify_on_read_hashes_remote_object():
    import io
    from cctv_forensics.m2_integrity.storage import S3MinIOObjectLockStorage

    class FakeS3:
        objects = {
            "CASE-H2-04.mp4": b"corrupted remote bytes",
            "primary.mp4": b"trusted replica bytes",
            "replica-good.mp4": b"trusted replica bytes",
            "replica-bad.mp4": b"altered replica bytes",
        }

        def get_object(self, **kwargs):
            return {"Body": io.BytesIO(self.objects[kwargs["Key"]])}

    storage = S3MinIOObjectLockStorage(
        access_key="test-access-key", secret_key="test-secret-key", s3_client=FakeS3()
    )
    assert storage.verify_on_read(
        "s3://cctv-evidence-locked/CASE-H2-04.mp4", "0" * 64
    ) is False
    scrub = storage.scrub_replicas(
        "s3://cctv-evidence-locked/primary.mp4",
        [
            "s3://cctv-evidence-locked/replica-good.mp4",
            "s3://cctv-evidence-locked/replica-bad.mp4",
        ],
    )
    assert scrub["is_healthy"] is False
    assert scrub["valid_replicas_count"] == 1
    assert scrub["discrepancies"][0]["error"] == "HASH_MISMATCH"


