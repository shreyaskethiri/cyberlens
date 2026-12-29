"""Offline tests for durable RFC 3161 acquisition evidence."""

import hashlib
import json
import urllib.error
from pathlib import Path

import pytest

from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner, RFC3161Client, TimestampCaptureError
from cctv_forensics.m2_integrity.timestamp_capture import TimestampCaptureWriter, verify_timestamp_capture
from cctv_forensics.shared.canonical_json import canonical_json_sha256
from cctv_forensics.tests.test_h3_rfc3161 import _generate_openssl_token
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.verifier.standalone_verifier import verify_bundle


class _LocalTestTSA(RFC3161Client):
    PROVIDER_TYPE = "TEST_TSA"

    def generate_timestamp_token(self, digest):
        return {
            "is_simulated": False,
            "provider_type": "TEST_TSA",
            "token_der_b64": "AA==",
            "tsa_payload": {"imprint_hash": digest},
        }


class _Response:
    status = 200

    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body


def _unsigned_manifest():
    return {
        "version": "CCTVFORENSIC-v2",
        "evidence_id": "capture-test-evidence",
        "case_id": "capture-test-case",
        "file_sha256": "1" * 64,
        "file_sha3_256": "2" * 64,
        "stream_params_hash": "3" * 64,
        "chain_root": "4" * 64,
        "merkle_root": "5" * 64,
        "total_frames": 0,
        "pinned_decoder": "synthetic",
        "retention_policy": {},
        "packet_ranges": [],
        "verified_snapshot": {
            "snapshot_id": "a" * 32,
            "size_bytes": 1,
            "sha256": "1" * 64,
            "sha3_256": "2" * 64,
            "created_at": "2026-11-21T00:00:00Z",
            "source_device": 1,
            "source_inode": 2,
            "source_mtime_ns": 3,
            "snapshot_device": 4,
            "snapshot_inode": 5,
        },
    }


def _manifest_imprint(unsigned, signer, capture_id):
    signable = dict(unsigned)
    signable["signer_fingerprint_sha256"] = hashlib.sha256(
        signer.public_key_pem.strip().encode("utf-8")
    ).hexdigest().lower()
    signable["timestamp_provider"] = "TEST_TSA"
    signable["verified_snapshot"] = {
        **signable["verified_snapshot"],
        "timestamp_capture": {
            "schema": "PS09-RFC3161-CAPTURE-v1",
            "capture_id": capture_id,
            "relative_path": f"{unsigned['evidence_id']}/{capture_id}/capture_manifest.json",
        },
    }
    return canonical_json_sha256(signable)


def _response_for_hash(tmp_path, monkeypatch, imprint):
    work = tmp_path / "local-tsa"
    _generate_openssl_token(work, imprint)
    response_der = (work / "response.tsr").read_bytes()
    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_kw: _Response(response_der))
    return work / "ca.crt", response_der


def test_local_test_tsa_capture_preserves_artifacts_and_binds_manifest(tmp_path, monkeypatch):
    unsigned = _unsigned_manifest()
    capture_id = "1" * 32
    class _FixedUUID:
        hex = capture_id
    monkeypatch.setattr("cctv_forensics.m2_integrity.timestamp_capture.uuid.uuid4", lambda: _FixedUUID())
    signer = ForensicSigner(
        tsa_provider=_LocalTestTSA(tsa_url="http://127.0.0.1:1/tsa"),
        timestamp_capture_dir=tmp_path / "captures",
        require_timestamp_capture=True,
    )
    imprint = _manifest_imprint(unsigned, signer, capture_id)
    ca_file, response_der = _response_for_hash(tmp_path, monkeypatch, imprint)
    stable_trust_copy = tmp_path / "stable-trust-anchor.pem"
    stable_trust_copy.write_bytes(ca_file.read_bytes())
    signer.tsa_ca_file = ca_file

    def replace_anchor_after_request(*_args, **_kwargs):
        ca_file.write_bytes(b"replacement CA installed after capture hashed the original bytes")
        return _Response(response_der)
    monkeypatch.setattr("urllib.request.urlopen", replace_anchor_after_request)

    signed, reference = EvidenceManifestManager.sign_manifest_with_capture(unsigned, signer)

    assert signed["timestamp_provider"] == "TEST_TSA"
    assert signed["tsa_token"]["provider_type"] == "TEST_TSA"
    assert reference["status"] == "TEST_TSA_ONLY"
    capture_path = signer.timestamp_capture_dir / reference["relative_path"]
    capture = verify_timestamp_capture(
        capture_path, signer.public_key_pem, signed,
        capture_root=signer.timestamp_capture_dir,
        tsa_ca_file=stable_trust_copy,
    )
    assert capture["is_valid"] is True, capture

    # A valid signed capture must fail closed without an authorized root.
    missing_root = verify_timestamp_capture(
        capture_path,
        signer.public_key_pem,
        signed,
        tsa_ca_file=stable_trust_copy,
    )
    assert missing_root["is_valid"] is False
    assert "capture_root" in missing_root["reason"]
    payload = capture["payload"]
    directory = capture_path.parent
    assert (directory / "response.tsr").read_bytes() == response_der
    assert (directory / "token.der").read_bytes() == __import__("base64").b64decode(
        signed["tsa_token"]["token_der_b64"], validate=True
    )
    assert payload["tst_info"]["message_imprint_digest_hex"] == imprint
    assert payload["trust_anchor"]["sha256"] == hashlib.sha256(stable_trust_copy.read_bytes()).hexdigest()
    assert (directory / "certificates" / "trust-anchor.pem").read_bytes() == stable_trust_copy.read_bytes()
    for name, metadata in payload["artifacts"].items():
        artifact = directory / name
        assert artifact.stat().st_size == metadata["size_bytes"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == metadata["sha256"]
    request_der = (directory / "request.tsq").read_bytes()
    from pyasn1.codec.der import decoder, encoder
    from pyasn1_modules import rfc3161
    request, remainder = decoder.decode(request_der, asn1Spec=rfc3161.TimeStampReq())
    assert not remainder and encoder.encode(request) == request_der
    assert bytes(request["messageImprint"]["hashedMessage"]) == bytes.fromhex(imprint)
    assert bool(request["certReq"]) is True
    assert payload["verification"]["status"] == "TRUSTED"
    assert reference["status"] != "TRUSTED"  # TEST_TSA never becomes production-trusted.
    response_path = directory / "response.tsr"
    response_path.write_bytes(response_path.read_bytes() + b"tamper")
    tampered = verify_timestamp_capture(
        capture_path,
        signer.public_key_pem,
        signed,
        capture_root=signer.timestamp_capture_dir,
        tsa_ca_file=stable_trust_copy,
    )
    assert tampered["is_valid"] is False


def test_failed_acquisition_preserves_signed_request_capture(tmp_path, monkeypatch):
    unsigned = _unsigned_manifest()
    signer = ForensicSigner(
        tsa_provider=_LocalTestTSA(tsa_url="http://127.0.0.1:1/tsa"),
        timestamp_capture_dir=tmp_path / "captures",
        tsa_ca_file=tmp_path / "unused-ca.pem",
        require_timestamp_capture=True,
    )
    signer.tsa_ca_file.write_bytes(b"not used: acquisition fails before verification")
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(urllib.error.URLError("offline test")),
    )
    with pytest.raises(TimestampCaptureError) as raised:
        EvidenceManifestManager.sign_manifest_with_capture(unsigned, signer)
    assert raised.value.status == "ACQUISITION_FAILED"
    reference = raised.value.capture_reference
    sidecar = signer.timestamp_capture_dir / reference["relative_path"]
    result = verify_timestamp_capture(
        sidecar,
        signer.public_key_pem,
        capture_root=signer.timestamp_capture_dir,
    )
    assert result["is_valid"] is True
    assert result["payload"]["status"] == "ACQUISITION_FAILED"
    request_path = sidecar.parent / "request.tsq"
    assert request_path.is_file() and request_path.stat().st_size > 0
    assert not (sidecar.parent / "response.tsr").exists()


def test_malformed_response_is_preserved_and_cannot_pass(tmp_path, monkeypatch):
    unsigned = _unsigned_manifest()
    signer = ForensicSigner(
        tsa_provider=_LocalTestTSA(tsa_url="http://127.0.0.1:1/tsa"),
        timestamp_capture_dir=tmp_path / "captures",
        tsa_ca_file=tmp_path / "ca.pem",
        require_timestamp_capture=True,
    )
    signer.tsa_ca_file.write_bytes(b"test trust-anchor bytes")
    raw_response = b"malformed response fixture"
    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_kw: _Response(raw_response))
    with pytest.raises(TimestampCaptureError) as raised:
        EvidenceManifestManager.sign_manifest_with_capture(unsigned, signer)
    assert raised.value.status == "MALFORMED_RESPONSE"
    sidecar = signer.timestamp_capture_dir / raised.value.capture_reference["relative_path"]
    assert (sidecar.parent / "response.tsr").read_bytes() == raw_response
    result = verify_timestamp_capture(
        sidecar,
        signer.public_key_pem,
        capture_root=signer.timestamp_capture_dir,
    )
    assert result["is_valid"] is True
    assert result["payload"]["status"] == "MALFORMED_RESPONSE"


def test_capture_writer_never_overwrites_existing_capture(tmp_path, monkeypatch):
    class _FixedUUID:
        hex = "same-capture-id"

    monkeypatch.setattr("cctv_forensics.m2_integrity.timestamp_capture.uuid.uuid4", lambda: _FixedUUID())
    first = TimestampCaptureWriter(tmp_path / "captures", "no-overwrite-test")
    artifact = first.write_artifact("request.tsq", b"original")
    with pytest.raises(FileExistsError):
        TimestampCaptureWriter(tmp_path / "captures", "no-overwrite-test")
    assert artifact.read_bytes() == b"original"


def test_standalone_rejects_missing_sidecar_for_new_captured_manifest(tmp_path, monkeypatch, test_video_path):
    video_path = Path(test_video_path)
    bundle = build_test_baseline_bundle(str(video_path), case_id="CAPTURE-REQUIRED")
    old = bundle["manifest"]
    unsigned = {
        key: value for key, value in old.items()
        if key not in {"signature_hex", "public_key_pem", "tsa_token", "signer_fingerprint_sha256", "timestamp_provider"}
    }
    unsigned["version"] = "CCTVFORENSIC-v2"
    unsigned["verified_snapshot"] = {
        "snapshot_id": "b" * 32,
        "size_bytes": video_path.stat().st_size,
        "sha256": old["file_sha256"],
        "sha3_256": old["file_sha3_256"],
        "created_at": "2026-11-21T00:00:00Z",
        "source_device": 1,
        "source_inode": 2,
        "source_mtime_ns": 3,
        "snapshot_device": 4,
        "snapshot_inode": 5,
        "timestamp_capture": {
            "schema": "PS09-RFC3161-CAPTURE-v1",
            "capture_id": "2" * 32,
            "relative_path": f"{old['evidence_id']}/{'2' * 32}/capture_manifest.json",
        },
    }
    signer = ForensicSigner(tsa_provider=_LocalTestTSA())
    bundle["manifest"] = EvidenceManifestManager.sign_manifest(unsigned, signer)
    capture_root = tmp_path / "captures"
    capture_root.mkdir()
    ca_file = tmp_path / "test-ca.pem"
    ca_file.write_text("not used because required sidecar is absent", encoding="ascii")
    monkeypatch.setenv("TSA_CAPTURE_DIR", str(capture_root))

    result = verify_bundle(
        bundle,
        trusted_fingerprint=bundle["manifest"]["signer_fingerprint_sha256"],
        tsa_ca_file=str(ca_file),
    )
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "TIMESTAMP_INVALID"


def test_api_rejects_missing_required_capture_before_trusted_timestamp(tmp_path, monkeypatch, test_video_path):
    import json
    from types import SimpleNamespace
    from cctv_forensics.api.routes import verification as api_verification
    from cctv_forensics.database.models import EvidenceObject, StreamMetadata

    video_path = Path(test_video_path)
    file_sha256 = hashlib.sha256(video_path.read_bytes()).hexdigest()
    file_sha3 = __import__("hashlib").sha3_256(video_path.read_bytes()).hexdigest()
    from cctv_forensics.m1_ingest.format_probe import probe_video_stream
    probe = probe_video_stream(video_path)
    stream_hash = canonical_json_sha256({
        "codec": probe["codec_name"], "width": probe["width"], "height": probe["height"],
        "fps": probe["fps"], "total_frames": probe["total_frames"], "scan_type": probe["scan_type"],
    })
    capture_locator = {
        "schema": "PS09-RFC3161-CAPTURE-v1",
        "capture_id": "3" * 32,
        "relative_path": f"api-capture-evidence/{'3' * 32}/capture_manifest.json",
    }
    snapshot = {
        "snapshot_id": "c" * 32,
        "size_bytes": video_path.stat().st_size,
        "sha256": file_sha256,
        "sha3_256": file_sha3,
        "created_at": "2026-11-21T00:00:00Z",
        "source_device": 1,
        "source_inode": 2,
        "source_mtime_ns": 3,
        "snapshot_device": 4,
        "snapshot_inode": 5,
        "timestamp_capture": capture_locator,
    }
    metadata = {
        "version": "CCTVFORENSIC-v2", "evidence_id": "api-capture-evidence",
        "case_id": "api-capture-case", "file_sha256": file_sha256, "file_sha3_256": file_sha3,
        "stream_params_hash": stream_hash, "chain_root": "a" * 64, "merkle_root": "b" * 64,
        "total_frames": 0, "pinned_decoder": "test-decoder", "retention_policy": {"mode": "TEST"},
        "packet_ranges": [], "verified_snapshot": snapshot,
    }
    signer = ForensicSigner(tsa_provider=_LocalTestTSA())
    signed = EvidenceManifestManager.sign_manifest(metadata, signer)
    manifest_row = SimpleNamespace(
        version=signed["version"], chain_root=signed["chain_root"], merkle_root=signed["merkle_root"],
        total_frames=signed["total_frames"], pinned_decoder=signed["pinned_decoder"],
        signature_hex=signed["signature_hex"], public_key_pem=signed["public_key_pem"],
        tsa_token_hex=json.dumps(signed["tsa_token"]), retention_policy_json=json.dumps(signed["retention_policy"]),
        packet_ranges_json=json.dumps(signed["packet_ranges"]), snapshot_metadata_json=json.dumps(signed["verified_snapshot"]),
    )
    evidence = SimpleNamespace(
        id=metadata["evidence_id"], case_id=metadata["case_id"], sha256_hash=file_sha256,
        sha3_256_hash=file_sha3, storage_path=str(video_path), manifest=manifest_row,
    )
    stream = SimpleNamespace(
        codec_name=probe["codec_name"], width=probe["width"], height=probe["height"],
        fps=probe["fps"], total_frames=probe["total_frames"], scan_type=probe["scan_type"],
    )

    class _Query:
        def __init__(self, value): self.value = value
        def filter(self, *_args): return self
        def first(self): return self.value

    class _DB:
        def query(self, model):
            return _Query(evidence if model is EvidenceObject else stream)

    monkeypatch.setattr(api_verification.EvidenceReader, "verify_path", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(api_verification, "find_active_signer", lambda *_args: SimpleNamespace(public_key_pem=signer.public_key_pem))
    monkeypatch.setattr(api_verification.settings, "TSA_CAPTURE_DIR", tmp_path / "captures", raising=False)
    monkeypatch.setattr(api_verification.settings, "TSA_CA_FILE", tmp_path / "ca.pem", raising=False)

    result = api_verification.verify_evidence_endpoint(metadata["evidence_id"], _DB())
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "TIMESTAMP_CAPTURE_INVALID"
