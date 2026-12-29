"""Security tests for standalone bundle verification's evidence handoff."""

import hashlib
from pathlib import Path

import pytest

from cctv_forensics.m2_integrity.packet_verifier import verify_packet_ranges as real_verify_packet_ranges
from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.verifier import standalone_verifier


@pytest.fixture(scope="module")
def signed_video_bundle(test_video_path):
    bundle = build_test_baseline_bundle(test_video_path, case_id="CASE-P0-SNAPSHOT-1B")
    return bundle, Path(test_video_path)


def _verify(bundle, evidence_path):
    fingerprint = bundle["manifest"]["signer_fingerprint_sha256"]
    return standalone_verifier.verify_bundle(
        bundle, raw_video_path=str(evidence_path), trusted_fingerprint=fingerprint
    )


def test_modified_replay_package_evidence_is_rejected_before_packet_processing(
    signed_video_bundle, tmp_path, monkeypatch
):
    bundle, original = signed_video_bundle
    modified = tmp_path / "modified.mp4"
    modified.write_bytes(original.read_bytes())
    data = bytearray(modified.read_bytes())
    data[len(data) // 2] ^= 0x01
    modified.write_bytes(data)
    calls = []
    def observe(path, ranges, **kwargs):
        calls.append(Path(path))
        return real_verify_packet_ranges(path, ranges, **kwargs)
    monkeypatch.setattr(standalone_verifier, "verify_packet_ranges", observe)

    result = _verify(bundle, modified)

    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert calls and calls[0] != modified


def test_replacement_after_snapshot_does_not_redirect_packet_processing(
    signed_video_bundle, tmp_path, monkeypatch
):
    bundle, original = signed_video_bundle
    replacement = tmp_path / "replacement.mp4"
    replacement.write_bytes(b"replacement evidence")
    processing_source = tmp_path / "processing-source.mp4"
    processing_source.write_bytes(original.read_bytes())
    observed = {}

    def replace_original_then_check(path, packet_ranges, expected_sha256=None, expected_sha3_256=None):
        path = Path(path)
        observed["processing_path"] = path
        observed["processing_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()
        processing_source.write_bytes(replacement.read_bytes())
        return real_verify_packet_ranges(path, packet_ranges, expected_sha256=expected_sha256, expected_sha3_256=expected_sha3_256)

    monkeypatch.setattr(standalone_verifier, "verify_packet_ranges", replace_original_then_check)
    result = _verify(bundle, processing_source)

    assert observed["processing_path"] != processing_source
    assert observed["processing_hash"] == bundle["manifest"]["file_sha256"]
    assert result["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"


def test_incorrect_registered_digest_stops_processing(signed_video_bundle, monkeypatch):
    bundle, original = signed_video_bundle
    tampered_bundle = {**bundle, "manifest": dict(bundle["manifest"])}
    tampered_bundle["manifest"]["file_sha256"] = "0" * 64
    tampered_bundle["manifest"] = EvidenceManifestManager.sign_manifest(
        tampered_bundle["manifest"], ForensicSigner()
    )
    calls = []
    def observe(path, ranges, **kwargs):
        calls.append(Path(path))
        return real_verify_packet_ranges(path, ranges, **kwargs)
    monkeypatch.setattr(standalone_verifier, "verify_packet_ranges", observe)

    result = _verify(tampered_bundle, original)

    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "FILE_HASH_MISMATCH"
    assert result["localization"]["kind"] == "non_packet"
    assert calls and calls[0] != original


def test_redirected_symlink_path_is_rejected(signed_video_bundle, tmp_path):
    bundle, original = signed_video_bundle
    redirected = tmp_path / "redirect.mp4"
    try:
        redirected.symlink_to(original)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable for this test account")

    result = _verify(bundle, redirected)

    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "VIDEO_SNAPSHOT_INVALID"


def test_packet_verifier_receives_only_the_verified_snapshot(signed_video_bundle, monkeypatch):
    bundle, original = signed_video_bundle
    observed = {}

    def observe(path, ranges, expected_sha256=None, expected_sha3_256=None):
        path = Path(path)
        observed["path"] = path
        observed["expected_sha256"] = expected_sha256
        assert path != original
        assert hashlib.sha256(path.read_bytes()).hexdigest() == bundle["manifest"]["file_sha256"]
        return real_verify_packet_ranges(path, ranges, expected_sha256=expected_sha256, expected_sha3_256=expected_sha3_256)

    monkeypatch.setattr(standalone_verifier, "verify_packet_ranges", observe)
    result = _verify(bundle, original)

    assert result["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert observed["expected_sha256"] == bundle["manifest"]["file_sha256"]
    assert not observed["path"].exists()  # Temporary snapshot is removed after verification.
