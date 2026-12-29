"""Synthetic adversarial tests for standalone evidence package validation."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.verifier import standalone_verifier as verifier
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.audit_checkpoint import create_audit_checkpoint
from cctv_forensics.m2_integrity.audit_log import compute_audit_entry_hash, compute_audit_genesis
from cctv_forensics.shared.crypto import export_public_key_pem


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    directory = tmp_path_factory.mktemp("standalone_hardening")
    video = directory / "synthetic.mp4"
    generate_synthetic_cctv_video(str(video), num_frames=8)
    return build_test_baseline_bundle(str(video), case_id="CASE-STANDALONE-HARDENING")


def test_valid_evidence_passes_with_explicit_signer_anchor(package):
    result = verifier.verify_bundle(
        package, raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
    )
    assert result["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["timestamp_trust_status"] == "SIMULATED"
    assert result["audit_status"] == "NOT_INCLUDED"


@pytest.mark.parametrize(
    ("mutation", "failure"),
    [
        (lambda b: b.update(manifest=[]), "MANIFEST_INVALID"),
        (lambda b: b["manifest"].update(version="future-v99"), "MANIFEST_VERSION_UNSUPPORTED"),
        (lambda b: b["manifest"].pop("case_id"), "MANIFEST_FIELDS_MISSING"),
        (lambda b: b["manifest"].update(file_sha256=42), "MANIFEST_HASH_INVALID"),
        (lambda b: b["manifest"].update(hash_algorithm="MD5"), "MANIFEST_FIELDS_UNSUPPORTED"),
        (lambda b: b.update(frames={}), "FRAME_RECORDS_INVALID"),
        (lambda b: b["frames"][0].update(pts="zero"), "FRAME_RECORDS_INVALID"),
        (lambda b: b["manifest"].update(timestamp_provider="LOCAL"), "TIMESTAMP_UNVERIFIED"),
        (lambda b: b["manifest"].update(tsa_token=None), "TIMESTAMP_MISSING"),
        (lambda b: b.update(unexpected="value"), "BUNDLE_FIELDS_INVALID"),
    ],
)
def test_malformed_package_fields_fail_closed(package, mutation, failure):
    altered = copy.deepcopy(package)
    mutation(altered)
    result = verifier.verify_bundle(altered, raw_video_path=package["video_path"])
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == failure


def test_bad_signature_and_substituted_embedded_key_fail(package):
    invalid_sig = copy.deepcopy(package)
    invalid_sig["manifest"]["signature_hex"] = "0" * 128
    result = verifier.verify_bundle(invalid_sig, raw_video_path=package["video_path"])
    assert result["failure_type"] == "MANIFEST_SIGNATURE_INVALID"

    substituted = copy.deepcopy(package)
    attacker = ForensicSigner()
    substituted["manifest"]["public_key_pem"] = attacker.public_key_pem
    result = verifier.verify_bundle(substituted, raw_video_path=package["video_path"])
    assert result["failure_type"] == "MANIFEST_SIGNATURE_INVALID"


def test_simulated_token_tamper_is_invalid_not_trusted(package):
    altered = copy.deepcopy(package)
    altered["manifest"]["tsa_token"]["tsa_payload"]["imprint_hash"] = "0" * 64
    result = verifier.verify_bundle(
        altered, raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
    )
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "TIMESTAMP_TOKEN_MISMATCH"


def test_malformed_audit_chains_fail_and_missing_audit_is_reported(package):
    bad = copy.deepcopy(package)
    bad["audit_logs"] = [{"seq": 1, "prev_entry_hash": "bad", "entry_hash": "bad", "payload": {}}]
    result = verifier.verify_bundle(
        bad, raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
    )
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "AUDIT_CHAIN_BROKEN"

    missing = verifier.verify_bundle(
        package, raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
    )
    assert missing["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert missing["audit_status"] == "NOT_INCLUDED"

    duplicated = copy.deepcopy(package)
    duplicated["audit_logs"] = [
        {"seq": 1, "prev_entry_hash": "0" * 64, "entry_hash": "1" * 64, "payload": {}},
        {"seq": 1, "prev_entry_hash": "1" * 64, "entry_hash": "2" * 64, "payload": {}},
    ]
    duplicate_result = verifier.verify_bundle(
        duplicated, raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
    )
    assert duplicate_result["verdict"] == "FAIL"
    assert duplicate_result["failure_type"] == "AUDIT_CHAIN_BROKEN"


def test_duplicate_keys_and_oversized_bundle_are_rejected(tmp_path, monkeypatch):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"manifest":{},"manifest":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        verifier._load_bundle_file(str(duplicate))

    too_large = tmp_path / "oversized.json"
    too_large.write_bytes(b"{} " * 5)
    monkeypatch.setattr(verifier, "MAX_BUNDLE_JSON_BYTES", 8)
    with pytest.raises(ValueError, match="limit"):
        verifier._load_bundle_file(str(too_large))


def test_symlink_package_path_is_rejected(tmp_path):
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "linked.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable for this test account")
    with pytest.raises(ValueError, match="regular non-symlink"):
        verifier._load_bundle_file(str(link))


def test_embedded_path_traversal_is_never_used(package):
    altered = copy.deepcopy(package)
    altered["video_path"] = "..\\..\\sensitive\\evidence.mp4"
    result = verifier.verify_bundle(altered)
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "PACKET_BYTES_UNVERIFIED"


def test_cli_json_is_machine_readable_and_does_not_leak_paths(package, tmp_path):
    bundle_path = tmp_path / "valid.json"
    bundle_path.write_text(json.dumps(package), encoding="utf-8")
    trusted = package["manifest"]["signer_fingerprint_sha256"]
    command = [
        sys.executable, "-m", "cctv_forensics.verifier.standalone_verifier",
        "--bundle", str(bundle_path), "--video", package["video_path"],
        "--trusted-fingerprint", trusted, "--json",
    ]
    passed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert passed.returncode == 10
    assert json.loads(passed.stdout)["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{truncated", encoding="utf-8")
    failed = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.verifier.standalone_verifier", "--bundle", str(malformed), "--json"],
        capture_output=True, text=True, check=False,
    )
    output = json.loads(failed.stdout)
    assert failed.returncode == 64
    assert output["verdict"] == "FAIL"
    assert output["failure_type"] == "BUNDLE_READ_FAILED"
    assert str(malformed) not in failed.stdout


def test_cli_without_trusted_anchor_never_returns_success(package, tmp_path):
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(package), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.verifier.standalone_verifier",
         "--bundle", str(bundle_path), "--video", package["video_path"], "--json"],
        capture_output=True, text=True, check=False,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 10
    assert payload["verdict"] == "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"


@pytest.mark.parametrize(
    ("result", "expected_code"),
    [
        ({"verdict": "PASS"}, 0),
        ({"verdict": "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED"}, 10),
        ({"verdict": "FAIL", "failure_type": "CHAIN_MISMATCH"}, 20),
        ({"verdict": "FAIL", "failure_type": "BUNDLE_READ_FAILED"}, 64),
    ],
)
def test_cli_exit_code_contract_in_subprocess(package, tmp_path, result, expected_code):
    bundle_path = tmp_path / "cli-code-bundle.json"
    bundle_path.write_text(json.dumps({"manifest": {}, "frames": []}), encoding="utf-8")
    code = (
        "import sys; from cctv_forensics.verifier import standalone_verifier as v; "
        f"v.verify_bundle=lambda *a,**k: {result!r}; "
        f"sys.argv=['standalone_verifier','--bundle',r'{bundle_path}','--json']; "
        "raise SystemExit(v.main())"
    )
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert process.returncode == expected_code
    assert json.loads(process.stdout)["verdict"] == result["verdict"]


def test_standalone_requires_separate_trusted_keys_for_external_audit_checkpoint(package, tmp_path):
    altered = copy.deepcopy(package)
    case_id = altered["manifest"]["case_id"]
    payload = {"seq": 1, "case_id": case_id, "action": "SYNTHETIC", "actor": "test", "details": {"n": 1}, "timestamp": "2026-01-01T00:00:00+00:00"}
    previous = compute_audit_genesis(case_id)
    entry = {
        "seq": 1,
        "prev_entry_hash": previous,
        "entry_hash": compute_audit_entry_hash(previous, payload),
        "payload": payload,
    }
    altered["audit_logs"] = [entry]
    signing_key = ed25519.Ed25519PrivateKey.generate()
    trusted = {"test-checkpoint": export_public_key_pem(signing_key.public_key()).decode("utf-8")}
    checkpoint = create_audit_checkpoint(
        case_id,
        [{**entry, "case_id": case_id}],
        signing_key,
        "test-checkpoint",
    )
    verified = verifier.verify_bundle(
        altered,
        raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
        audit_checkpoints=[checkpoint],
        trusted_audit_keys=trusted,
    )
    assert verified["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert verified["audit_checkpoint_status"] == "TRUSTED_EXTERNAL_CHECKPOINT"

    untrusted = verifier.verify_bundle(
        altered,
        raw_video_path=package["video_path"],
        trusted_fingerprint=package["manifest"]["signer_fingerprint_sha256"],
        audit_checkpoints=[checkpoint],
        trusted_audit_keys=None,
    )
    assert untrusted["verdict"] == "FAIL"
    assert untrusted["failure_type"] == "AUDIT_CHECKPOINT_TRUST_MISSING"
