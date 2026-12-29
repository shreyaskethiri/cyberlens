"""Offline acceptance tests using a genuine DigiCert RFC 3161 fixture."""

import base64
import hashlib
import json
from pathlib import Path

from cctv_forensics.m2_integrity.signer import RFC3161Client

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "rfc3161"


def load_fixture():
    provenance = json.loads(
        (FIXTURE / "provenance.json").read_text(encoding="utf-8-sig")
    )

    assert len(provenance["hashes_sha256"]) == 7

    for name, expected in provenance["hashes_sha256"].items():
        actual = hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest()
        assert actual.lower() == expected.lower(), name

    token = {
        "is_simulated": False,
        "provider_type": "RFC3161_QUALIFIED_TSA",
        "token_der_b64": base64.b64encode(
            (FIXTURE / "timestamp-token.der").read_bytes()
        ).decode("ascii"),
    }
    digest = hashlib.sha256((FIXTURE / "evidence.txt").read_bytes()).hexdigest()

    return token, digest


def test_real_digicert_timestamp_is_trusted():
    token, digest = load_fixture()
    result = RFC3161Client().verify_timestamp_token_detailed(
        token, digest,
        tsa_ca_file=str(FIXTURE / "tsa-trust-bundle.pem"),
    )
    assert result["status"] == "TRUSTED", result


def test_real_digicert_timestamp_rejects_wrong_imprint():
    token, _ = load_fixture()
    result = RFC3161Client().verify_timestamp_token_detailed(
        token, "00" * 32,
        tsa_ca_file=str(FIXTURE / "tsa-trust-bundle.pem"),
    )
    assert result["status"] == "INVALID", result


def test_real_digicert_timestamp_rejects_incomplete_chain():
    token, digest = load_fixture()
    result = RFC3161Client().verify_timestamp_token_detailed(
        token, digest,
        tsa_ca_file=str(FIXTURE / "tsa-root.pem"),
    )
    assert result["status"] == "UNTRUSTED", result
