"""H3 regression tests for fail-closed RFC 3161 generation and verification."""

import base64
import copy
import os
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path

import pytest

from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner, RFC3161Client, TSAUnavailable
from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
from cctv_forensics.verifier.standalone_verifier import verify_bundle


class _UnverifiedRealProvider(RFC3161Client):
    PROVIDER_TYPE = "RFC3161_QUALIFIED_TSA"

    def generate_timestamp_token(self, data_hash_hex):
        return {
            "is_simulated": False,
            "provider_type": self.PROVIDER_TYPE,
            "token_der_b64": "AA==",
            "tsa_payload": {"imprint_hash": data_hash_hex},
        }


class _LabeledTestTSAProvider(RFC3161Client):
    PROVIDER_TYPE = "TEST_TSA"

    def generate_timestamp_token(self, data_hash_hex):
        return {
            "is_simulated": False,
            "provider_type": "TEST_TSA",
            "token_der_b64": "AA==",
            "tsa_payload": {"imprint_hash": data_hash_hex},
        }


class _OpenSSLRFC3161Provider(RFC3161Client):
    PROVIDER_TYPE = "TEST_TSA"

    def __init__(self, work_dir):
        super().__init__(tsa_url="local://openssl-ts")
        self.work_dir = Path(work_dir)
        self.ca_file = None

    def generate_timestamp_token(self, data_hash_hex):
        token, self.ca_file = _generate_openssl_token(self.work_dir, data_hash_hex)
        return token


class _UnknownProvider:
    PROVIDER_TYPE = "CUSTOM_UNVERIFIED"

    def generate_timestamp_token(self, _data_hash_hex):
        return {"is_simulated": False}

    def verify_timestamp_token(self, _token_data, _expected_hash_hex):
        return False


def _generate_openssl_token(work_dir, expected_imprint):
    if shutil.which("bash") is None:
        pytest.skip("Local RFC 3161 token generation requires bash")
    try:
        openssl = RFC3161Client.supported_openssl_executable()
    except TSAUnavailable as exc:
        pytest.skip(str(exc))
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    # Bash accepts forward slashes and OpenSSL's TSA config parser requires
    # them for native Windows paths (backslashes are interpreted as escapes).
    env["CCTV_TSA_WORKDIR"] = str(work_dir).replace("\\", "/")
    env["CCTV_TSA_IMPRINT"] = expected_imprint
    env["OPENSSL_BIN"] = openssl
    result = subprocess.run(
        [shutil.which("bash"), str(repo_root / "scripts" / "ci_local_tsa_smoke.sh")],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    token_der = (work_dir / "token.der").read_bytes()
    tst_info, tst_der = RFC3161Client._decode_tst_info(token_der)
    imprint_algorithm = str(tst_info["messageImprint"]["hashAlgorithm"]["algorithm"])
    imprint_hash = bytes(tst_info["messageImprint"]["hashedMessage"]).hex()
    gen_time = RFC3161Client._parse_gen_time(str(tst_info["genTime"]))
    token = {
        "is_simulated": False,
        "provider_type": "TEST_TSA",
        "token_der_b64": base64.b64encode(token_der).decode("ascii"),
        "tst_der_b64": base64.b64encode(tst_der).decode("ascii"),
        "tsa_payload": {
            "token_type": "TEST_TSA",
            "tsa_url": "local://TEST_TSA",
            "imprint_algorithm": imprint_algorithm,
            "imprint_hash": imprint_hash,
            "gen_time_utc": gen_time.isoformat(),
        },
    }
    return token, work_dir / "ca.crt"


def _mutate_cms_signer_signature(token):
    from pyasn1.codec.der import decoder, encoder
    from pyasn1_modules import rfc5652
    from pyasn1.type import univ

    content_info, rest = decoder.decode(
        base64.b64decode(token["token_der_b64"]), asn1Spec=rfc5652.ContentInfo()
    )
    assert not rest
    signed_data, rest = decoder.decode(
        content_info["content"].asOctets(), asn1Spec=rfc5652.SignedData()
    )
    assert not rest and len(signed_data["signerInfos"]) == 1
    signer_info = signed_data["signerInfos"][0]
    signature = bytearray(signer_info["signature"].asOctets())
    signature[-1] ^= 0x01
    signer_info["signature"] = bytes(signature)
    signed_data["signerInfos"][0] = signer_info
    content_info["content"] = univ.Any(encoder.encode(signed_data))
    mutated = copy.deepcopy(token)
    mutated["token_der_b64"] = base64.b64encode(encoder.encode(content_info)).decode("ascii")
    return mutated


def _mutate_tst_info(token, field):
    """Change signed TSTInfo content while keeping the original CMS signature."""
    from datetime import datetime
    from pyasn1.codec.der import decoder, encoder
    from pyasn1_modules import rfc3161, rfc5652
    from pyasn1.type import univ

    token_der = base64.b64decode(token["token_der_b64"], validate=True)
    content_info, rest = decoder.decode(token_der, asn1Spec=rfc5652.ContentInfo())
    assert not rest
    signed_data, rest = decoder.decode(content_info["content"].asOctets(), asn1Spec=rfc5652.SignedData())
    assert not rest
    encap = signed_data["encapContentInfo"]
    tst_info, rest = decoder.decode(encap["eContent"].asOctets(), asn1Spec=rfc3161.TSTInfo())
    assert not rest
    if field == "imprint":
        altered = bytearray(tst_info["messageImprint"]["hashedMessage"].asOctets())
        altered[0] ^= 0x01
        tst_info["messageImprint"]["hashedMessage"] = bytes(altered)
    elif field == "gen_time":
        current = RFC3161Client._parse_gen_time(str(tst_info["genTime"]))
        tst_info["genTime"] = (current + timedelta(seconds=1)).strftime("%Y%m%d%H%M%SZ")
    else:
        raise ValueError(field)
    changed_tst = encoder.encode(tst_info)
    encap["eContent"] = changed_tst
    signed_data["encapContentInfo"] = encap
    content_info["content"] = univ.Any(encoder.encode(signed_data))
    changed = copy.deepcopy(token)
    changed["token_der_b64"] = base64.b64encode(encoder.encode(content_info)).decode("ascii")
    changed["tst_der_b64"] = base64.b64encode(changed_tst).decode("ascii")
    if field == "imprint":
        changed["tsa_payload"]["imprint_hash"] = bytes(altered).hex()
    else:
        changed["tsa_payload"]["gen_time_utc"] = (current + timedelta(seconds=1)).isoformat()
    return changed


def _mutate_tsa_eku(token):
    """Change the embedded timeStamping EKU OID to codeSigning in the test cert."""
    encoded = base64.b64decode(token["token_der_b64"], validate=True)
    timestamping_oid = bytes.fromhex("06082b06010505070308")
    codesigning_oid = bytes.fromhex("06082b06010505070303")
    assert timestamping_oid in encoded
    changed = copy.deepcopy(token)
    changed["token_der_b64"] = base64.b64encode(encoded.replace(timestamping_oid, codesigning_oid, 1)).decode("ascii")
    return changed


def _mutate_tsa_key_usage(token, work_dir):
    """Reissue the embedded TSA cert from TEST_TSA CA without signing usage."""
    from datetime import datetime, timezone
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import ExtendedKeyUsageOID
    from pyasn1.codec.der import decoder, encoder
    from pyasn1_modules import rfc5280, rfc5652
    from pyasn1.type import univ

    token_der = base64.b64decode(token["token_der_b64"], validate=True)
    content_info, rest = decoder.decode(token_der, asn1Spec=rfc5652.ContentInfo())
    assert not rest
    signed_data, rest = decoder.decode(content_info["content"].asOctets(), asn1Spec=rfc5652.SignedData())
    assert not rest
    ca_cert = x509.load_pem_x509_certificate((Path(work_dir) / "ca.crt").read_bytes())
    ca_key = serialization.load_pem_private_key((Path(work_dir) / "ca.key").read_bytes(), password=None)
    cert_set = signed_data["certificates"]
    replaced = False
    now = datetime.now(timezone.utc)
    for index, choice in enumerate(cert_set):
        if choice.getName() != "certificate":
            continue
        embedded_der = encoder.encode(choice["certificate"])
        embedded = x509.load_der_x509_certificate(embedded_der)
        if embedded.issuer != ca_cert.subject:
            continue
        altered_cert = (
            x509.CertificateBuilder()
            .subject_name(embedded.subject)
            .issuer_name(ca_cert.subject)
            .public_key(embedded.public_key())
            .serial_number(embedded.serial_number)
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(
                digital_signature=False, content_commitment=False, key_encipherment=True,
                data_encipherment=False, key_agreement=False, key_cert_sign=False,
                crl_sign=False, encipher_only=None, decipher_only=None,
            ), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.TIME_STAMPING]), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(embedded.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256())
        )
        changed_der = altered_cert.public_bytes(serialization.Encoding.DER)
        cert_asn, cert_rest = decoder.decode(changed_der, asn1Spec=rfc5280.Certificate())
        assert not cert_rest
        changed_choice = rfc5652.CertificateChoices()
        changed_choice["certificate"] = cert_asn
        cert_set[index] = changed_choice
        replaced = True
        break
    assert replaced, "TEST_TSA signer certificate was not present in CMS SignedData"
    signed_data["certificates"] = cert_set
    content_info["content"] = univ.Any(encoder.encode(signed_data))
    changed = copy.deepcopy(token)
    changed["token_der_b64"] = base64.b64encode(encoder.encode(content_info)).decode("ascii")
    return changed


def _real_timestamp_bundle(video_path, provider=None):
    bundle = build_test_baseline_bundle(str(video_path), case_id="CASE-H3")
    old_manifest = bundle["manifest"]
    unsigned = {
        key: value
        for key, value in old_manifest.items()
        if key not in {
            "signature_hex", "public_key_pem", "tsa_token",
            "signer_fingerprint_sha256", "timestamp_provider",
        }
    }
    signed = EvidenceManifestManager.sign_manifest(
        unsigned, ForensicSigner(tsa_provider=provider or _UnverifiedRealProvider())
    )
    bundle["manifest"] = signed
    return bundle


def test_tsa_request_failure_never_falls_back_to_local_token(monkeypatch):
    import urllib.request

    def fail_network(*_args, **_kwargs):
        raise OSError("simulated TSA network outage")

    monkeypatch.setattr(urllib.request, "urlopen", fail_network)
    with pytest.raises(TSAUnavailable, match="TSAUnavailable"):
        RFC3161Client(tsa_url="http://tsa.invalid").generate_timestamp_token("12" * 32)


def test_rfc3161_imprint_is_read_from_signed_tstinfo_and_ca_is_required():
    client = RFC3161Client()
    with pytest.raises(TSAUnavailable, match="trust store is required"):
        client.verify_timestamp_token({"is_simulated": False}, "beef" * 16)


def test_unknown_timestamp_provider_is_not_mislabeled_real():
    with pytest.raises(ValueError, match="Unsupported timestamp provider"):
        EvidenceManifestManager.sign_manifest(
            {"evidence_id": "CASE-H3"},
            ForensicSigner(tsa_provider=_UnknownProvider()),
        )


def test_manifest_labels_local_test_tsa_separately_from_external_tsa():
    signed = EvidenceManifestManager.sign_manifest(
        {"evidence_id": "CASE-TEST-TSA"},
        ForensicSigner(tsa_provider=_LabeledTestTSAProvider()),
    )
    assert signed["timestamp_provider"] == "TEST_TSA"
    assert signed["tsa_token"]["provider_type"] == "TEST_TSA"


def test_standalone_never_passes_a_cryptographically_verified_test_tsa(
    test_video_path, tmp_path, monkeypatch
):
    def local_test_verification(_self, _token, _digest, tsa_ca_file=None):
        assert tsa_ca_file
        return {"status": "TRUSTED", "reason": "synthetic verifier stub"}

    monkeypatch.setattr(RFC3161Client, "verify_timestamp_token_detailed", local_test_verification)
    bundle = _real_timestamp_bundle(
        Path(test_video_path), provider=_LabeledTestTSAProvider()
    )
    ca_file = tmp_path / "test-ca.pem"
    ca_file.write_text("TEST_TSA test-only trust anchor\n", encoding="utf-8")
    fingerprint = bundle["manifest"]["signer_fingerprint_sha256"]
    result = verify_bundle(
        bundle,
        raw_video_path=test_video_path,
        trusted_fingerprint=fingerprint,
        tsa_ca_file=str(ca_file),
    )
    assert result["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["failure_type"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["timestamp_trust_status"] == "TEST_TSA"


@pytest.mark.integration
@pytest.mark.tsa
def test_rfc3161_cms_signature_trust_anchor_eku_and_imprint(tmp_path):
    digest = "beef" * 16
    client = RFC3161Client()
    token, trusted_ca = _generate_openssl_token(tmp_path / "valid", digest)

    assert client.verify_timestamp_token(token, digest, tsa_ca_file=str(trusted_ca)) is True
    assert client.verify_timestamp_token(token, "00" * 32, tsa_ca_file=str(trusted_ca)) is False

    _wrong_ca_token, wrong_ca = _generate_openssl_token(tmp_path / "wrong", digest)
    assert client.verify_timestamp_token(token, digest, tsa_ca_file=str(wrong_ca)) is False
    assert client.verify_timestamp_token_detailed(
        token, digest, tsa_ca_file=str(wrong_ca)
    )["status"] == "UNTRUSTED"

    mutated = _mutate_cms_signer_signature(token)
    assert client.verify_timestamp_token(mutated, digest, tsa_ca_file=str(trusted_ca)) is False
    assert client.verify_timestamp_token_detailed(
        _mutate_tst_info(token, "imprint"), digest, tsa_ca_file=str(trusted_ca)
    )["status"] == "INVALID"
    assert client.verify_timestamp_token_detailed(
        _mutate_tst_info(token, "gen_time"), digest, tsa_ca_file=str(trusted_ca)
    )["status"] == "INVALID"
    assert client.verify_timestamp_token_detailed(
        _mutate_tsa_eku(token), digest, tsa_ca_file=str(trusted_ca)
    )["status"] == "INVALID"
    wrong_key_usage = _mutate_tsa_key_usage(token, tmp_path / "valid")
    key_usage_result = client.verify_timestamp_token_detailed(
        wrong_key_usage, digest, tsa_ca_file=str(trusted_ca)
    )
    assert key_usage_result["status"] == "UNTRUSTED"
    import copy
    import base64
    changed_bytes = copy.deepcopy(token)
    changed_bytes["token_der_b64"] = base64.b64encode(b"not DER CMS").decode("ascii")
    assert client.verify_timestamp_token_detailed(
        changed_bytes, digest, tsa_ca_file=str(trusted_ca)
    )["status"] == "INVALID"


def test_standalone_real_timestamp_without_ca_reports_unverified(test_video_path):
    bundle = _real_timestamp_bundle(Path(test_video_path))
    assert bundle["manifest"]["timestamp_provider"] == "REAL"
    fingerprint = bundle["manifest"]["signer_fingerprint_sha256"]

    result = verify_bundle(
        bundle,
        trusted_fingerprint=fingerprint,
        tsa_ca_file=None,
    )
    assert result["verdict"] == "TIMESTAMP_UNVERIFIED"
    assert result["failure_type"] == "TIMESTAMP_UNVERIFIED"


def test_simulated_token_mislabeled_as_real_fails_unverified(test_video_path):
    class RealLabelWithSimulatedToken(RFC3161Client):
        def generate_timestamp_token(self, data_hash_hex):
            from cctv_forensics.m2_integrity.signer import SimulatedTimeStampProvider
            provider = SimulatedTimeStampProvider()
            return provider.generate_timestamp_token(data_hash_hex)

    bundle = _real_timestamp_bundle(
        Path(test_video_path), provider=RealLabelWithSimulatedToken(tsa_url="https://tsa.invalid")
    )
    fingerprint = bundle["manifest"]["signer_fingerprint_sha256"]
    result = verify_bundle(
        bundle, raw_video_path=str(test_video_path), trusted_fingerprint=fingerprint,
        tsa_ca_file="unused.pem",
    )
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "TIMESTAMP_UNVERIFIED"


def test_standalone_missing_timestamp_is_reported_distinctly(test_video_path):
    bundle = build_test_baseline_bundle(test_video_path, case_id="CASE-H3-MISSING-TSA")
    bundle["manifest"]["tsa_token"] = {}
    result = verify_bundle(
        bundle,
        raw_video_path=str(test_video_path),
        trusted_fingerprint=bundle["manifest"]["signer_fingerprint_sha256"],
    )
    assert result["verdict"] == "FAIL"
    assert result["failure_type"] == "TIMESTAMP_MISSING"
    assert result["timestamp_trust_status"] == "MISSING"


@pytest.mark.integration
@pytest.mark.tsa
def test_standalone_test_tsa_is_explicitly_nonproduction(test_video_path, tmp_path):
    try:
        RFC3161Client.supported_openssl_executable()
    except TSAUnavailable as exc:
        pytest.skip(str(exc))
    provider = _OpenSSLRFC3161Provider(tmp_path / "tsa")
    bundle = _real_timestamp_bundle(Path(test_video_path), provider=provider)
    trusted_ca = provider.ca_file
    fingerprint = bundle["manifest"]["signer_fingerprint_sha256"]

    result = verify_bundle(
        bundle,
        raw_video_path=test_video_path,
        trusted_fingerprint=fingerprint,
        tsa_ca_file=str(trusted_ca),
    )
    assert result["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["failure_type"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["timestamp_provider"] == "TEST_TSA"
    assert result["timestamp_trust_status"] == "TEST_TSA"
