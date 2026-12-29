"""OpenSSL environment checks that do not require external services."""

from types import SimpleNamespace

import pytest

from cctv_forensics.m2_integrity.signer import (
    ForensicSigner, RFC3161Client, SimulatedTimeStampProvider, TSAUnavailable,
)


def test_tsa_provider_selection_is_explicit_and_never_falls_back(monkeypatch):
    monkeypatch.delenv("TSA_PROVIDER", raising=False)
    with pytest.raises(ValueError, match="must be explicitly configured"):
        ForensicSigner.from_environment()

    monkeypatch.setenv("TSA_PROVIDER", "SIMULATED")
    assert isinstance(ForensicSigner.from_environment().tsa_provider, SimulatedTimeStampProvider)

    monkeypatch.setenv("TSA_PROVIDER", "RFC3161")
    monkeypatch.delenv("TSA_CAPTURE_DIR", raising=False)
    monkeypatch.delenv("TSA_CA_FILE", raising=False)
    with pytest.raises(ValueError, match="requires TSA_CAPTURE_DIR and TSA_CA_FILE"):
        ForensicSigner.from_environment()
    monkeypatch.setenv("TSA_CAPTURE_DIR", "captures")
    monkeypatch.setenv("TSA_CA_FILE", "tsa-ca.pem")
    assert isinstance(ForensicSigner.from_environment().tsa_provider, RFC3161Client)

    monkeypatch.setenv("TSA_PROVIDER", "UNKNOWN")
    with pytest.raises(ValueError, match="TSA_PROVIDER must be explicitly set"):
        ForensicSigner.from_environment()


def test_detailed_verifier_never_labels_simulated_token_trusted():
    result = RFC3161Client().verify_timestamp_token_detailed(
        {"is_simulated": True}, "ab" * 32, tsa_ca_file=None
    )
    assert result["status"] == "SIMULATED"


def test_detailed_verifier_reports_missing_token_without_openSSL():
    result = RFC3161Client().verify_timestamp_token_detailed(None, "ab" * 32)
    assert result["status"] == "MISSING"


def test_missing_openssl_fails_with_actionable_error(monkeypatch, tmp_path):
    ca_file = tmp_path / "trust.pem"
    ca_file.write_text("synthetic trust file", encoding="ascii")
    monkeypatch.delenv("OPENSSL_BIN", raising=False)
    monkeypatch.setattr("cctv_forensics.m2_integrity.signer.shutil.which", lambda _name: None)

    with pytest.raises(TSAUnavailable, match="OpenSSL 3.5.x LTS is required"):
        RFC3161Client().verify_timestamp_token(
            {"is_simulated": False, "token_der_b64": "AA=="},
            "ab" * 32,
            tsa_ca_file=str(ca_file),
        )


def test_unsupported_openssl_series_fails_closed(monkeypatch, tmp_path):
    executable = tmp_path / "openssl.exe"
    executable.write_bytes(b"synthetic executable placeholder")
    monkeypatch.setenv("OPENSSL_BIN", str(executable))
    monkeypatch.setattr(
        "cctv_forensics.m2_integrity.signer.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="OpenSSL 3.0.17 1 Jan 2025\n", stderr=""),
    )

    with pytest.raises(TSAUnavailable, match="OpenSSL 3.5.x LTS is the supported series"):
        RFC3161Client.supported_openssl_executable()


def test_openssl_version_probe_uses_argv_without_shell(monkeypatch, tmp_path):
    executable = tmp_path / "openssl with spaces.exe"
    executable.write_bytes(b"synthetic executable placeholder")
    monkeypatch.setenv("OPENSSL_BIN", str(executable))
    observed = {}

    def run(args, **kwargs):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="OpenSSL 3.5.5 30 Sep 2025\n", stderr="")

    monkeypatch.setattr("cctv_forensics.m2_integrity.signer.subprocess.run", run)

    assert RFC3161Client.supported_openssl_executable() == str(executable.resolve())
    assert observed["args"] == [str(executable), "version"]
    assert observed["kwargs"]["shell"] is False
    assert observed["kwargs"]["timeout"] == 5


def test_malformed_timestamp_response_fails_closed(monkeypatch):
    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def read(self): return b"not a timestamp response"

    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: FakeResponse())
    with pytest.raises(TSAUnavailable, match="could not obtain a valid RFC 3161 response"):
        RFC3161Client(tsa_url="http://tsa.test.invalid").generate_timestamp_token("ab" * 32)
