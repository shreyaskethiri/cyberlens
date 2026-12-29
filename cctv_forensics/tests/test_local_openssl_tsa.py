"""Local RFC 3161 token round trip using the OpenSSL timestamp commands."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from cctv_forensics.m2_integrity.signer import RFC3161Client, TSAUnavailable


@pytest.mark.integration
@pytest.mark.tsa
def test_openssl_ts_generates_and_verifies_local_token():
    if shutil.which("bash") is None:
        pytest.skip("Local OpenSSL TSA smoke test requires bash")
    try:
        openssl = RFC3161Client.supported_openssl_executable()
    except TSAUnavailable as exc:
        pytest.skip(str(exc))

    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "ci_local_tsa_smoke.sh"
    env = os.environ.copy()
    env["OPENSSL_BIN"] = openssl
    result = subprocess.run(
        [shutil.which("bash"), str(script)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Verification: OK" in output
    assert "Python RFC 3161 verification: OK" in output
