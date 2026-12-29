"""Small static checks for accidentally committed production credentials."""

import re
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SECRET_ASSIGNMENT = re.compile(
    r"(?im)^\s*(?:[A-Z0-9_]*(?:PASSWORD|SECRET|ACCESS_KEY|API_KEY|TOKEN))\s*:\s*(?!\$\{)[\"']?[^\s\"']{8,}"
)


def test_production_config_has_no_literal_secret_assignments():
    findings = []
    compose_paths = [ROOT / "docker-compose.yml", ROOT / "docker/docker-compose.yml"]
    for compose_path in compose_paths:
        for line_number, line in enumerate(compose_path.read_text(encoding="utf-8").splitlines(), start=1):
            if SECRET_ASSIGNMENT.search(line):
                findings.append(f"{compose_path.relative_to(ROOT)}:{line_number}")
    storage_source = (ROOT / "cctv_forensics/m2_integrity/storage.py").read_text(encoding="utf-8")
    if "minioadmin" in storage_source.lower():
        findings.append("cctv_forensics/m2_integrity/storage.py:development credential literal")
    assert not findings, "Possible literal secret assignments: " + ", ".join(findings)


def test_minio_client_requires_credentials_without_development_fallback(monkeypatch):
    monkeypatch.delenv("MINIO_ACCESS_KEY", raising=False)
    monkeypatch.delenv("MINIO_SECRET_KEY", raising=False)
    from cctv_forensics.m2_integrity.storage import S3MinIOObjectLockStorage

    import pytest

    with pytest.raises(ValueError, match="must be configured"):
        S3MinIOObjectLockStorage()


def test_api_routes_cannot_issue_access_tokens():
    """Token issuance stays in the trusted auth helper, outside request routes."""
    routes = ROOT / "cctv_forensics" / "api" / "routes"
    violations = []
    for route_path in sorted(routes.glob("*.py")):
        tree = ast.parse(route_path.read_text(encoding="utf-8"), filename=str(route_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "cctv_forensics.api.auth":
                if any(alias.name == "create_access_token" for alias in node.names):
                    violations.append(f"{route_path.name}:{node.lineno} imports create_access_token")
            if isinstance(node, ast.Call):
                function = node.func
                name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", None)
                if name == "create_access_token":
                    violations.append(f"{route_path.name}:{node.lineno} calls create_access_token")
    assert not violations, "API routes must not mint tokens: " + "; ".join(violations)


def test_production_security_config_validation_fails_closed_until_complete(tmp_path):
    from cctv_forensics.shared.config import (
        allow_deterministic_signer_fallback,
        allow_hs256_jwt,
        allow_jwt_embedded_signing_key,
        is_production_environment,
        validate_production_security_config,
    )

    incomplete_prod = {"CCTV_ENV": "production"}
    assert is_production_environment(incomplete_prod) is True
    assert allow_hs256_jwt(incomplete_prod) is False
    assert allow_deterministic_signer_fallback(incomplete_prod) is False
    assert allow_jwt_embedded_signing_key(incomplete_prod) is False

    bad_report = validate_production_security_config(incomplete_prod)
    assert bad_report["ok"] is False
    assert len(bad_report["errors"]) == 6

    weak_prod = {
        "CCTV_ENV": "production",
        "JWT_ALLOW_HS256": "1",
        "AUTH_ALLOW_DETERMINISTIC_SIGNER_FALLBACK": "1",
        "AUTH_ALLOW_JWT_EMBEDDED_SIGNING_KEY": "1",
    }
    weak_report = validate_production_security_config(weak_prod)
    assert weak_report["ok"] is False
    assert len(weak_report["errors"]) == 9

    eddsa_pub = tmp_path / "eddsa_pub.pem"
    eddsa_pub.write_text("placeholder", encoding="utf-8")
    tsa_ca = tmp_path / "tsa_ca.pem"
    tsa_ca.write_text("placeholder", encoding="utf-8")
    signer_dir = tmp_path / "officer_keys"
    signer_dir.mkdir()
    capture_dir = tmp_path / "tsa_captures"
    capture_dir.mkdir()

    complete_prod = {
        "CCTV_ENV": "production",
        "JWT_EDDSA_PUBLIC_KEY_FILE": str(eddsa_pub),
        "FORENSIC_SIGNER_KEYS_DIR": str(signer_dir),
        "TSA_PROVIDER": "RFC3161",
        "TSA_CA_FILE": str(tsa_ca),
        "TSA_CAPTURE_DIR": str(capture_dir),
        "STORAGE_BACKEND": "s3",
        "DATABASE_URL": "postgresql+psycopg2://cctv_app_user:secret@db:5432/cctv_forensics",
        "CACHE_HMAC_KEY": "cache-hmac-key-for-production-only-0001",
    }
    good_report = validate_production_security_config(complete_prod)
    assert good_report == {"ok": True, "errors": [], "warnings": []}
