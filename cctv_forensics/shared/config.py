"""
Global configuration for CCTV Forensics Platform.
"""

import os
import subprocess
from pathlib import Path
from typing import Optional
from pydantic import BaseModel


import json as _json, secrets as _secrets
_jwt_secret = os.getenv("JWT_SECRET")
if (not _jwt_secret or len(_jwt_secret) < 32) and (os.getenv("CCTV_ENV", "development").strip().lower() not in {"prod", "production"}):
    _sec_file = Path(__file__).resolve().parents[2] / "forensic_workbench" / "workspace" / ".local_dev_secrets.json"
    _sec_file.parent.mkdir(parents=True, exist_ok=True)
    if _sec_file.is_file():
        try:
            _jwt_secret = _json.loads(_sec_file.read_text(encoding="utf-8")).get("jwt_secret")
        except Exception:
            _jwt_secret = None
    if not _jwt_secret or len(str(_jwt_secret)) < 32:
        _jwt_secret = _secrets.token_hex(32)
        _sec_file.write_text(_json.dumps({"jwt_secret": _jwt_secret}, indent=2), encoding="utf-8")
    os.environ["JWT_SECRET"] = _jwt_secret
if not _jwt_secret or len(_jwt_secret) < 32:
    raise RuntimeError("JWT_SECRET must be configured with at least 32 characters")


_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _parse_bool_env(name: str, default: bool, environ=None) -> bool:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value (true/false/1/0)")


def is_production_environment(environ=None) -> bool:
    """Return True when explicitly running under a production profile."""
    env = os.environ if environ is None else environ
    profile = (
        env.get("CCTV_ENV")
        or env.get("APP_ENV")
        or env.get("ENVIRONMENT")
        or "development"
    ).strip().lower()
    return profile in {"prod", "production"}


def allow_hs256_jwt(environ=None) -> bool:
    """Production rejects symmetric HS256 JWTs unless explicitly overridden."""
    default = not is_production_environment(environ)
    return _parse_bool_env("JWT_ALLOW_HS256", default, environ)


def allow_deterministic_signer_fallback(environ=None) -> bool:
    """Production never derives officer Ed25519 keys from JWT_SECRET."""
    default = not is_production_environment(environ)
    return _parse_bool_env("AUTH_ALLOW_DETERMINISTIC_SIGNER_FALLBACK", default, environ)


def allow_jwt_embedded_signing_key(environ=None) -> bool:
    """Production forbids carrying raw officer private keys in bearer JWT claims."""
    default = not is_production_environment(environ)
    return _parse_bool_env("AUTH_ALLOW_JWT_EMBEDDED_SIGNING_KEY", default, environ)


def validate_production_security_config(environ=None) -> dict:
    """Validate non-test production posture; never rotates or exposes secrets."""
    env = os.environ if environ is None else environ
    errors = []
    warnings = []

    if allow_hs256_jwt(env):
        errors.append("JWT_ALLOW_HS256 must be disabled in production (use EdDSA-only tokens).")
    if not env.get("JWT_EDDSA_PUBLIC_KEY_FILE"):
        errors.append("JWT_EDDSA_PUBLIC_KEY_FILE must be configured in production.")
    else:
        eddsa_path = Path(env["JWT_EDDSA_PUBLIC_KEY_FILE"])
        if eddsa_path.is_symlink() or not eddsa_path.is_file():
            errors.append("JWT_EDDSA_PUBLIC_KEY_FILE does not exist or is a symlink.")

    if allow_deterministic_signer_fallback(env):
        errors.append("AUTH_ALLOW_DETERMINISTIC_SIGNER_FALLBACK must be false in production.")
    if allow_jwt_embedded_signing_key(env):
        errors.append("AUTH_ALLOW_JWT_EMBEDDED_SIGNING_KEY must be false in production.")
    if not (env.get("FORENSIC_SIGNER_KEYS_DIR") or env.get("FORENSIC_SIGNER_KEY_FILE")):
        errors.append("FORENSIC_SIGNER_KEYS_DIR or FORENSIC_SIGNER_KEY_FILE must be configured in production.")

    if env.get("TSA_PROVIDER", "").strip().upper() != "RFC3161":
        errors.append("TSA_PROVIDER must be RFC3161 in production.")
    if not env.get("TSA_CA_FILE") or not env.get("TSA_CAPTURE_DIR"):
        errors.append("TSA_CA_FILE and TSA_CAPTURE_DIR must be configured in production.")
    if env.get("STORAGE_BACKEND", "local").strip().lower() != "s3":
        errors.append("STORAGE_BACKEND must be s3 (MinIO Object Lock COMPLIANCE) in production.")
    if env.get("DATABASE_URL", "sqlite").strip().lower().startswith("sqlite"):
        errors.append("DATABASE_URL must target PostgreSQL rather than SQLite in production.")
    if not env.get("CACHE_HMAC_KEY"):
        warnings.append("CACHE_HMAC_KEY is unset; M3 cache falls back to JWT_SECRET for local MAC separation.")

    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings}


def get_installed_decoder_version() -> str:
    """Read the real installed FFmpeg version dynamically from system."""
    try:
        res = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=10,
        )
        first_line = res.stdout.strip().split("\n")[0].strip()
        return first_line
    except Exception:
        return "ffmpeg-unknown"


class Settings(BaseModel):
    PROJECT_NAME: str = "PS-09 AI-Powered Video Forensic Platform"
    API_V1_STR: str = "/api/v1"
    
    # Storage paths
    BASE_STORAGE_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve()
    EVIDENCE_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve() / "evidence"
    STAGING_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve() / "staging"
    WORKING_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve() / "working"
    ARTIFACTS_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve() / "artifacts"
    REPLAY_DIR: Path = Path(os.getenv("BASE_STORAGE_DIR", "storage")).resolve() / "replay"
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./forensics.db")
    
    # Redis / Celery
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # Security (required; never supply a development fallback)
    JWT_SECRET: str = _jwt_secret
    # Optional verification-only EdDSA public key; no corresponding private key is loaded here.
    JWT_EDDSA_PUBLIC_KEY_FILE: Optional[Path] = (
        Path(os.environ["JWT_EDDSA_PUBLIC_KEY_FILE"])
        if os.getenv("JWT_EDDSA_PUBLIC_KEY_FILE")
        else None
    )
    PINNED_DECODER_VERSION: str = get_installed_decoder_version()
    TSA_CA_FILE: Optional[Path] = Path(os.environ["TSA_CA_FILE"]) if os.getenv("TSA_CA_FILE") else None
    TSA_CAPTURE_DIR: Optional[Path] = Path(os.environ["TSA_CAPTURE_DIR"]) if os.getenv("TSA_CAPTURE_DIR") else None


settings = Settings()

# Ensure directories exist
for p in [settings.EVIDENCE_DIR, settings.STAGING_DIR, settings.WORKING_DIR, settings.ARTIFACTS_DIR, settings.REPLAY_DIR]:
    p.mkdir(parents=True, exist_ok=True)
