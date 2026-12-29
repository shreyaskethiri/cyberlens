"""
API Authentication & Authorization: RFC 7519 JWT implementation.
Provides:
- Signed JWT issuance and verification (HMAC-SHA256 with cryptographic secret)
- Claims: sub (user_id), name, roles, iat, exp, iss
- Rejection of expired, tampered, or unsigned tokens
- Officer-specific Ed25519 signing key retrieval
"""

import os
import time
import json
import base64
import hmac
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from fastapi import HTTPException, status, Header
from cctv_forensics.shared.config import (
    settings,
    is_production_environment,
    allow_hs256_jwt,
    allow_deterministic_signer_fallback,
    allow_jwt_embedded_signing_key,
)
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cctv_forensics.shared.crypto import generate_ed25519_keypair, export_private_key_pem, export_public_key_pem, load_private_key_pem
from cctv_forensics.shared.types import validate_safe_identifier
from cctv_forensics.m2_integrity.signer import ForensicSigner


JWT_SECRET = settings.JWT_SECRET
JWT_ISSUER = "cctv-forensics-auth"
JWT_AUDIENCE = "cctv-forensics-api"
JWT_EDDSA_PUBLIC_KEY_FILE = settings.JWT_EDDSA_PUBLIC_KEY_FILE


def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _base64url_decode(s: str) -> bytes:
    padding = 4 - (len(s) % 4)
    if padding and padding != 4:
        s += "=" * padding
    return base64.urlsafe_b64decode(s)


@dataclass
class AuthenticatedUser:
    user_id: str
    name: str
    roles: List[str]
    signing_key_pem: Optional[str] = None

    def get_forensic_signer(self) -> ForensicSigner:
        """Get the officer's dedicated ForensicSigner keypair without weakening prod custody."""
        validate_safe_identifier(self.user_id, "user_id")
        if self.signing_key_pem and allow_jwt_embedded_signing_key():
            priv_key = load_private_key_pem(self.signing_key_pem.encode("utf-8"))
            return ForensicSigner.from_environment(private_key=priv_key)

        keys_dir_raw = os.getenv("FORENSIC_SIGNER_KEYS_DIR")
        if keys_dir_raw:
            keys_dir = Path(keys_dir_raw).resolve()
            key_path = keys_dir / f"{self.user_id}.pem"
            if key_path.is_symlink() or key_path.resolve().parent != keys_dir or not key_path.is_file():
                raise PermissionError(
                    f"Officer forensic signing key is missing or unsafe for user '{self.user_id}'."
                )
            priv_key = load_private_key_pem(key_path.read_bytes())
            return ForensicSigner.from_environment(private_key=priv_key)

        key_file_raw = os.getenv("FORENSIC_SIGNER_KEY_FILE")
        if key_file_raw:
            key_file = Path(key_file_raw)
            if key_file.is_symlink() or not key_file.is_file():
                raise PermissionError("Configured FORENSIC_SIGNER_KEY_FILE is missing or unsafe.")
            priv_key = load_private_key_pem(key_file.read_bytes())
            return ForensicSigner.from_environment(private_key=priv_key)

        if allow_deterministic_signer_fallback():
            # Development/test-only fallback so local test harnesses run without provisioning per-officer PEMs.
            seed = hashlib.sha256(f"{self.user_id}:{JWT_SECRET}".encode("utf-8")).digest()
            from cryptography.hazmat.primitives.asymmetric import ed25519
            priv_key = ed25519.Ed25519PrivateKey.from_private_bytes(seed[:32])
            return ForensicSigner.from_environment(private_key=priv_key)

        raise PermissionError(
            "Officer forensic signing key is not provisioned and deterministic JWT_SECRET fallback is disabled."
        )


def create_access_token(
    user_id: str,
    name: str,
    roles: List[str],
    expires_in_seconds: int = 3600,
    signing_key_pem: Optional[str] = None,
    audience: str = JWT_AUDIENCE,
) -> str:
    """Generate a signed RFC 7519 JWT (disallowed for HS256 in production)."""
    if is_production_environment() and not allow_hs256_jwt():
        raise RuntimeError(
            "Symmetric HS256 token issuance is disabled in production; issue EdDSA tokens externally."
        )
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    payload = {
        "iss": JWT_ISSUER,
        "aud": audience,
        "sub": user_id,
        "name": name,
        "roles": roles,
        "iat": now,
        "exp": now + expires_in_seconds,
    }
    if signing_key_pem:
        payload["signing_key_pem"] = signing_key_pem

    header_b64 = _base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    message = f"{header_b64}.{payload_b64}".encode("utf-8")

    sig = hmac.new(JWT_SECRET.encode("utf-8"), message, hashlib.sha256).digest()
    sig_b64 = _base64url_encode(sig)

    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_access_token(token: str) -> AuthenticatedUser:
    """Verify signed JWT token, check expiration and signature, and return AuthenticatedUser."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid JWT structure"
        )

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_base64url_decode(header_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid JWT header")
    if not isinstance(header, dict) or "crit" in header:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unsupported JWT header")
    algorithm = header.get("alg")
    if algorithm not in {"HS256", "EdDSA"} or header.get("typ") != "JWT":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unsupported JWT header")
    if algorithm == "HS256" and not allow_hs256_jwt():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="HS256 JWT tokens are disabled; EdDSA is required",
        )
    message = f"{header_b64}.{payload_b64}".encode("utf-8")

    try:
        actual_sig = _base64url_decode(sig_b64)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature encoding")

    try:
        if algorithm == "HS256":
            expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), message, hashlib.sha256).digest()
            if not hmac.compare_digest(expected_sig, actual_sig):
                raise InvalidSignature
        else:
            eddsa_key_file = JWT_EDDSA_PUBLIC_KEY_FILE
            if eddsa_key_file is None and os.getenv("JWT_EDDSA_PUBLIC_KEY_FILE"):
                eddsa_key_file = Path(os.environ["JWT_EDDSA_PUBLIC_KEY_FILE"])
            if eddsa_key_file is None:
                raise ValueError("JWT_EDDSA_PUBLIC_KEY_FILE is not configured")
            eddsa_path = Path(eddsa_key_file)
            if eddsa_path.is_symlink() or not eddsa_path.is_file():
                raise ValueError("configured EdDSA public key path is unavailable or unsafe")
            public_key = serialization.load_pem_public_key(eddsa_path.read_bytes())
            if not isinstance(public_key, Ed25519PublicKey):
                raise ValueError("configured EdDSA key is not an Ed25519 public key")
            public_key.verify(actual_sig, message)
    except (InvalidSignature, OSError, ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="JWT signature verification failed or verification key is unavailable",
        )

    try:
        payload_bytes = _base64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token payload")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token payload")

    now = time.time()
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool) or exp <= now:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="JWT token has expired"
        )
    iat = payload.get("iat")
    if iat is not None and (not isinstance(iat, (int, float)) or isinstance(iat, bool) or iat > now + 300):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token iat claim")

    if payload.get("iss") != JWT_ISSUER:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token issuer"
        )

    audience = payload.get("aud")
    if not (audience == JWT_AUDIENCE or (isinstance(audience, list) and JWT_AUDIENCE in audience)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token audience"
        )

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")

    roles = payload.get("roles", [])
    if not isinstance(roles, list) or not all(isinstance(r, str) for r in roles):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token roles claim")

    embedded_signing_key = payload.get("signing_key_pem")
    if embedded_signing_key is not None and not allow_jwt_embedded_signing_key():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Embedded signing_key_pem claim is prohibited",
        )

    return AuthenticatedUser(
        user_id=sub,
        name=payload.get("name", "Unknown Investigator"),
        roles=roles,
        signing_key_pem=embedded_signing_key,
    )

