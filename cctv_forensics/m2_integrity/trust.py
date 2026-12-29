"""Trusted signer enrollment and lookup for platform verification."""

import hashlib
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session

from cctv_forensics.database.models import SignerRegistryEntry


def signer_fingerprint(public_key_pem: str) -> str:
    return hashlib.sha256(public_key_pem.strip().encode("utf-8")).hexdigest().lower()


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def enroll_signer(db: Session, public_key_pem: str, user_id: str) -> SignerRegistryEntry:
    """Enroll the authenticated user's signer once; never reactivate a revoked key."""
    fingerprint = signer_fingerprint(public_key_pem)
    now = datetime.now(timezone.utc)
    entry = db.query(SignerRegistryEntry).filter_by(fingerprint_sha256=fingerprint).first()
    if entry:
        valid_to = _as_utc(entry.valid_to) if entry.valid_to is not None else None
        if (entry.status != "ACTIVE" or entry.user_id != user_id or
                _as_utc(entry.valid_from) > now or (valid_to is not None and valid_to <= now)):
            raise ValueError("Signer registry entry is inactive or belongs to another user")
        if entry.public_key_pem.strip() != public_key_pem.strip():
            raise ValueError("Signer registry fingerprint collision")
        return entry

    entry = SignerRegistryEntry(
        key_id=fingerprint,
        fingerprint_sha256=fingerprint,
        user_id=user_id,
        public_key_pem=public_key_pem.strip(),
        status="ACTIVE",
        valid_from=now,
    )
    db.add(entry)
    db.flush()
    return entry


def find_active_signer(db: Session, fingerprint: str) -> Optional[SignerRegistryEntry]:
    now = datetime.now(timezone.utc)
    entry = db.query(SignerRegistryEntry).filter_by(fingerprint_sha256=fingerprint.lower()).first()
    if not entry or entry.status != "ACTIVE":
        return None
    if _as_utc(entry.valid_from) > now or (
        entry.valid_to is not None and _as_utc(entry.valid_to) <= now
    ):
        return None
    return entry
