"""Signed audit checkpoints with an explicit, out-of-database anchor contract.

This module deliberately provides no database-backed or filesystem-backed
production anchor. A deployment must implement IndependentCheckpointAnchor in
a separately administered service/store and use credentials independent from
the audit database.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from cryptography.hazmat.primitives.asymmetric import ed25519

from cctv_forensics.database.models import AuditLog
from cctv_forensics.shared.canonical_json import canonical_json_bytes, canonical_json_dumps
from cctv_forensics.shared.crypto import (
    export_public_key_pem,
    load_private_key_pem,
    load_public_key_pem,
    sign_data_ed25519,
    verify_signature_ed25519,
)


CHECKPOINT_SCHEMA = "PS09-AUDIT-CHECKPOINT-v1"
_HEX_256 = re.compile(r"^[0-9a-f]{64}$")
_HEX_SIG = re.compile(r"^[0-9a-f]{128}$")
_KEY_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
MAX_CHECKPOINT_BYTES = 256 * 1024
MAX_CHECKPOINTS_PER_CHAIN = 250_000
MAX_AUDIT_RECORDS = 1_000_000


class CheckpointConfigurationError(RuntimeError):
    """Required checkpoint signing or trust configuration is missing/invalid."""


class IndependentAnchorUnavailable(RuntimeError):
    """The independent checkpoint anchor could not be read or written."""


@runtime_checkable
class IndependentCheckpointAnchor(Protocol):
    """Append-only independent store contract; implementations must be external.

    `list_checkpoints` must return the complete authoritative ordered history
    for the case/chain, including its latest checkpoint. A path in the same DB
    host or a table in the audit database does not satisfy this contract.
    """

    def append_checkpoint(self, checkpoint_id: str, canonical_envelope: bytes) -> None:
        """Append immutable bytes, rejecting conflicting or older records."""

    def list_checkpoints(self, case_id: str, audit_chain_id: str) -> Sequence[bytes]:
        """Return the full ordered checkpoint history for this chain."""


def audit_chain_id(case_id: str) -> str:
    from cctv_forensics.m2_integrity.audit_log import compute_audit_genesis

    return compute_audit_genesis(case_id)


def _hash(value: Any) -> bool:
    return isinstance(value, str) and _HEX_256.fullmatch(value) is not None


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def checkpoint_envelope_hash(envelope: Dict[str, Any]) -> str:
    return _canonical_hash(envelope)


def audit_records_from_session(db, case_id: str) -> List[Dict[str, Any]]:
    """Export only normalized audit fields needed for independent validation."""
    rows = (
        db.query(AuditLog)
        .filter(AuditLog.case_id == case_id)
        .order_by(AuditLog.seq.asc())
        .all()
    )
    return [
        {
            "seq": row.seq,
            "case_id": row.case_id,
            "prev_entry_hash": row.prev_entry_hash,
            "entry_hash": row.entry_hash,
            "details_json": row.details_json,
        }
        for row in rows
    ]


def verify_audit_records(records: Any, case_id: str) -> Dict[str, Any]:
    """Verify every audit row from genesis and return the exact current head."""
    if not isinstance(case_id, str) or not case_id or not isinstance(records, list):
        return {"is_valid": False, "status": "AUDIT_RECORDS_INVALID", "reason": "Audit records or case identifier are invalid."}
    if len(records) > MAX_AUDIT_RECORDS:
        return {"is_valid": False, "status": "AUDIT_LIMIT_EXCEEDED", "reason": "Audit record count exceeds the verifier limit."}
    from cctv_forensics.m2_integrity.audit_log import compute_audit_entry_hash, compute_audit_genesis

    expected_prev = compute_audit_genesis(case_id)
    latest_hash = expected_prev
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            return {"is_valid": False, "status": "AUDIT_RECORDS_INVALID", "seq": index + 1, "reason": "Audit record is not an object."}
        seq = row.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq != index + 1:
            return {"is_valid": False, "status": "AUDIT_CHAIN_BROKEN", "seq": index + 1, "reason": "Audit sequence is missing, duplicated, or reordered."}
        previous = row.get("prev_entry_hash")
        entry_hash = row.get("entry_hash")
        if not _hash(previous) or not _hash(entry_hash) or previous != expected_prev:
            return {"is_valid": False, "status": "AUDIT_CHAIN_BROKEN", "seq": seq, "reason": "Audit previous hash or entry hash is invalid."}
        try:
            details = row.get("details_json")
            if isinstance(details, str):
                payload = json.loads(details)
                if canonical_json_dumps(payload) != details:
                    raise ValueError("noncanonical audit payload")
            else:
                payload = row.get("payload")
            if not isinstance(payload, dict) or payload.get("seq") != seq or payload.get("case_id") != case_id:
                raise ValueError("invalid audit payload fields")
            if row.get("case_id", case_id) != case_id:
                raise ValueError("audit case identifier mismatch")
            calculated = compute_audit_entry_hash(expected_prev, payload)
        except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
            return {"is_valid": False, "status": "AUDIT_CHAIN_BROKEN", "seq": seq, "reason": "Audit payload is malformed or noncanonical."}
        if calculated != entry_hash:
            return {"is_valid": False, "status": "AUDIT_CHAIN_BROKEN", "seq": seq, "reason": "Audit entry hash does not match its payload."}
        expected_prev = entry_hash
        latest_hash = entry_hash
    return {"is_valid": True, "status": "VERIFIED", "case_id": case_id, "audit_chain_id": audit_chain_id(case_id), "latest_seq": len(records), "latest_chain_hash": latest_hash}


def _validate_trust_map(trusted_public_keys: Any) -> Tuple[Optional[Dict[str, ed25519.Ed25519PublicKey]], Optional[Dict[str, str]]]:
    if not isinstance(trusted_public_keys, Mapping) or not trusted_public_keys:
        return None, None
    keys: Dict[str, ed25519.Ed25519PublicKey] = {}
    fingerprints: Dict[str, str] = {}
    for key_id, value in trusted_public_keys.items():
        if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id) or not isinstance(value, (str, bytes)):
            return None, None
        pem = value.encode("utf-8") if isinstance(value, str) else value
        try:
            public_key = load_public_key_pem(pem)
        except Exception:
            return None, None
        if not isinstance(public_key, ed25519.Ed25519PublicKey):
            return None, None
        canonical_pem = export_public_key_pem(public_key)
        keys[key_id] = public_key
        fingerprints[key_id] = hashlib.sha256(canonical_pem.strip()).hexdigest()
    return keys, fingerprints


def create_audit_checkpoint(
    case_id: str,
    audit_records: List[Dict[str, Any]],
    signing_key: ed25519.Ed25519PrivateKey,
    signing_key_id: str,
    *,
    prior_checkpoints: Sequence[Dict[str, Any]] = (),
    trusted_public_keys: Optional[Mapping[str, str | bytes]] = None,
    created_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Create a deterministic Ed25519-signed checkpoint over a verified head.

    `created_at` is injectable only to support deterministic vector tests.
    Production callers omit it to use the current UTC time. No key is generated
    or silently substituted here.
    """
    if not isinstance(signing_key, ed25519.Ed25519PrivateKey):
        raise CheckpointConfigurationError("An explicitly configured Ed25519 signing key is required.")
    if not isinstance(signing_key_id, str) or not _KEY_ID.fullmatch(signing_key_id):
        raise CheckpointConfigurationError("A valid audit checkpoint signing key identifier is required.")
    audit_state = verify_audit_records(audit_records, case_id)
    if not audit_state["is_valid"]:
        raise ValueError(f"Cannot checkpoint invalid audit chain: {audit_state['status']}.")
    if audit_state["latest_seq"] <= 0:
        raise ValueError("Cannot create a checkpoint for an empty audit chain.")

    prior = list(prior_checkpoints)
    checkpoint_index = 1
    first_seq = 1
    previous_checkpoint_hash = None
    if prior:
        verified = verify_audit_checkpoints(
            prior, audit_records, trusted_public_keys or {}, require_latest=False
        )
        if not verified["is_valid"]:
            raise ValueError(f"Prior checkpoints are not trusted/valid: {verified['status']}.")
        last_payload = prior[-1]["payload"]
        if audit_state["latest_seq"] <= last_payload["latest_seq"]:
            raise ValueError("No new audit records exist beyond the latest checkpoint.")
        checkpoint_index = last_payload["checkpoint_index"] + 1
        first_seq = last_payload["latest_seq"] + 1
        previous_checkpoint_hash = checkpoint_envelope_hash(prior[-1])

    public_pem = export_public_key_pem(signing_key.public_key())
    timestamp = created_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Checkpoint creation time must be timezone-aware.")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "case_id": case_id,
        "audit_chain_id": audit_chain_id(case_id),
        "checkpoint_index": checkpoint_index,
        "first_seq": first_seq,
        "latest_seq": audit_state["latest_seq"],
        "latest_chain_hash": audit_state["latest_chain_hash"],
        "previous_checkpoint_hash": previous_checkpoint_hash,
        "created_at": timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "signing_key_id": signing_key_id,
        "signing_key_fingerprint_sha256": hashlib.sha256(public_pem.strip()).hexdigest(),
    }
    signature = sign_data_ed25519(signing_key, canonical_json_bytes(payload))
    return {"checkpoint_id": _canonical_hash(payload), "payload": payload, "signature_hex": signature}


def verify_audit_checkpoints(
    checkpoints: Any,
    audit_records: Any,
    trusted_public_keys: Optional[Mapping[str, str | bytes]],
    *,
    require_latest: bool = True,
) -> Dict[str, Any]:
    """Verify signatures, ordered checkpoint links, records, and rollback state."""
    if not isinstance(checkpoints, list) or not checkpoints:
        return {"is_valid": False, "status": "AUDIT_CHECKPOINT_MISSING", "reason": "No externally anchored audit checkpoint was supplied."}
    if len(checkpoints) > MAX_CHECKPOINTS_PER_CHAIN:
        return {"is_valid": False, "status": "AUDIT_CHECKPOINT_LIMIT_EXCEEDED", "reason": "Checkpoint history exceeds the verifier limit."}
    keys, fingerprints = _validate_trust_map(trusted_public_keys)
    if keys is None or fingerprints is None:
        return {"is_valid": False, "status": "AUDIT_CHECKPOINT_TRUST_MISSING", "reason": "An explicit trusted audit checkpoint public-key map is required."}
    if not isinstance(audit_records, list):
        return {"is_valid": False, "status": "AUDIT_RECORDS_INVALID", "reason": "Audit records must be supplied for checkpoint verification."}

    first_payload = checkpoints[0].get("payload") if isinstance(checkpoints[0], dict) else None
    case_id = first_payload.get("case_id") if isinstance(first_payload, dict) else None
    audit_state = verify_audit_records(audit_records, case_id)
    if not audit_state["is_valid"]:
        return audit_state

    previous_hash = None
    previous_latest_seq = 0
    case_chain_id = audit_chain_id(case_id)
    for position, envelope in enumerate(checkpoints, 1):
        if not isinstance(envelope, dict) or set(envelope) != {"checkpoint_id", "payload", "signature_hex"}:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint envelope fields are invalid."}
        payload = envelope["payload"]
        expected_payload_fields = {
            "schema_version", "case_id", "audit_chain_id", "checkpoint_index", "first_seq",
            "latest_seq", "latest_chain_hash", "previous_checkpoint_hash", "created_at",
            "signing_key_id", "signing_key_fingerprint_sha256",
        }
        if not isinstance(payload, dict) or set(payload) != expected_payload_fields:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_SCHEMA_UNSUPPORTED", "checkpoint_index": position, "reason": "Checkpoint schema fields are missing or unsupported."}
        if payload["schema_version"] != CHECKPOINT_SCHEMA:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_SCHEMA_UNSUPPORTED", "checkpoint_index": position, "reason": "Checkpoint schema version is unsupported."}
        if payload["case_id"] != case_id or payload["audit_chain_id"] != case_chain_id:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint case or audit chain identifier does not match."}
        index, first_seq, latest_seq = payload["checkpoint_index"], payload["first_seq"], payload["latest_seq"]
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (index, first_seq, latest_seq)):
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint sequence values must be integers."}
        if index != position or first_seq != previous_latest_seq + 1 or latest_seq < first_seq:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_REPLAY_OR_ORDER_ERROR", "checkpoint_index": position, "reason": "Checkpoint history has a gap, replay, or invalid sequence range."}
        if payload["previous_checkpoint_hash"] != previous_hash:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_REPLAY_OR_ORDER_ERROR", "checkpoint_index": position, "reason": "Checkpoint previous-link does not match ordered history."}
        if not _hash(payload["latest_chain_hash"]) or not _hash(payload["signing_key_fingerprint_sha256"]):
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint digest fields are malformed."}
        key_id = payload["signing_key_id"]
        if not isinstance(key_id, str) or key_id not in keys:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_KEY_UNKNOWN", "checkpoint_index": position, "reason": "Checkpoint signing key is not in the explicit trust map."}
        if fingerprints[key_id] != payload["signing_key_fingerprint_sha256"]:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_KEY_UNKNOWN", "checkpoint_index": position, "reason": "Trusted key fingerprint does not match the checkpoint key identifier."}
        signature = envelope["signature_hex"]
        if not isinstance(signature, str) or not _HEX_SIG.fullmatch(signature) or not verify_signature_ed25519(keys[key_id], signature, canonical_json_bytes(payload)):
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_SIGNATURE_INVALID", "checkpoint_index": position, "reason": "Checkpoint signature verification failed."}
        if envelope["checkpoint_id"] != _canonical_hash(payload):
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint identifier does not match canonical payload."}
        try:
            created_at = datetime.fromisoformat(payload["created_at"].replace("Z", "+00:00"))
            if created_at.tzinfo is None or created_at.utcoffset() is None:
                raise ValueError("missing timezone")
        except (AttributeError, TypeError, ValueError):
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID", "checkpoint_index": position, "reason": "Checkpoint timestamp is invalid."}
        if latest_seq > len(audit_records):
            return {"is_valid": False, "status": "AUDIT_RECORDS_MISSING", "checkpoint_index": position, "reason": "Audit records do not reach the signed checkpoint head."}
        head_record = audit_records[latest_seq - 1]
        if head_record["entry_hash"] != payload["latest_chain_hash"]:
            return {"is_valid": False, "status": "AUDIT_CHECKPOINT_MISMATCH", "checkpoint_index": position, "reason": "Audit record at checkpoint sequence does not match the signed checkpoint."}
        previous_hash = checkpoint_envelope_hash(envelope)
        previous_latest_seq = latest_seq

    if require_latest and previous_latest_seq != len(audit_records):
        return {"is_valid": False, "status": "AUDIT_CHECKPOINT_STALE", "checkpoint_index": len(checkpoints), "reason": "Audit records extend beyond the newest supplied checkpoint; refresh external anchoring before treating this head as current."}
    return {
        "is_valid": True,
        "status": "TRUSTED_EXTERNAL_CHECKPOINT",
        "case_id": case_id,
        "audit_chain_id": case_chain_id,
        "checkpoint_index": len(checkpoints),
        "latest_seq": previous_latest_seq,
        "latest_chain_hash": checkpoints[-1]["payload"]["latest_chain_hash"],
        "checkpoint_hash": previous_hash,
    }


def _decode_anchor_history(raw_history: Sequence[bytes]) -> List[Dict[str, Any]]:
    if not isinstance(raw_history, (list, tuple)) or len(raw_history) > MAX_CHECKPOINTS_PER_CHAIN:
        raise IndependentAnchorUnavailable("Independent anchor returned an invalid history.")
    output = []
    for raw in raw_history:
        if not isinstance(raw, bytes) or len(raw) > MAX_CHECKPOINT_BYTES:
            raise IndependentAnchorUnavailable("Independent anchor returned an invalid checkpoint record.")
        try:
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs)
            if canonical_json_bytes(value) != raw:
                raise ValueError("noncanonical bytes")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
            raise IndependentAnchorUnavailable("Independent anchor checkpoint could not be parsed canonically.") from None
        output.append(value)
    return output


def _no_duplicate_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def publish_audit_checkpoint(
    db,
    case_id: str,
    signing_key: ed25519.Ed25519PrivateKey,
    signing_key_id: str,
    anchor: IndependentCheckpointAnchor,
    trusted_public_keys: Mapping[str, str | bytes],
) -> Dict[str, Any]:
    """Verify prior anchor history, sign the current head, append, and read back."""
    if anchor is None or not isinstance(anchor, IndependentCheckpointAnchor):
        raise IndependentAnchorUnavailable("An independent checkpoint anchor implementation is required.")
    records = audit_records_from_session(db, case_id)
    chain = verify_audit_records(records, case_id)
    if not chain["is_valid"]:
        raise ValueError(f"Cannot anchor invalid audit chain: {chain['status']}.")
    try:
        prior = _decode_anchor_history(anchor.list_checkpoints(case_id, chain["audit_chain_id"]))
        if prior:
            verified_prior = verify_audit_checkpoints(prior, records, trusted_public_keys, require_latest=False)
            if not verified_prior["is_valid"]:
                raise ValueError(f"Existing independent checkpoint history is invalid: {verified_prior['status']}.")
        checkpoint = create_audit_checkpoint(
            case_id, records, signing_key, signing_key_id,
            prior_checkpoints=prior, trusted_public_keys=trusted_public_keys,
        )
        canonical = canonical_json_bytes(checkpoint)
        anchor.append_checkpoint(checkpoint["checkpoint_id"], canonical)
        readback = _decode_anchor_history(anchor.list_checkpoints(case_id, chain["audit_chain_id"]))
    except IndependentAnchorUnavailable:
        raise
    except ValueError:
        # Invalid, stale, or unverifiable stored history is a security failure,
        # not a transport outage. Preserve the distinction for callers.
        raise
    except Exception as exc:
        raise IndependentAnchorUnavailable("Independent checkpoint anchor operation failed.") from exc
    if not readback or readback[-1] != checkpoint:
        raise IndependentAnchorUnavailable("Independent checkpoint anchor readback did not match the submitted checkpoint.")
    result = verify_audit_checkpoints(readback, records, trusted_public_keys, require_latest=True)
    if not result["is_valid"]:
        raise IndependentAnchorUnavailable("Checkpoint anchor readback failed independent verification.")
    return {"checkpoint": checkpoint, "verification": result}


def verify_anchored_audit(
    db,
    case_id: str,
    anchor: IndependentCheckpointAnchor,
    trusted_public_keys: Optional[Mapping[str, str | bytes]],
) -> Dict[str, Any]:
    """Fetch the complete independent history and compare it to DB audit rows."""
    if trusted_public_keys is None or not trusted_public_keys:
        return {"is_valid": False, "status": "AUDIT_CHECKPOINT_TRUST_MISSING", "reason": "Explicit checkpoint trust configuration is missing."}
    if anchor is None or not isinstance(anchor, IndependentCheckpointAnchor):
        return {"is_valid": False, "status": "EXTERNAL_ANCHOR_UNAVAILABLE", "reason": "Independent checkpoint anchor is unavailable."}
    try:
        records = audit_records_from_session(db, case_id)
        chain = verify_audit_records(records, case_id)
        if not chain["is_valid"]:
            return chain
        raw_history = anchor.list_checkpoints(case_id, chain["audit_chain_id"])
        checkpoints = _decode_anchor_history(raw_history)
    except Exception:
        return {"is_valid": False, "status": "EXTERNAL_ANCHOR_UNAVAILABLE", "reason": "Independent checkpoint history could not be retrieved."}
    return verify_audit_checkpoints(checkpoints, records, trusted_public_keys, require_latest=True)


def _read_secret_file(path_value: str, limit: int) -> bytes:
    path = Path(path_value)
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise CheckpointConfigurationError("Checkpoint key file is not a safe regular file.")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise CheckpointConfigurationError("Checkpoint key path changed while opening.")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise CheckpointConfigurationError("Checkpoint key file exceeds the permitted size.")
        return data
    finally:
        os.close(fd)


def load_checkpoint_signing_config(environ: Optional[Mapping[str, str]] = None):
    """Load only an explicitly configured private key and key id; never generate."""
    env = os.environ if environ is None else environ
    key_path = env.get("AUDIT_CHECKPOINT_SIGNING_KEY_FILE")
    key_id = env.get("AUDIT_CHECKPOINT_SIGNING_KEY_ID")
    if not key_path or not key_id:
        raise CheckpointConfigurationError("AUDIT_CHECKPOINT_SIGNING_KEY_FILE and AUDIT_CHECKPOINT_SIGNING_KEY_ID must be configured.")
    if not _KEY_ID.fullmatch(key_id):
        raise CheckpointConfigurationError("Configured checkpoint signing key id is invalid.")
    try:
        key = load_private_key_pem(_read_secret_file(key_path, 16_384))
    except CheckpointConfigurationError:
        raise
    except Exception as exc:
        raise CheckpointConfigurationError("Configured checkpoint private key could not be loaded.") from exc
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise CheckpointConfigurationError("Configured checkpoint private key must be Ed25519.")
    return key, key_id


def load_trusted_checkpoint_keys(path: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Load explicit public-only key trust config, kept outside the audit DB."""
    env = os.environ if environ is None else environ
    trust_path = path or env.get("AUDIT_CHECKPOINT_TRUSTED_KEYS_FILE")
    if not trust_path:
        raise CheckpointConfigurationError("AUDIT_CHECKPOINT_TRUSTED_KEYS_FILE must be configured.")
    raw = _read_secret_file(trust_path, 1024 * 1024)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CheckpointConfigurationError("Checkpoint trust file must be valid JSON with unique keys.") from exc
    if not isinstance(data, dict) or not data:
        raise CheckpointConfigurationError("Checkpoint trust file must map key ids to public PEMs.")
    keys, _ = _validate_trust_map(data)
    if keys is None:
        raise CheckpointConfigurationError("Checkpoint trust file contains invalid or non-Ed25519 public keys.")
    return dict(data)
