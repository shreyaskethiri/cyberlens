#!/usr/bin/env python3
"""
Standalone Forensic Offline Verifier.
Dependencies:
- Python 3.11+
- 'cryptography' library (for Ed25519 digital signature verification)
- Optional: 'ffprobe' CLI on system PATH (if raw video file re-demuxing is requested)

Verifies:
1. Whole-file dual hashes (SHA-256 + SHA3-256)
2. Pinned decoder build version consistency
3. Per-packet elementary bitstream hashes
4. Genesis Anchor H_0 and Frame-by-Frame Hash Chain H_n
5. Binary Merkle Tree Root (domain-separated prefixes LEAF-v1 / NODE-v1)
6. Manifest Ed25519 Digital Signature
7. TSA Time-Stamp Token Imprint Digest
8. Append-Only Audit Log Cryptographic Chain
9. Identifies the FIRST failing index (0-based) upon any tampering
"""

import sys
import os
import json
import struct
import hashlib
import argparse
import subprocess
import tempfile
import re
import stat
import base64
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.m2_integrity.packet_verifier import verify_packet_ranges
from cctv_forensics.m2_integrity.evidence_snapshot import create_verified_snapshot

try:
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.hazmat.primitives import serialization
    from cryptography.exceptions import InvalidSignature
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False


GENESIS_PREFIX = b"CCTVFORENSIC-v1"
FRAME_PREFIX = b"FRAME-v1"
LEAF_PREFIX = b"LEAF-v1"
NODE_PREFIX = b"NODE-v1"
AUDIT_GENESIS_PREFIX = b"AUDIT-GENESIS-v1"
MAX_BUNDLE_JSON_BYTES = 64 * 1024 * 1024
MAX_FRAME_RECORDS = 250_000
MAX_AUDIT_ENTRIES = 250_000
MAX_TIMESTAMP_TOKEN_BYTES = 4 * 1024 * 1024
_HEX_256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_SIGNATURE_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_SNAPSHOT_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _failure(failure_type: str, reason: str, **details) -> Dict[str, Any]:
    return {"verdict": "FAIL", "failure_type": failure_type, "first_failing_index": None, "reason": reason, **details}


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and _HEX_256_RE.fullmatch(value) is not None


def _validate_bundle_shape(bundle: Any) -> Optional[Dict[str, Any]]:
    """Bound and validate package structure before hashing or cryptographic work."""
    if not isinstance(bundle, dict):
        return _failure("BUNDLE_INVALID", "Evidence package must be a JSON object.")
    if set(bundle) - {"manifest", "frames", "audit_logs", "video_path"}:
        return _failure("BUNDLE_FIELDS_INVALID", "Evidence package contains unsupported top-level fields.")
    manifest = bundle.get("manifest")
    frames = bundle.get("frames")
    if not isinstance(manifest, dict):
        return _failure("MANIFEST_INVALID", "Manifest must be a JSON object.")
    if not isinstance(frames, list):
        return _failure("FRAME_RECORDS_INVALID", "Frame records must be a JSON array.")
    if len(frames) > MAX_FRAME_RECORDS:
        return _failure("BUNDLE_LIMIT_EXCEEDED", "Frame record count exceeds the verifier limit.")

    version = manifest.get("version")
    if not isinstance(version, str) or version not in {"CCTVFORENSIC-v1", "CCTVFORENSIC-v2"}:
        return _failure("MANIFEST_VERSION_UNSUPPORTED", "Manifest version is missing or unsupported.")
    required = {
        "version", "evidence_id", "case_id", "file_sha256", "file_sha3_256",
        "stream_params_hash", "chain_root", "merkle_root", "total_frames",
        "pinned_decoder", "retention_policy", "packet_ranges",
        "signer_fingerprint_sha256", "timestamp_provider", "signature_hex",
        "public_key_pem", "tsa_token",
    }
    allowed = required | ({"verified_snapshot"} if version == "CCTVFORENSIC-v2" else set())
    if "timestamp_provider" not in manifest or "tsa_token" not in manifest or manifest.get("tsa_token") in (None, {}):
        return _failure("TIMESTAMP_MISSING", "Manifest does not contain a timestamp provider and token.", timestamp_trust_status="MISSING")
    if required - set(manifest):
        return _failure("MANIFEST_FIELDS_MISSING", "Manifest is missing required fields.")
    if set(manifest) - allowed:
        return _failure("MANIFEST_FIELDS_UNSUPPORTED", "Manifest contains unsupported fields or algorithms.")
    if version == "CCTVFORENSIC-v2" and "verified_snapshot" not in manifest:
        return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 manifest requires verified snapshot metadata.")
    if version == "CCTVFORENSIC-v1" and "verified_snapshot" in manifest:
        return _failure("MANIFEST_FIELDS_UNSUPPORTED", "Version 1 manifest cannot contain version 2 snapshot metadata.")

    for field in ("evidence_id", "case_id", "pinned_decoder"):
        value = manifest.get(field)
        if not isinstance(value, str) or not value or len(value) > 512:
            return _failure("MANIFEST_FIELDS_INVALID", f"Manifest field {field} is invalid.")
    for field in ("file_sha256", "file_sha3_256", "stream_params_hash", "chain_root", "merkle_root", "signer_fingerprint_sha256"):
        if not _is_hash(manifest.get(field)):
            return _failure("MANIFEST_HASH_INVALID", f"Manifest field {field} must be a 32-byte hexadecimal digest.")
    total_frames = manifest.get("total_frames")
    if not isinstance(total_frames, int) or isinstance(total_frames, bool) or not 0 <= total_frames <= MAX_FRAME_RECORDS:
        return _failure("BUNDLE_LIMIT_EXCEEDED", "Manifest frame count is invalid or exceeds the verifier limit.")
    retention = manifest.get("retention_policy")
    ranges = manifest.get("packet_ranges")
    if not isinstance(retention, dict) or not isinstance(ranges, list):
        return _failure("MANIFEST_FIELDS_INVALID", "Retention policy and packet ranges must have the expected object/array types.")
    if len(ranges) > MAX_FRAME_RECORDS:
        return _failure("BUNDLE_LIMIT_EXCEEDED", "Packet range count exceeds the verifier limit.")
    if len(ranges) != total_frames:
        return _failure("PACKET_RANGES_MISSING" if not ranges else "PACKET_RANGES_INVALID", "Packet range count does not match the manifest frame count.")
    embedded_video_path = bundle.get("video_path")
    if embedded_video_path is not None and (not isinstance(embedded_video_path, str) or len(embedded_video_path) > 4096):
        return _failure("VIDEO_PATH_INVALID", "Embedded evidence path has an invalid type or length.")

    provider = manifest.get("timestamp_provider")
    if not isinstance(provider, str) or provider not in {"SIMULATED", "REAL", "TEST_TSA"}:
        return _failure("TIMESTAMP_UNVERIFIED", "Timestamp provider label is missing or unsupported.", timestamp_trust_status="UNVERIFIED")
    signature = manifest.get("signature_hex")
    public_key = manifest.get("public_key_pem")
    if not isinstance(signature, str) or not _HEX_SIGNATURE_RE.fullmatch(signature):
        return _failure("MANIFEST_SIGNATURE_INVALID", "Manifest Ed25519 signature encoding is invalid.")
    if not isinstance(public_key, str) or not public_key.startswith("-----BEGIN PUBLIC KEY-----") or len(public_key) > 16_384:
        return _failure("MANIFEST_SIGNATURE_INVALID", "Manifest public key encoding is invalid.")
    computed_fp = hashlib.sha256(public_key.strip().encode("utf-8")).hexdigest()
    if computed_fp != manifest["signer_fingerprint_sha256"].lower():
        return _failure("MANIFEST_SIGNATURE_INVALID", "Manifest signer fingerprint does not match its public key.")

    token = manifest.get("tsa_token")
    if not isinstance(token, dict):
        return _failure("TIMESTAMP_TOKEN_INVALID", "Timestamp token must be an object.", timestamp_trust_status="INVALID")
    try:
        token_size = len(json.dumps(token, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        return _failure("TIMESTAMP_TOKEN_INVALID", "Timestamp token cannot be safely encoded.", timestamp_trust_status="INVALID")
    if token_size > MAX_TIMESTAMP_TOKEN_BYTES:
        return _failure("BUNDLE_LIMIT_EXCEEDED", "Timestamp token exceeds the verifier limit.")
    if provider == "SIMULATED" and token.get("is_simulated") is not True:
        return _failure("TIMESTAMP_UNVERIFIED", "SIMULATED provider label does not match the token type.", timestamp_trust_status="UNVERIFIED")
    if provider == "REAL" and token.get("is_simulated") is not False:
        return _failure("TIMESTAMP_UNVERIFIED", "A simulated token cannot be labeled as a trusted RFC 3161 token.", timestamp_trust_status="UNVERIFIED")
    if provider == "TEST_TSA" and (
        token.get("is_simulated") is not False or token.get("provider_type") != "TEST_TSA"
    ):
        return _failure("TIMESTAMP_UNVERIFIED", "TEST_TSA manifest label does not match a TEST_TSA token.", timestamp_trust_status="UNVERIFIED")
    if provider == "REAL" and token.get("provider_type") == "TEST_TSA":
        return _failure("TIMESTAMP_UNVERIFIED", "A local TEST_TSA token cannot be labeled as an external trusted TSA.", timestamp_trust_status="UNVERIFIED")
    try:
        if provider == "SIMULATED":
            if set(token) != {"is_simulated", "tsa_payload", "tsa_signature_hex", "tsa_public_key_pem"}:
                return _failure("TIMESTAMP_TOKEN_INVALID", "Simulated token fields are missing or unsupported.", timestamp_trust_status="INVALID")
            if (not isinstance(token["tsa_payload"], dict)
                    or not isinstance(token["tsa_signature_hex"], str)
                    or not _HEX_SIGNATURE_RE.fullmatch(token["tsa_signature_hex"])
                    or not isinstance(token["tsa_public_key_pem"], str)
                    or len(token["tsa_public_key_pem"]) > 16_384):
                return _failure("TIMESTAMP_TOKEN_INVALID", "Simulated token payload or signature is malformed.", timestamp_trust_status="INVALID")
        else:
            if not {"is_simulated", "provider_type", "token_der_b64", "tsa_payload"} <= set(token) or set(token) - {"is_simulated", "provider_type", "token_der_b64", "tst_der_b64", "tsa_payload"}:
                return _failure("TIMESTAMP_TOKEN_INVALID", "RFC 3161 token fields are missing or unsupported.", timestamp_trust_status="INVALID")
            if not isinstance(token["tsa_payload"], dict):
                return _failure("TIMESTAMP_TOKEN_INVALID", "RFC 3161 token metadata is malformed.", timestamp_trust_status="INVALID")
            if not isinstance(token.get("provider_type"), str) or not token["provider_type"] or len(token["provider_type"]) > 128:
                return _failure("TIMESTAMP_TOKEN_INVALID", "RFC 3161 provider identifier is malformed.", timestamp_trust_status="INVALID")
            for key in ("token_der_b64", "tst_der_b64"):
                if key not in token:
                    continue
                raw_token = token[key]
                if not isinstance(raw_token, str) or len(raw_token) > ((MAX_TIMESTAMP_TOKEN_BYTES + 2) // 3) * 4:
                    return _failure("TIMESTAMP_TOKEN_INVALID", "RFC 3161 token encoding is malformed or oversized.", timestamp_trust_status="INVALID")
                base64.b64decode(raw_token, validate=True)
    except (ValueError, TypeError, KeyError):
        return _failure("TIMESTAMP_TOKEN_INVALID", "Timestamp token encoding is malformed.", timestamp_trust_status="INVALID")

    if version == "CCTVFORENSIC-v2":
        snapshot = manifest.get("verified_snapshot")
        snapshot_required = {
            "snapshot_id", "size_bytes", "sha256", "sha3_256", "created_at",
            "source_device", "source_inode", "source_mtime_ns", "snapshot_device", "snapshot_inode",
        }
        snapshot_allowed = snapshot_required | {
            "stored_path", "storage_backend", "timestamp_capture",
            "format_assessment", "derived_working_copy",
        }
        if (not isinstance(snapshot, dict) or snapshot_required - set(snapshot)
                or set(snapshot) - snapshot_allowed):
            return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 snapshot metadata fields are invalid.")
        if (not isinstance(snapshot.get("snapshot_id"), str) or not _SNAPSHOT_ID_RE.fullmatch(snapshot["snapshot_id"])
                or not isinstance(snapshot.get("size_bytes"), int) or isinstance(snapshot.get("size_bytes"), bool)
                or snapshot["size_bytes"] < 0 or not _is_hash(snapshot.get("sha256"))
                or not _is_hash(snapshot.get("sha3_256")) or not isinstance(snapshot.get("created_at"), str)):
            return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 snapshot metadata values are invalid.")
        for field in ("source_device", "source_inode", "source_mtime_ns", "snapshot_device", "snapshot_inode"):
            if not isinstance(snapshot.get(field), int) or isinstance(snapshot.get(field), bool):
                return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 snapshot source metadata values are invalid.")
        if "stored_path" in snapshot and (
                not isinstance(snapshot["stored_path"], str) or not snapshot["stored_path"]
                or len(snapshot["stored_path"]) > 4096):
            return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 permanent storage reference is invalid.")
        if "storage_backend" in snapshot and (
                not isinstance(snapshot["storage_backend"], str) or not snapshot["storage_backend"]
                or len(snapshot["storage_backend"]) > 128):
            return _failure("SNAPSHOT_METADATA_INVALID", "Version 2 storage backend label is invalid.")
        for field in ("format_assessment", "derived_working_copy"):
            if field in snapshot:
                try:
                    encoded = json.dumps(snapshot[field], allow_nan=False, separators=(",", ":"))
                except (TypeError, ValueError, RecursionError):
                    return _failure("SNAPSHOT_METADATA_INVALID", "Signed M1 metadata cannot be safely parsed.")
                if not isinstance(snapshot[field], dict) or len(encoded.encode("utf-8")) > 1024 * 1024:
                    return _failure("SNAPSHOT_METADATA_INVALID", "Signed M1 metadata is malformed or oversized.")
        if "timestamp_capture" in snapshot:
            capture = snapshot["timestamp_capture"]
            if (not isinstance(capture, dict)
                    or set(capture) != {"schema", "capture_id", "relative_path"}
                    or capture.get("schema") != "PS09-RFC3161-CAPTURE-v1"
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", manifest.get("evidence_id", ""))
                    or not isinstance(capture.get("capture_id"), str)
                    or not re.fullmatch(r"[0-9a-f]{32}", capture["capture_id"])
                    or capture.get("relative_path") != f"{manifest.get('evidence_id')}/{capture.get('capture_id')}/capture_manifest.json"):
                return _failure("TIMESTAMP_CAPTURE_INVALID", "Signed timestamp capture locator is malformed.")
            if manifest.get("timestamp_provider") not in {"REAL", "TEST_TSA"}:
                return _failure("TIMESTAMP_CAPTURE_INVALID", "Timestamp capture locator requires an RFC 3161 provider.")
        if snapshot["sha256"].lower() != manifest["file_sha256"].lower() or snapshot["sha3_256"].lower() != manifest["file_sha3_256"].lower():
            return _failure("SNAPSHOT_METADATA_INVALID", "Snapshot digests differ from the registered manifest digests.")

    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} must be an object.", first_failing_index=index)
        if set(frame) - {"frame_index", "pts", "packet_offset", "packet_size", "packet_hash", "decoded_hash", "chain_hash", "dts"}:
            return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} contains unsupported fields.", first_failing_index=index)
        if not isinstance(frame.get("frame_index"), int) or isinstance(frame.get("frame_index"), bool):
            return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} has an invalid index type.", first_failing_index=index)
        if frame.get("frame_index") != index:
            return _failure("FRAME_SEQUENCE_BROKEN", f"Frame sequence broken at 0-based position {index}: expected index {index}, got {frame.get('frame_index')}", first_failing_index=index)
        if (not isinstance(frame.get("pts"), int) or isinstance(frame.get("pts"), bool)
                or not -(1 << 63) <= frame.get("pts", 0) < (1 << 63)):
            return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} has invalid PTS fields.", first_failing_index=index)
        if "dts" in frame and (not isinstance(frame["dts"], int) or isinstance(frame["dts"], bool) or not -(1 << 63) <= frame["dts"] < (1 << 63)):
            return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} has invalid DTS.", first_failing_index=index)
        for field in ("packet_offset", "packet_size"):
            if field in frame and (not isinstance(frame[field], int) or isinstance(frame[field], bool) or frame[field] < 0):
                return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} has invalid {field}.", first_failing_index=index)
        for field in ("packet_hash", "decoded_hash", "chain_hash"):
            if not _is_hash(frame.get(field)):
                return _failure("FRAME_RECORDS_INVALID", f"Frame record {index} has an invalid {field}.", first_failing_index=index)

    if len(frames) != total_frames:
        return _failure("FRAME_COUNT_MISMATCH", f"Frame count differs from signed manifest! Present: {len(frames)} != Manifest: {total_frames}", first_failing_index=min(len(frames), total_frames))

    if "audit_logs" in bundle:
        entries = bundle["audit_logs"]
        if not isinstance(entries, list):
            return _failure("AUDIT_CHAIN_INVALID", "Audit records must be an array.")
        if len(entries) > MAX_AUDIT_ENTRIES:
            return _failure("BUNDLE_LIMIT_EXCEEDED", "Audit record count exceeds the verifier limit.")
    return None


def hash_leaf(index: int, frame_chain_hash: bytes) -> bytes:
    idx_bytes = struct.pack(">Q", index)
    return hashlib.sha256(LEAF_PREFIX + idx_bytes + frame_chain_hash).digest()


def hash_internal_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def compute_merkle_root(frame_chain_hashes: List[bytes]) -> str:
    if not frame_chain_hashes:
        return ""
    current_level = [hash_leaf(i, h) for i, h in enumerate(frame_chain_hashes)]
    while len(current_level) > 1:
        next_level = []
        for i in range(0, len(current_level), 2):
            if i + 1 < len(current_level):
                next_level.append(hash_internal_node(current_level[i], current_level[i + 1]))
            else:
                # Promote solitary node up the tree without duplication
                next_level.append(current_level[i])
        current_level = next_level
    return current_level[0].hex()


def compute_genesis_anchor(case_id: str, file_sha256_hex: str, stream_params_hash_hex: str) -> bytes:
    case_bytes = case_id.encode("utf-8")
    case_len_bytes = struct.pack(">I", len(case_bytes))
    file_sha256_raw = bytes.fromhex(file_sha256_hex)
    stream_params_raw = bytes.fromhex(stream_params_hash_hex)
    payload = GENESIS_PREFIX + case_len_bytes + case_bytes + file_sha256_raw + stream_params_raw
    return hashlib.sha256(payload).digest()


def compute_frame_hash(
    prev_chain_hash: bytes,
    frame_index: int,
    pts: int,
    packet_hash_hex: str,
    decoded_hash_hex: str
) -> bytes:
    n_bytes = struct.pack(">Q", frame_index)
    pts_bytes = struct.pack(">q", pts)
    packet_raw = bytes.fromhex(packet_hash_hex)
    decoded_raw = bytes.fromhex(decoded_hash_hex)
    payload = FRAME_PREFIX + prev_chain_hash + n_bytes + pts_bytes + packet_raw + decoded_raw
    return hashlib.sha256(payload).digest()


def verify_ed25519_sig(pub_pem_str: str, sig_hex: str, message_bytes: bytes) -> bool:
    if not CRYPTO_AVAILABLE:
        print("[WARNING] 'cryptography' library not installed. Digital signature verification skipped.")
        return False
    try:
        pub_key = serialization.load_pem_public_key(pub_pem_str.encode("utf-8"))
        if not isinstance(pub_key, ed25519.Ed25519PublicKey):
            return False
        pub_key.verify(bytes.fromhex(sig_hex), message_bytes)
        return True
    except (InvalidSignature, ValueError, Exception):
        return False


def verify_audit_log_chain(audit_entries: List[Dict[str, Any]], case_id: str) -> Tuple[bool, Optional[int], str]:
    if not isinstance(case_id, str) or not isinstance(audit_entries, list) or len(audit_entries) > MAX_AUDIT_ENTRIES:
        return False, None, "Audit record collection is invalid or exceeds the verifier limit"
    if not audit_entries:
        return True, None, "No audit entries"
    current_prev = hashlib.sha256(AUDIT_GENESIS_PREFIX + case_id.encode("utf-8")).hexdigest()
    for idx, entry in enumerate(audit_entries):
        if not isinstance(entry, dict):
            return False, idx + 1, f"Audit record {idx + 1} is not an object"
        if set(entry) != {"seq", "prev_entry_hash", "entry_hash", "payload"}:
            return False, idx + 1, f"Audit record {idx + 1} has missing or unsupported fields"
        seq = entry.get("seq")
        prev_hash = entry.get("prev_entry_hash")
        entry_hash = entry.get("entry_hash")
        payload = entry.get("payload")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq != idx + 1:
            return False, idx + 1, f"Audit sequence is missing, duplicated, or out of order at position {idx + 1}"
        if not _is_hash(prev_hash) or not _is_hash(entry_hash) or not isinstance(payload, dict):
            return False, seq, f"Audit record {seq} has malformed hashes or payload"
        if prev_hash.lower() != current_prev.lower():
            return False, seq, f"Audit log broken at sequence {seq}: prev_hash mismatch"
        try:
            canon_payload = canonical_json_dumps(payload).encode("utf-8")
        except (TypeError, ValueError, RecursionError):
            return False, seq, f"Audit payload {seq} cannot be encoded canonically"
        expected_entry_hash = hashlib.sha256(bytes.fromhex(current_prev) + canon_payload).hexdigest()
        if expected_entry_hash.lower() != entry_hash.lower():
            return False, seq, f"Audit entry payload tampered at sequence {seq}"
        current_prev = entry_hash
    return True, None, "Audit chain verified"


def verify_bundle(
    bundle_data: Dict[str, Any],
    raw_video_path: Optional[str] = None,
    trusted_key_path: Optional[str] = None,
    trusted_fingerprint: Optional[str] = None,
    tsa_ca_file: Optional[str] = None,
    audit_checkpoints: Optional[List[Dict[str, Any]]] = None,
    trusted_audit_keys: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Verify a bundle against one stable, hash-checked snapshot of its video.

    The caller-supplied path is opened once for snapshot creation. All later
    full-file and packet-range reads use that snapshot, closing the previous
    verify-then-reopen gap for path-based package verification.
    """
    shape_error = _validate_bundle_shape(bundle_data)
    if shape_error:
        return shape_error
    if audit_checkpoints is not None and (not trusted_audit_keys or not isinstance(audit_checkpoints, list)):
        return _failure("AUDIT_CHECKPOINT_TRUST_MISSING", "External audit checkpoints require an explicit trusted public-key map.")
    if trusted_fingerprint is not None and not _is_hash(trusted_fingerprint):
        return _failure("SIGNER_TRUST_ANCHOR_INVALID", "Trusted signer fingerprint must be a 32-byte hexadecimal digest.")
    if raw_video_path is not None and not isinstance(raw_video_path, (str, os.PathLike)):
        return _failure("VIDEO_PATH_INVALID", "Evidence path must be a filesystem path.")
    try:
        with tempfile.TemporaryDirectory(prefix="cctv-standalone-trust-") as trust_dir:
            if trusted_key_path is not None:
                try:
                    key_bytes = _read_regular_nofollow(trusted_key_path, 16_384)
                except (OSError, ValueError):
                    return _failure("SIGNER_TRUST_ANCHOR_INVALID", "Signer trust file is unavailable or unsafe.")
                key_copy = Path(trust_dir) / "trusted-signer.pem"
                key_copy.write_bytes(key_bytes)
                os.chmod(key_copy, 0o600)
                trusted_key_path = str(key_copy)
            if tsa_ca_file is not None:
                try:
                    ca_bytes = _read_regular_nofollow(tsa_ca_file, 8 * 1024 * 1024)
                except (OSError, ValueError):
                    return _failure("TIMESTAMP_UNVERIFIED", "TSA trust file is unavailable or unsafe.", timestamp_trust_status="UNVERIFIED")
                ca_copy = Path(trust_dir) / "tsa-trust.pem"
                ca_copy.write_bytes(ca_bytes)
                os.chmod(ca_copy, 0o600)
                tsa_ca_file = str(ca_copy)

            if not raw_video_path:
                result = _verify_bundle_snapshot(bundle_data, None, trusted_key_path, trusted_fingerprint, tsa_ca_file, audit_checkpoints, trusted_audit_keys)
                return _finalize_verdict(result)
            with tempfile.TemporaryDirectory(prefix="cctv-verified-package-") as temp_dir:
                try:
                    snapshot = create_verified_snapshot(raw_video_path, temp_dir)
                except FileNotFoundError:
                    return _failure("VIDEO_FILE_NOT_FOUND", "Evidence file could not be safely opened.")
                except (OSError, ValueError):
                    return _failure("VIDEO_SNAPSHOT_INVALID", "Evidence snapshot could not be safely created or verified.")
                result = _verify_bundle_snapshot(
                    bundle_data, str(snapshot.path), trusted_key_path, trusted_fingerprint, tsa_ca_file,
                    audit_checkpoints, trusted_audit_keys,
                )
                return _finalize_verdict(result)
    except Exception:
        # Malformed attacker-controlled nested values and third-party parser
        # failures must produce a stable failure instead of crashing the CLI.
        return _failure("VERIFIER_INPUT_INVALID", "Verification input was malformed or could not be safely processed.")


def _finalize_verdict(result: Dict[str, Any]) -> Dict[str, Any]:
    """Add stable failure metadata and enforce B-09 primary precedence."""
    if result.get("verdict") == "FAIL":
        chain_failures = {
            "FRAME_SEQUENCE_BROKEN", "FRAME_TAMPER_DETECTED", "FRAME_COUNT_MISMATCH",
            "CHAIN_ROOT_MISMATCH", "MERKLE_ROOT_MISMATCH",
        }
        if result.get("failure_type") in chain_failures:
            result["failure_type"] = "CHAIN_MISMATCH"
        failures = result.get("all_failures")
        if not isinstance(failures, list) or not failures:
            failures = [{"failure_type": result.get("failure_type"), "reason": result.get("reason")}]
        if result.get("file_hash_mismatch") and result.get("failure_type") != "FILE_HASH_MISMATCH":
            failures.insert(0, {"failure_type": "FILE_HASH_MISMATCH"})
            result["failure_type"] = "FILE_HASH_MISMATCH"
        result["all_failures"] = failures
        if "localization" not in result:
            kind = "packet" if result.get("first_failing_index") is not None else "structural"
            result["localization"] = {"kind": kind}
            if kind == "packet":
                result["localization"].update({
                    "index": result.get("first_failing_index"),
                    "offset": result.get("first_differing_packet_offset"),
                    "size": result.get("expected_packet_size"),
                })
    elif result.get("verdict") in {
        "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED", "TIMESTAMP_UNVERIFIED",
        "TIMESTAMP_NOT_INDEPENDENT",
    }:
        result.setdefault("all_failures", [])
        result.setdefault("localization", None)
    return result


def _verify_bundle_snapshot(
    bundle_data: Dict[str, Any],
    raw_video_path: Optional[str],
    trusted_key_path: Optional[str],
    trusted_fingerprint: Optional[str],
    tsa_ca_file: Optional[str],
    audit_checkpoints: Optional[List[Dict[str, Any]]] = None,
    trusted_audit_keys: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Evaluate each B-09 layer and return the first failing layer plus all failures."""
    base_result = _verify_bundle_snapshot_base(
        bundle_data, raw_video_path, trusted_key_path, trusted_fingerprint,
        tsa_ca_file, audit_checkpoints, trusted_audit_keys,
    )
    manifest = bundle_data.get("manifest") if isinstance(bundle_data, dict) else None
    if not isinstance(manifest, dict):
        return base_result

    # Preserve fail-closed failures from package, audit-chain and path checks.
    # They are outside the B-09 verdict precedence list, but must not be
    # overwritten by a later non-failure timestamp/signer status.
    if base_result.get("verdict") == "FAIL" and base_result.get("failure_type") not in {
        "FRAME_SEQUENCE_BROKEN", "FRAME_TAMPER_DETECTED", "FRAME_COUNT_MISMATCH",
        "CHAIN_ROOT_MISMATCH", "MERKLE_ROOT_MISMATCH", "MANIFEST_SIGNATURE_INVALID",
        "SIGNER_NOT_TRUSTED", "TIMESTAMP_TOKEN_MISMATCH", "TIMESTAMP_INVALID",
        "TIMESTAMP_TOKEN_INVALID", "FILE_HASH_MISMATCH", "PACKET_MISMATCH",
    }:
        return _finalize_verdict(base_result)

    failures: List[Dict[str, Any]] = []
    localization = {"kind": "structural"}
    raw_integrity = None
    if raw_video_path:
        try:
            raw_integrity = verify_packet_ranges(
                raw_video_path,
                manifest.get("packet_ranges"),
                expected_sha256=manifest.get("file_sha256"),
                expected_sha3_256=manifest.get("file_sha3_256") or None,
            )
        except Exception:
            raw_integrity = {
                "is_valid": False,
                "failure_type": "PACKET_RANGES_INVALID",
                "localization": {"kind": "structural"},
                "reason": "Evidence ranges could not be safely verified.",
            }
        if raw_integrity.get("file_hash_mismatch"):
            localization = raw_integrity.get("localization") or {"kind": "structural"}
            failures.append({
                "failure_type": "FILE_HASH_MISMATCH",
                "localization": localization,
                "reason": raw_integrity.get("reason"),
            })
        elif raw_integrity.get("failure_type") == "PACKET_MISMATCH":
            localization = raw_integrity.get("localization") or {"kind": "structural"}
            failures.append({
                "failure_type": "PACKET_MISMATCH",
                "localization": localization,
                "reason": raw_integrity.get("reason"),
            })
        elif not raw_integrity.get("is_valid"):
            failures.append({
                "failure_type": raw_integrity.get("failure_type", "PACKET_RANGES_INVALID"),
                "localization": {"kind": "structural"},
                "reason": raw_integrity.get("reason", "Signed packet ranges are invalid."),
            })

    # The base verifier may return on a frame-record/packet-range mismatch
    # before its audit and timestamp checks. Keep that comparison in the
    # layered result instead of treating valid file bytes as sufficient.
    signed_ranges = manifest.get("packet_ranges", [])
    frame_records = bundle_data.get("frames", [])
    if isinstance(signed_ranges, list) and isinstance(frame_records, list):
        for index, (frame, packet) in enumerate(zip(frame_records, signed_ranges)):
            fields = ("frame_index", "pts", "packet_offset", "packet_size", "packet_hash")
            if any(frame.get(field) != packet.get(field) for field in fields):
                failures.append({
                    "failure_type": "PACKET_MISMATCH",
                    "first_failing_index": index,
                    "reason": "Bundle packet metadata differs from a signed packet range.",
                })
                break

    # Check the chain independently of the file, signature, signer and timestamp
    # layers so an earlier failure never hides a second detected condition.
    try:
        from cctv_forensics.m2_integrity.chain import verify_frame_chain

        chain_ok, chain_index, chain_reason = verify_frame_chain(
            case_id=manifest.get("case_id", ""),
            file_sha256_hex=manifest.get("file_sha256", ""),
            stream_params_hash_hex=manifest.get("stream_params_hash", ""),
            frames_data=bundle_data.get("frames", []),
            expected_chain_root_hex=manifest.get("chain_root", ""),
            expected_merkle_root_hex=manifest.get("merkle_root", ""),
        )
    except Exception:
        chain_ok, chain_index, chain_reason = False, None, "Frame chain could not be safely verified."
    if not chain_ok:
        failures.append({
            "failure_type": "CHAIN_MISMATCH",
            "first_failing_index": chain_index,
            "reason": chain_reason,
        })

    # Validate the self-signature separately from signer trust.
    public_key = manifest.get("public_key_pem", "")
    signature = manifest.get("signature_hex", "")
    signer_fp = hashlib.sha256(public_key.strip().encode("utf-8")).hexdigest().lower() if isinstance(public_key, str) and public_key else None
    signable = {k: v for k, v in manifest.items() if k not in ("signature_hex", "public_key_pem", "tsa_token")}
    try:
        signature_ok = bool(signature and public_key) and verify_ed25519_sig(
            public_key, signature, canonical_json_dumps(signable).encode("utf-8")
        )
    except Exception:
        signature_ok = False
    if not signature_ok:
        failures.append({"failure_type": "MANIFEST_SIGNATURE_INVALID", "reason": "Manifest signature did not verify."})

    trust_supplied = bool(trusted_fingerprint or trusted_key_path)
    trusted_fp = trusted_fingerprint.strip().lower() if trusted_fingerprint else None
    if trusted_key_path:
        try:
            trusted_bytes = _read_regular_nofollow(trusted_key_path, 16_384)
            trusted_fp = hashlib.sha256(trusted_bytes.decode("utf-8").strip().encode("utf-8")).hexdigest().lower()
            trust_supplied = True
        except Exception:
            trusted_fp = "<unavailable-trust-anchor>"
            trust_supplied = True
    if trust_supplied and (not signer_fp or signer_fp != trusted_fp):
        failures.append({
            "failure_type": "SIGNER_NOT_TRUSTED",
            "signer_fingerprint": signer_fp,
            "trusted_fingerprint": trusted_fp,
        })

    # Verify timestamp state independently where supported. TEST_TSA and
    # SIMULATED are non-failure states, but never qualify for PASS.
    token = manifest.get("tsa_token") or {}
    provider = manifest.get("timestamp_provider")
    timestamp_failure = None
    timestamp_nonfailure = None
    try:
        manifest_hash = hashlib.sha256(canonical_json_dumps(signable).encode("utf-8")).hexdigest()
        snapshot_metadata = manifest.get("verified_snapshot")
        capture_locator = snapshot_metadata.get("timestamp_capture") if isinstance(snapshot_metadata, dict) else None
        if capture_locator is not None:
            capture_root = os.getenv("TSA_CAPTURE_DIR")
            if not capture_root or not tsa_ca_file:
                timestamp_failure = "TIMESTAMP_INVALID"
            else:
                try:
                    from cctv_forensics.m2_integrity.timestamp_capture import verify_timestamp_capture
                    capture_path = Path(capture_root) / capture_locator["relative_path"]
                    capture_result = verify_timestamp_capture(
                        capture_path,
                        manifest.get("public_key_pem", ""),
                        manifest,
                        capture_root=capture_root,
                        tsa_ca_file=tsa_ca_file,
                    )
                    if not capture_result.get("is_valid"):
                        timestamp_failure = "TIMESTAMP_INVALID"
                except Exception:
                    timestamp_failure = "TIMESTAMP_INVALID"

        if timestamp_failure:
            pass
        elif provider == "SIMULATED" and isinstance(token, dict) and token.get("is_simulated") is True:
            from cctv_forensics.m2_integrity.signer import SimulatedTimeStampProvider
            if not SimulatedTimeStampProvider().verify_timestamp_token(token, manifest_hash):
                payload = token.get("tsa_payload") or {}
                timestamp_failure = "TIMESTAMP_TOKEN_MISMATCH" if payload.get("imprint_hash") != manifest_hash else "TIMESTAMP_INVALID"
            else:
                timestamp_nonfailure = "TIMESTAMP_NOT_INDEPENDENT"
        elif provider == "TEST_TSA" and isinstance(token, dict) and token:
            if not tsa_ca_file:
                timestamp_nonfailure = "TIMESTAMP_UNVERIFIED"
            else:
                from cctv_forensics.m2_integrity.signer import RFC3161Client, TSAUnavailable
                try:
                    timestamp_result = RFC3161Client().verify_timestamp_token_detailed(
                        token, manifest_hash, tsa_ca_file=tsa_ca_file
                    )
                    if timestamp_result.get("status") == "UNTRUSTED":
                        timestamp_failure = "TIMESTAMP_UNTRUSTED"
                    elif timestamp_result.get("status") != "TRUSTED":
                        reason = str(timestamp_result.get("reason", "")).lower()
                        timestamp_failure = "TIMESTAMP_TOKEN_MISMATCH" if "imprint" in reason else "TIMESTAMP_INVALID"
                    else:
                        timestamp_nonfailure = "TIMESTAMP_NOT_INDEPENDENT"
                except TSAUnavailable:
                    timestamp_nonfailure = "TIMESTAMP_UNVERIFIED"
        elif provider == "REAL" and isinstance(token, dict) and token:
            if not tsa_ca_file:
                timestamp_nonfailure = "TIMESTAMP_UNVERIFIED"
            else:
                from cctv_forensics.m2_integrity.signer import RFC3161Client, TSAUnavailable
                try:
                    timestamp_result = RFC3161Client().verify_timestamp_token_detailed(
                        token, manifest_hash, tsa_ca_file=tsa_ca_file
                    )
                    if timestamp_result.get("status") != "TRUSTED":
                        reason = str(timestamp_result.get("reason", "" )).lower()
                        timestamp_failure = "TIMESTAMP_TOKEN_MISMATCH" if "imprint" in reason else "TIMESTAMP_INVALID"
                except TSAUnavailable:
                    timestamp_nonfailure = "TIMESTAMP_UNVERIFIED"
        else:
            timestamp_failure = "TIMESTAMP_INVALID"
    except Exception:
        timestamp_failure = "TIMESTAMP_INVALID"
    if timestamp_failure:
        failures.append({"failure_type": timestamp_failure, "provider": provider})

    # The base verifier can stop at a packet or frame-record mismatch before
    # reaching its audit checks. The layered verdict must still verify every
    # supplied audit record (and any independent checkpoint) before it can
    # report a consistent but unverified bundle.
    audit_entries = bundle_data.get("audit_logs", [])
    if audit_entries:
        audit_ok, fail_seq, audit_reason = verify_audit_log_chain(
            audit_entries, manifest.get("case_id", "")
        )
        if not audit_ok:
            failures.append({
                "failure_type": "AUDIT_CHAIN_BROKEN",
                "first_failing_index": fail_seq,
                "reason": audit_reason,
            })
    if audit_checkpoints is not None:
        try:
            from cctv_forensics.m2_integrity.audit_checkpoint import verify_audit_checkpoints
            checkpoint = verify_audit_checkpoints(
                audit_checkpoints, audit_entries, trusted_audit_keys, require_latest=True
            )
        except Exception:
            checkpoint = {"is_valid": False, "status": "AUDIT_CHECKPOINT_INVALID"}
        if not checkpoint.get("is_valid"):
            failures.append({
                "failure_type": checkpoint.get("status", "AUDIT_CHECKPOINT_INVALID"),
                "first_failing_index": checkpoint.get("seq"),
                "reason": checkpoint.get("reason", "External audit checkpoint verification failed."),
            })

    if failures:
        primary = failures[0]
        output = dict(base_result)
        output.update({
            "verdict": "FAIL",
            "failure_type": primary["failure_type"],
            "all_failures": failures,
            "localization": localization if primary["failure_type"] in {"FILE_HASH_MISMATCH", "PACKET_MISMATCH"} else {"kind": "structural"},
        })
        output.setdefault("reason", primary.get("reason", "Verification failed."))
        if primary.get("first_failing_index") is not None:
            output["first_failing_index"] = primary["first_failing_index"]
        return output

    if not trust_supplied:
        output = dict(base_result)
        output.update({
            "verdict": "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED",
            "failure_type": "SIGNER_UNVERIFIED",
            "all_failures": [],
            "localization": None,
        })
        return output
    if timestamp_nonfailure:
        output = dict(base_result)
        output.update({
            "verdict": timestamp_nonfailure,
            "failure_type": timestamp_nonfailure,
            "all_failures": [],
            "localization": None,
            "timestamp_provider": provider,
            "timestamp_status": "SIMULATED" if provider == "SIMULATED" else "UNVERIFIED" if timestamp_nonfailure == "TIMESTAMP_UNVERIFIED" else "TEST_TSA_VERIFIED_LOCALLY",
            "timestamp_trust_status": "SIMULATED" if provider == "SIMULATED" else "UNVERIFIED" if timestamp_nonfailure == "TIMESTAMP_UNVERIFIED" else "TEST_TSA",
        })
        return output
    return _finalize_verdict(base_result)


def _verify_bundle_snapshot_base(
    bundle_data: Dict[str, Any],
    raw_video_path: Optional[str],
    trusted_key_path: Optional[str],
    trusted_fingerprint: Optional[str],
    tsa_ca_file: Optional[str],
    audit_checkpoints: Optional[List[Dict[str, Any]]] = None,
    trusted_audit_keys: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    manifest = bundle_data.get("manifest", {})
    frames = bundle_data.get("frames", [])
    audit_entries = bundle_data.get("audit_logs", [])
    audit_status = "NOT_INCLUDED" if "audit_logs" not in bundle_data else ("EMPTY" if not audit_entries else "VERIFIED")

    case_id = manifest.get("case_id", "")
    recorded_file_sha256 = manifest.get("file_sha256", "").lower()
    recorded_file_sha3_256 = manifest.get("file_sha3_256", "").lower()
    stream_params_hash = manifest.get("stream_params_hash", "").lower()
    expected_chain_root = manifest.get("chain_root", "").lower()
    expected_merkle_root = manifest.get("merkle_root", "").lower()
    total_frames = manifest.get("total_frames", 0)
    manifest_sig_hex = manifest.get("signature_hex", "")
    manifest_pub_pem = manifest.get("public_key_pem", "")
    tsa_token = manifest.get("tsa_token") or {}
    if not isinstance(tsa_token, dict):
        tsa_token = {}

    signer_fingerprint = hashlib.sha256(manifest_pub_pem.strip().encode("utf-8")).hexdigest().lower() if manifest_pub_pem else None

    trust_anchor_supplied = bool(trusted_fingerprint or trusted_key_path)

    trust_failure_reason = None
    if trusted_fingerprint:
        if not signer_fingerprint or signer_fingerprint != trusted_fingerprint.strip().lower():
            trust_failure_reason = (
                f"Manifest public key fingerprint '{signer_fingerprint}' does not match "
                f"trusted fingerprint '{trusted_fingerprint.strip().lower()}'."
            )

    if trusted_key_path:
        if not os.path.isfile(trusted_key_path):
            trust_failure_reason = f"Trusted key file not found: {trusted_key_path}"
        else:
            try:
                with open(trusted_key_path, "r", encoding="utf-8") as tf:
                    trusted_pem = tf.read().strip()
            except OSError as exc:
                trust_failure_reason = f"Trusted key file could not be read: {exc}"
            else:
                expected_fp = hashlib.sha256(trusted_pem.encode("utf-8")).hexdigest().lower()
                if not signer_fingerprint or signer_fingerprint != expected_fp:
                    trust_failure_reason = f"Manifest public key does not match trusted key file '{trusted_key_path}'."

    # Compute whole-file digests, but defer the verdict until raw packet ranges
    # have also been checked so packet-level localization is not lost.
    raw_file_hash_mismatch = False
    actual_file_sha256 = None
    actual_file_sha3_256 = None
    if raw_video_path:
        if not os.path.isfile(raw_video_path):
            return {
                "verdict": "FAIL",
                "failure_type": "VIDEO_FILE_NOT_FOUND",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": f"Raw evidence file does not exist: {raw_video_path}",
            }
        from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

        actual_file_sha256, actual_file_sha3_256 = EvidenceReader().hash_file_dual(raw_video_path)
        actual_file_sha256 = actual_file_sha256.lower()
        actual_file_sha3_256 = actual_file_sha3_256.lower()
        raw_file_hash_mismatch = (
            actual_file_sha256 != recorded_file_sha256
            or bool(recorded_file_sha3_256 and actual_file_sha3_256 != recorded_file_sha3_256)
        )
        if manifest["version"] == "CCTVFORENSIC-v2":
            try:
                observed_size = os.path.getsize(raw_video_path)
            except OSError:
                return _failure("VIDEO_FILE_NOT_FOUND", "Evidence snapshot is unavailable.", signer_fingerprint=signer_fingerprint)
            if observed_size != manifest["verified_snapshot"]["size_bytes"]:
                return _failure("SNAPSHOT_METADATA_INVALID", "Evidence byte size differs from the signed snapshot metadata.", signer_fingerprint=signer_fingerprint)

    # 2. Check Ed25519 Manifest Signature
    if not manifest_sig_hex or not manifest_pub_pem:
        return {
            "verdict": "FAIL",
            "failure_type": "MANIFEST_SIGNATURE_MISSING",
            "first_failing_index": None,
            "file_hash_mismatch": raw_file_hash_mismatch,
            "localization": {"kind": "structural"} if raw_file_hash_mismatch else {"kind": "structural"},
            "all_failures": ([{"failure_type": "FILE_HASH_MISMATCH", "localization": {"kind": "structural"}}] if raw_file_hash_mismatch else []) + [{"failure_type": "MANIFEST_SIGNATURE_INVALID"}],
            "signer_fingerprint": signer_fingerprint,
            "reason": "Manifest signature or public key is missing."
        }
    else:
        signable_dict = {
            k: v for k, v in manifest.items()
            if k not in ("signature_hex", "public_key_pem", "tsa_token")
        }
        signable_bytes = canonical_json_dumps(signable_dict).encode("utf-8")
        is_sig_valid = verify_ed25519_sig(manifest_pub_pem, manifest_sig_hex, signable_bytes)
        if not is_sig_valid:
            return {
                "verdict": "FAIL",
                "failure_type": "MANIFEST_SIGNATURE_INVALID",
                "first_failing_index": None,
                "file_hash_mismatch": raw_file_hash_mismatch,
                "localization": {"kind": "structural"},
                "all_failures": ([{"failure_type": "FILE_HASH_MISMATCH", "localization": {"kind": "structural"}}] if raw_file_hash_mismatch else []) + [{"failure_type": "MANIFEST_SIGNATURE_INVALID"}],
                "signer_fingerprint": signer_fingerprint,
                "reason": "Manifest Ed25519 digital signature is INVALID or forged!"
            }

    # Signed packet ranges bind raw byte offsets, sizes, timestamps and hashes.
    if raw_video_path:
        packet_ranges = manifest.get("packet_ranges")
        if not isinstance(packet_ranges, list) or len(packet_ranges) != total_frames:
            return {
                "verdict": "FAIL",
                "failure_type": "PACKET_RANGES_MISSING" if packet_ranges == [] else "PACKET_RANGES_INVALID",
                "file_hash_mismatch": raw_file_hash_mismatch,
                "first_failing_index": min(len(packet_ranges or []), total_frames),
                "signer_fingerprint": signer_fingerprint,
                "reason": "Signed packet range count does not match the manifest frame count.",
            }
        if len(frames) != len(packet_ranges):
            return {
                "verdict": "FAIL",
                "failure_type": "PACKET_MISMATCH",
                "file_hash_mismatch": raw_file_hash_mismatch,
                "first_failing_index": min(len(frames), len(packet_ranges)),
                "signer_fingerprint": signer_fingerprint,
                "reason": "Bundle frame records do not match the signed packet range count.",
            }
        if any(not isinstance(packet, dict) for packet in packet_ranges):
            return {
                "verdict": "FAIL",
                "failure_type": "PACKET_RANGES_INVALID",
                "file_hash_mismatch": raw_file_hash_mismatch,
                "first_failing_index": 0,
                "signer_fingerprint": signer_fingerprint,
                "reason": "Signed packet range entries must be JSON objects.",
            }
        for index, (frame, packet) in enumerate(zip(frames, packet_ranges)):
            expected_fields = (
                frame.get("frame_index"),
                frame.get("pts"),
                frame.get("packet_offset"),
                frame.get("packet_size"),
                frame.get("packet_hash"),
            )
            signed_fields = (
                packet.get("frame_index"),
                packet.get("pts"),
                packet.get("packet_offset"),
                packet.get("packet_size"),
                packet.get("packet_hash"),
            )
            if expected_fields != signed_fields:
                return {
                    "verdict": "FAIL",
                    "failure_type": "PACKET_MISMATCH",
                    "file_hash_mismatch": raw_file_hash_mismatch,
                    "first_failing_index": index,
                    "first_differing_packet_offset": packet.get("packet_offset"),
                    "signer_fingerprint": signer_fingerprint,
                    "reason": f"Bundle packet metadata differs from signed packet range {index}.",
                }

        raw_packet_result = verify_packet_ranges(
            raw_video_path,
            packet_ranges,
            expected_sha256=recorded_file_sha256,
            expected_sha3_256=recorded_file_sha3_256 or None,
        )
        if not raw_packet_result.get("is_valid"):
            packet_mismatch_count = int(raw_packet_result.get("packet_mismatch_count", 0))
            failure_type = raw_packet_result.get("failure_type", "PACKET_MISMATCH")
            failure = {
                "verdict": "FAIL",
                "failure_type": failure_type,
                "file_hash_mismatch": raw_file_hash_mismatch,
                "file_hash_failure_type": "FILE_HASH_MISMATCH" if raw_file_hash_mismatch else None,
                "first_failing_index": raw_packet_result.get("first_failing_index"),
                "first_differing_packet_offset": raw_packet_result.get("first_differing_packet_offset"),
                "first_missing_byte_offset": raw_packet_result.get("first_missing_byte_offset"),
                "first_unclassified_offset": raw_packet_result.get("first_unclassified_offset"),
                "unclassified_candidate_ranges": raw_packet_result.get("unclassified_candidate_ranges"),
                "packet_mismatch_count": packet_mismatch_count,
                "localization": raw_packet_result.get("localization", {"kind": "structural"}),
                "all_failures": raw_packet_result.get("all_failures", [{"failure_type": failure_type}]),
                "signer_fingerprint": signer_fingerprint,
                "reason": raw_packet_result.get("reason"),
            }
            if trust_failure_reason:
                failure["trust_failure_type"] = "SIGNER_NOT_TRUSTED"
                failure["trust_failure_reason"] = trust_failure_reason
            return failure

        if raw_file_hash_mismatch:
            return {
                "verdict": "FAIL",
                "failure_type": "FILE_HASH_MISMATCH",
                "file_hash_mismatch": True,
                "first_failing_index": None,
                "localization": raw_packet_result.get("localization", {"kind": "structural"}),
                "all_failures": raw_packet_result.get("all_failures", [{"failure_type": "FILE_HASH_MISMATCH"}]),
                "signer_fingerprint": signer_fingerprint,
                "reason": (
                    f"Whole-file hash mismatch despite matching signed packet ranges: "
                    f"SHA-256 {actual_file_sha256} != {recorded_file_sha256}; "
                    f"SHA3-256 {actual_file_sha3_256} != {recorded_file_sha3_256}."
                ),
            }

    if trust_failure_reason:
        return {
            "verdict": "FAIL",
            "failure_type": "SIGNER_NOT_TRUSTED",
            "first_failing_index": None,
            "signer_fingerprint": signer_fingerprint,
            "reason": trust_failure_reason,
        }

    # 3. Verify the timestamp provider and token. A missing trust store is not a pass.
    signable_dict = {
        k: v for k, v in manifest.items()
        if k not in ("signature_hex", "public_key_pem", "tsa_token")
    }
    manifest_hash = hashlib.sha256(canonical_json_dumps(signable_dict).encode("utf-8")).hexdigest()
    tsa_provider_name = manifest.get("timestamp_provider")
    tsa_warning = None
    if tsa_provider_name == "SIMULATED" and tsa_token.get("is_simulated") is True:
        from cctv_forensics.m2_integrity.signer import SimulatedTimeStampProvider

        if not SimulatedTimeStampProvider().verify_timestamp_token(tsa_token, manifest_hash):
            return {
                "verdict": "FAIL",
                "failure_type": "TIMESTAMP_TOKEN_INVALID",
                "timestamp_trust_status": "INVALID",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": "The simulated timestamp signature or imprint is invalid.",
            }
        tsa_warning = (
            "WARNING: Time-stamp token was generated by a SIMULATED provider. "
            "It provides no independent third-party proof of time."
        )
        timestamp_status = "SIMULATED"
    elif tsa_provider_name in {"REAL", "TEST_TSA"} and tsa_token.get("is_simulated") is not True:
        if not tsa_ca_file:
            return {
                "verdict": "TIMESTAMP_UNVERIFIED",
                "failure_type": "TIMESTAMP_UNVERIFIED",
                "timestamp_trust_status": "UNVERIFIED",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": "A trusted TSA CA file was not supplied; the RFC 3161 token is unverified.",
            }
        from cctv_forensics.m2_integrity.signer import RFC3161Client, TSAUnavailable

        try:
            timestamp_result = RFC3161Client().verify_timestamp_token_detailed(
                tsa_token, manifest_hash, tsa_ca_file=tsa_ca_file
            )
        except TSAUnavailable as exc:
            return {
                "verdict": "TIMESTAMP_UNVERIFIED",
                "failure_type": "TIMESTAMP_UNVERIFIED",
                "timestamp_trust_status": "UNVERIFIED",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": str(exc),
            }
        except (OSError, ValueError) as exc:
            return {
                "verdict": "FAIL",
                "failure_type": "TIMESTAMP_TOKEN_INVALID",
                "timestamp_trust_status": "INVALID",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": str(exc),
            }
        if timestamp_result["status"] == "UNTRUSTED":
            return {
                "verdict": "FAIL",
                "failure_type": "TIMESTAMP_UNTRUSTED",
                "timestamp_trust_status": "UNTRUSTED",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": timestamp_result.get("reason", "TSA chain is not trusted."),
            }
        if timestamp_result["status"] != "TRUSTED":
            return {
                "verdict": "FAIL",
                "failure_type": "TIMESTAMP_TOKEN_INVALID",
                "timestamp_trust_status": "INVALID",
                "first_failing_index": None,
                "signer_fingerprint": signer_fingerprint,
                "reason": timestamp_result.get("reason", "RFC 3161 timestamp token validation failed."),
            }
        timestamp_status = "VERIFIED"
        timestamp_trust_status = "TRUSTED"
        if tsa_provider_name == "TEST_TSA":
            return {
                "verdict": "TIMESTAMP_NOT_INDEPENDENT",
                "failure_type": "TIMESTAMP_NOT_INDEPENDENT",
                "first_failing_index": None,
                "signature_verified": True,
                "signer_fingerprint": signer_fingerprint,
                "timestamp_provider": "TEST_TSA",
                "timestamp_status": "TEST_TSA_VERIFIED_LOCALLY",
                "timestamp_trust_status": "TEST_TSA",
                "reason": "The local TEST_TSA token verified cryptographically, but it is not an external trusted timestamp and cannot produce a PASS verdict.",
            }
    else:
        if not tsa_token or not tsa_provider_name:
            missing_type = "TIMESTAMP_MISSING"
            missing_reason = "Manifest has no timestamp provider or token."
        else:
            missing_type = "TIMESTAMP_UNVERIFIED"
            missing_reason = "Manifest timestamp provider label or token type is inconsistent."
        return {
            "verdict": "FAIL",
            "failure_type": missing_type,
            "timestamp_trust_status": "MISSING" if missing_type == "TIMESTAMP_MISSING" else "UNVERIFIED",
            "first_failing_index": None,
            "signer_fingerprint": signer_fingerprint,
            "reason": missing_reason,
        }

    # 4. Genesis anchor
    h_curr = compute_genesis_anchor(case_id, recorded_file_sha256, stream_params_hash)
    recomputed_chain_hashes: List[bytes] = []

    # 5. Frame-by-frame chain verification
    for idx, frame in enumerate(frames):
        frame_idx = frame.get("frame_index")
        pts = frame.get("pts", 0)
        packet_hash = frame.get("packet_hash", "")
        decoded_hash = frame.get("decoded_hash", "")
        recorded_step_chain = frame.get("chain_hash", "").lower()

        # Sequence gap or swap check
        if frame_idx != idx:
            return {
                "verdict": "FAIL",
                "failure_type": "FRAME_SEQUENCE_BROKEN",
                "first_failing_index": idx,
                "signer_fingerprint": signer_fingerprint,
                "reason": f"Frame sequence broken at 0-based position {idx}: expected index {idx}, got {frame_idx}"
            }

        # Step calculation
        h_curr = compute_frame_hash(h_curr, frame_idx, pts, packet_hash, decoded_hash)

        if recorded_step_chain and h_curr.hex().lower() != recorded_step_chain:
            return {
                "verdict": "FAIL",
                "failure_type": "FRAME_TAMPER_DETECTED",
                "first_failing_index": idx,
                "signer_fingerprint": signer_fingerprint,
                "reason": f"Cryptographic chain broken at frame index {idx}! Content or packet altered."
            }

        recomputed_chain_hashes.append(h_curr)

    # 6. Check total frame count (detects truncation)
    if len(frames) != total_frames:
        failing_idx = min(len(frames), total_frames)
        return {
            "verdict": "FAIL",
            "failure_type": "FRAME_COUNT_MISMATCH",
            "first_failing_index": failing_idx,
            "signer_fingerprint": signer_fingerprint,
            "reason": f"Frame count differs from signed manifest! Present: {len(frames)} != Manifest: {total_frames}"
        }

    # 7. Terminal chain root check
    computed_chain_root = h_curr.hex().lower()
    if computed_chain_root != expected_chain_root:
        return {
            "verdict": "FAIL",
            "failure_type": "CHAIN_ROOT_MISMATCH",
            "first_failing_index": None,
            "signer_fingerprint": signer_fingerprint,
            "reason": f"Terminal chain root mismatch: {computed_chain_root} != {expected_chain_root}"
        }

    # 8. Merkle root check
    computed_merkle_root = compute_merkle_root(recomputed_chain_hashes).lower()
    if computed_merkle_root != expected_merkle_root:
        return {
            "verdict": "FAIL",
            "failure_type": "MERKLE_ROOT_MISMATCH",
            "first_failing_index": None,
            "signer_fingerprint": signer_fingerprint,
            "reason": f"Merkle root mismatch: {computed_merkle_root} != {expected_merkle_root}"
        }

    # 9. Audit log check (if provided in bundle)
    if audit_entries:
        audit_ok, fail_seq, audit_msg = verify_audit_log_chain(audit_entries, case_id)
        if not audit_ok:
            return {
                "verdict": "FAIL",
                "failure_type": "AUDIT_CHAIN_BROKEN",
                "first_failing_index": fail_seq,
                "signer_fingerprint": signer_fingerprint,
                "reason": audit_msg
            }

    audit_checkpoint_status = "NOT_SUPPLIED"
    if audit_checkpoints is not None:
        from cctv_forensics.m2_integrity.audit_checkpoint import verify_audit_checkpoints

        checkpoint_result = verify_audit_checkpoints(
            audit_checkpoints, audit_entries, trusted_audit_keys, require_latest=True
        )
        audit_checkpoint_status = checkpoint_result.get("status", "INVALID")
        if not checkpoint_result.get("is_valid"):
            return {
                "verdict": "FAIL",
                "failure_type": checkpoint_result.get("status", "AUDIT_CHECKPOINT_INVALID"),
                "first_failing_index": checkpoint_result.get("seq"),
                "audit_checkpoint_status": audit_checkpoint_status,
                "reason": checkpoint_result.get("reason", "External audit checkpoint verification failed."),
            }

    if not raw_video_path:
        return {
            "verdict": "FAIL",
            "failure_type": "PACKET_BYTES_UNVERIFIED",
            "first_failing_index": None,
            "signer_fingerprint": signer_fingerprint,
            "reason": "No raw video was supplied, so signed packet byte ranges could not be verified.",
        }

    if not trust_anchor_supplied:
        return {
            "verdict": "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED",
            "failure_type": "SIGNER_UNVERIFIED",
            "first_failing_index": None,
            "total_frames_verified": len(frames),
            "chain_root": computed_chain_root,
            "merkle_root": computed_merkle_root,
            "signature_verified": True,
            "signer_fingerprint": signer_fingerprint,
            "tsa_warning": tsa_warning,
            "timestamp_provider": tsa_provider_name,
            "timestamp_status": timestamp_status,
            "timestamp_trust_status": "SIMULATED" if timestamp_status == "SIMULATED" else timestamp_trust_status,
            "audit_status": audit_status,
            "audit_checkpoint_status": audit_checkpoint_status,
            "reason": "Integrity checks and self-signature passed, but no external signer trust anchor was supplied."
        }

    if tsa_warning:
        return {
            "verdict": "TIMESTAMP_NOT_INDEPENDENT",
            "failure_type": "TIMESTAMP_NOT_INDEPENDENT",
            "first_failing_index": None,
            "total_frames_verified": len(frames),
            "chain_root": computed_chain_root,
            "merkle_root": computed_merkle_root,
            "signature_verified": True,
            "signer_fingerprint": signer_fingerprint,
            "timestamp_provider": tsa_provider_name,
            "timestamp_status": timestamp_status,
            "timestamp_trust_status": "SIMULATED" if timestamp_status == "SIMULATED" else "TEST_TSA",
            "audit_status": audit_status,
            "audit_checkpoint_status": audit_checkpoint_status,
            "reason": "Integrity is consistent, but this timestamp is not independent trusted time.",
        }

    return {
        "verdict": "PASS",
        "first_failing_index": None,
        "total_frames_verified": len(frames),
        "chain_root": computed_chain_root,
        "merkle_root": computed_merkle_root,
        "signature_verified": bool(manifest_sig_hex),
        "signer_fingerprint": signer_fingerprint,
        "tsa_warning": tsa_warning,
        "timestamp_provider": tsa_provider_name,
        "timestamp_status": timestamp_status,
        "timestamp_trust_status": "SIMULATED" if timestamp_status == "SIMULATED" else timestamp_trust_status,
        "audit_status": audit_status,
        "audit_checkpoint_status": audit_checkpoint_status,
        "timestamp_warning": tsa_warning,
        "message": "All frames, chain integrity, Merkle root, and Ed25519 signature verified successfully."
    }


def main():
    parser = argparse.ArgumentParser(description="Forensic CCTV Offline Verifier")
    parser.add_argument("--bundle", required=True, help="Path to verification bundle JSON")
    parser.add_argument("--video", required=False, help="Path to raw evidence video file (optional)")
    parser.add_argument("--trusted-key", required=False, help="Path to trusted signer public key file (PEM)")
    parser.add_argument("--trusted-fingerprint", required=False, help="Expected SHA-256 fingerprint of the signer public key (hex)")
    parser.add_argument("--tsa-ca", required=False, help="PEM CA trust store for RFC 3161 timestamp validation")
    parser.add_argument("--audit-checkpoints", required=False, help="External checkpoint history JSON obtained from the independent anchor")
    parser.add_argument("--audit-trust", required=False, help="External JSON trust map of checkpoint key IDs to trusted public PEMs")
    parser.add_argument("--json", action="store_true", help="Emit one machine-readable JSON result")
    try:
        args = parser.parse_args()
    except SystemExit as exc:
        return 0 if exc.code == 0 else 64
    try:
        bundle_data = _load_bundle_file(args.bundle)
        if bool(args.audit_checkpoints) != bool(args.audit_trust):
            result = _failure("AUDIT_CHECKPOINT_TRUST_MISSING", "Both external audit checkpoint history and its trusted key map are required.")
        else:
            checkpoints = _load_bundle_file(args.audit_checkpoints) if args.audit_checkpoints else None
            trusted_audit_keys = None
            if args.audit_trust:
                from cctv_forensics.m2_integrity.audit_checkpoint import load_trusted_checkpoint_keys
                trusted_audit_keys = load_trusted_checkpoint_keys(args.audit_trust)
            result = verify_bundle(
                bundle_data,
                raw_video_path=args.video,
                trusted_key_path=args.trusted_key,
                trusted_fingerprint=args.trusted_fingerprint,
                tsa_ca_file=args.tsa_ca,
                audit_checkpoints=checkpoints,
                trusted_audit_keys=trusted_audit_keys,
            )
    except Exception:
        result = _failure("BUNDLE_READ_FAILED", "Package could not be safely read or parsed.")
        result["exit_class"] = "USAGE_OR_IO"

    safe_result = _safe_cli_result(result)
    if args.json:
        print(json.dumps(safe_result, separators=(",", ":"), sort_keys=True))
    else:
        print("\n" + "=" * 60)
        print("        FORENSIC EVIDENCE VERIFICATION REPORT        ")
        print("=" * 60)
        print(f"VERDICT:               {safe_result['verdict']}")
        if safe_result["verdict"] == "PASS":
            print(f"Total Frames Verified: {safe_result.get('total_frames_verified')}")
            print(f"Signature Verified:    {safe_result.get('signature_verified')}")
            print(f"Timestamp Status:      {safe_result.get('timestamp_status', 'UNVERIFIED')}")
            print(f"Timestamp Trust:       {safe_result.get('timestamp_trust_status', 'UNVERIFIED')}")
            print(f"Audit Status:          {safe_result.get('audit_status', 'NOT_INCLUDED')}")
            print(f"External Checkpoint:   {safe_result.get('audit_checkpoint_status', 'NOT_SUPPLIED')}")
            print(f"Status:                {safe_result.get('message', 'Verification passed.')}")
        else:
            print(f"Failure Type:          {safe_result.get('failure_type')}")
            print(f"Reason:                {safe_result.get('reason')}")
        print("=" * 60 + "\n")
    if safe_result.get("verdict") == "PASS":
        return 0
    if safe_result.get("verdict") in {
        "INTEGRITY_CONSISTENT_SIGNER_UNVERIFIED", "TIMESTAMP_UNVERIFIED",
        "TIMESTAMP_NOT_INDEPENDENT",
    }:
        return 10
    if safe_result.get("exit_class") == "USAGE_OR_IO" or safe_result.get("failure_type") in {"BUNDLE_READ_FAILED", "VIDEO_FILE_NOT_FOUND", "VIDEO_PATH_INVALID"}:
        return 64
    return 20


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError("Non-standard JSON numeric constant")


def _load_bundle_file(bundle_path: str) -> Dict[str, Any]:
    path = os.fspath(bundle_path)
    before = os.lstat(path)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError("Package path must be a regular non-symlink file")
    if before.st_size > MAX_BUNDLE_JSON_BYTES:
        raise ValueError("Package exceeds configured input limit")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("Package path changed while it was being opened")
        if opened.st_size > MAX_BUNDLE_JSON_BYTES:
            raise ValueError("Package exceeds configured input limit")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BUNDLE_JSON_BYTES + 1)
        if len(raw) > MAX_BUNDLE_JSON_BYTES:
            raise ValueError("Package exceeds configured input limit")
    finally:
        os.close(fd)
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_json_constant,
    )


def _read_regular_nofollow(path: str, max_bytes: int) -> bytes:
    source = os.fspath(path)
    before = os.lstat(source)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
        raise ValueError("Unsafe trust file")
    fd = os.open(source, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("Trust file changed while opening")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("Trust file exceeds limit")
        return data
    finally:
        os.close(fd)


def _safe_cli_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Remove path-bearing diagnostics; retain stable fields useful to tools."""
    safe = {key: value for key, value in result.items() if key not in {
        "reason", "trust_failure_reason", "actual_file_sha256", "actual_file_sha3_256",
        "expected_packet_hash", "actual_packet_hash", "signer_fingerprint",
    }}
    if result.get("verdict") != "PASS":
        failure_type = result.get("failure_type", "VERIFICATION_FAILED")
        safe["reason"] = {
            "BUNDLE_READ_FAILED": "Package could not be safely read or parsed.",
            "VIDEO_FILE_NOT_FOUND": "Evidence file could not be safely opened.",
            "VIDEO_SNAPSHOT_INVALID": "Evidence snapshot could not be safely created or verified.",
            "TIMESTAMP_UNVERIFIED": "Timestamp could not be verified against the supplied trust configuration.",
            "SIGNER_TRUST_ANCHOR_INVALID": "Signer trust anchor is invalid or unavailable.",
        }.get(failure_type, "Verification failed; see failure_type and location fields.")
    return safe


if __name__ == "__main__":
    raise SystemExit(main())
