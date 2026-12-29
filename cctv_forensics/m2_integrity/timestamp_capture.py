"""Versioned, signed evidence sidecars for RFC 3161 acquisitions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from cctv_forensics.shared.canonical_json import canonical_json_bytes, canonical_json_dumps
from cctv_forensics.shared.crypto import load_public_key_pem, verify_signature_ed25519
from cctv_forensics.m2_integrity.safe_capture_fs import read_file_bytes_no_follow


_EVIDENCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
CAPTURE_SCHEMA = "PS09-RFC3161-CAPTURE-v1"


def sha256_file(artifact_path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(artifact_path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class TimestampCaptureWriter:
    """Write a unique capture directory and signed sidecar without overwrites."""

    def __init__(self, root: str | Path, evidence_id: str):
        if not isinstance(evidence_id, str) or not _EVIDENCE_ID_RE.fullmatch(evidence_id):
            raise ValueError("Evidence ID is not safe for a timestamp capture path.")
        self.root = Path(root).expanduser().absolute()
        if self.root.exists() and self.root.is_symlink():
            raise ValueError("Timestamp capture root must not be a symlink.")
        self.evidence_id = evidence_id
        self.capture_id = uuid.uuid4().hex
        self.directory = self.root / evidence_id / self.capture_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.artifacts: Dict[str, Dict[str, Any]] = {}

    def write_artifact(self, relative_name: str, content: bytes) -> Path:
        relative = Path(relative_name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Timestamp artifact name must be a safe relative path.")
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        # The fresh per-capture directory plus xb prevents overwriting any file.
        with open(path, "xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        self.artifacts[relative.as_posix()] = {
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        return path

    def manifest_locator(self) -> Dict[str, str]:
        """Return the stable, signed location of this capture sidecar."""
        manifest_path = self.directory / "capture_manifest.json"
        return {
            "schema": CAPTURE_SCHEMA,
            "capture_id": self.capture_id,
            "relative_path": str(manifest_path.relative_to(self.root)).replace("\\", "/"),
        }

    def finalize(self, payload: Dict[str, Any], signer) -> Dict[str, Any]:
        signed_payload = {
            "schema": CAPTURE_SCHEMA,
            "capture_id": self.capture_id,
            "evidence_id": self.evidence_id,
            "artifacts": dict(sorted(self.artifacts.items())),
            **payload,
        }
        signature = signer.sign_manifest(canonical_json_bytes(signed_payload))
        envelope = {
            "payload": signed_payload,
            "signature_hex": signature,
            "public_key_pem": signer.public_key_pem,
        }
        manifest_path = self.write_artifact(
            "capture_manifest.json",
            canonical_json_bytes(envelope),
        )
        return {
            "schema": CAPTURE_SCHEMA,
            "capture_id": self.capture_id,
            "evidence_id": self.evidence_id,
            "relative_path": str(manifest_path.relative_to(self.root)),
            "manifest_sha256": sha256_file(manifest_path),
            "status": payload.get("status", "INVALID_CAPTURE"),
        }



def _validate_unredirected_capture_path(candidate: Path, root: Path) -> None:
    """Reject path escapes, symlinks, junctions and reparse-point redirection."""
    import os
    import stat

    candidate = Path(candidate).expanduser().absolute()
    root = Path(root).expanduser().absolute()

    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Capture path is outside the authorized root.") from exc

    for component in (root, *(root / Path(*relative.parts[:i])
                              for i in range(1, len(relative.parts) + 1))):
        try:
            metadata = component.lstat()
        except OSError as exc:
            raise ValueError("Capture path component is missing or unsafe.") from exc

        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError("Capture path contains a symlink redirection.")

        if getattr(metadata, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
        ):
            raise ValueError("Capture path contains a reparse-point redirection.")

        if hasattr(component, "is_junction") and component.is_junction():
            raise ValueError("Capture path contains a junction redirection.")

    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
        resolved_candidate.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("Resolved capture path escapes or is unsafe.") from exc

def verify_timestamp_capture(
    capture_manifest_path: str | Path,
    trusted_public_key_pem: str,
    signed_evidence_manifest: Optional[Dict[str, Any]] = None,
    *,
    capture_root: Optional[str | Path] = None,
    tsa_ca_file: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Verify capture bytes, signer/bundle binding, and RFC 3161 trust independently."""
    path = Path(capture_manifest_path)
    if capture_root is None:
        return {
            "is_valid": False,
            "reason": "Explicit trusted capture_root is required.",
        }

    try:
        _validate_unredirected_capture_path(path, Path(capture_root))
    except (ValueError, OSError, RuntimeError) as exc:
        return {
            "is_valid": False,
            "reason": f"Unsafe or redirected capture path: {exc}",
        }
    try:
        envelope_bytes = read_file_bytes_no_follow(
            path, root=capture_root, max_bytes=2 * 1024 * 1024
        )
        envelope = json.loads(envelope_bytes.decode("utf-8"))
        if not isinstance(envelope, dict) or set(envelope) != {"payload", "signature_hex", "public_key_pem"}:
            raise ValueError("Capture manifest envelope fields are invalid.")
        payload = envelope["payload"]
        if not isinstance(payload, dict) or payload.get("schema") != CAPTURE_SCHEMA:
            raise ValueError("Capture manifest schema is unsupported.")
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise ValueError("Capture artifact inventory is missing.")
        artifact_bytes: Dict[str, bytes] = {}
        for name, metadata in artifacts.items():
            relative = Path(name)
            if (not isinstance(name, str) or relative.is_absolute() or ".." in relative.parts
                    or not relative.parts or not isinstance(metadata, dict)
                    or set(metadata) != {"size_bytes", "sha256"}):
                raise ValueError("Capture artifact inventory is malformed.")
            artifact_path = path.parent / relative
            _validate_unredirected_capture_path(artifact_path, Path(capture_root))
            content = read_file_bytes_no_follow(
                artifact_path, root=capture_root, max_bytes=64 * 1024 * 1024
            )
            expected_size = metadata.get("size_bytes")
            expected_sha256 = metadata.get("sha256")
            if (not isinstance(expected_size, int) or isinstance(expected_size, bool)
                    or expected_size < 0 or not isinstance(expected_sha256, str)
                    or len(content) != expected_size
                    or hashlib.sha256(content).hexdigest() != expected_sha256):
                return {"is_valid": False, "reason": "A captured artifact failed size or SHA-256 verification."}
            # Retain only the validated bytes. Later parsers/OpenSSL consume these
            # values and never reopen an artifact pathname.
            if name in {"response.tsr", "request.tsq", "token.der", "certificates/trust-anchor.pem"}:
                artifact_bytes[name] = content
        trusted = trusted_public_key_pem.strip()
        if envelope["public_key_pem"].strip() != trusted:
            return {"is_valid": False, "reason": "Capture signer does not match the supplied trust key."}
        public_key = load_public_key_pem(trusted.encode("utf-8"))
        if not verify_signature_ed25519(
            public_key,
            envelope["signature_hex"],
            canonical_json_bytes(payload),
        ):
            return {"is_valid": False, "reason": "Capture sidecar signature is invalid."}
        if signed_evidence_manifest is not None:
            binding = payload.get("binding")
            if not isinstance(binding, dict):
                return {"is_valid": False, "reason": "Capture sidecar has no valid evidence-manifest binding."}
            signable = {
                key: value for key, value in signed_evidence_manifest.items()
                if key not in ("signature_hex", "public_key_pem", "tsa_token")
            }
            manifest_digest = hashlib.sha256(canonical_json_bytes(signable)).hexdigest()
            manifest_signature_digest = hashlib.sha256(
                str(signed_evidence_manifest.get("signature_hex", "")).encode("ascii")
            ).hexdigest()
            if (binding.get("manifest_sha256") != manifest_digest
                    or binding.get("manifest_signature_sha256") != manifest_signature_digest
                    or payload.get("evidence_id") != signed_evidence_manifest.get("evidence_id")):
                return {"is_valid": False, "reason": "Capture sidecar is not bound to the supplied evidence manifest."}
            from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
            if not EvidenceManifestManager.verify_manifest_signature(
                signed_evidence_manifest, trusted
            ):
                return {"is_valid": False, "reason": "Bound evidence manifest signature is invalid."}

            manifest = signed_evidence_manifest
            locator = manifest.get("verified_snapshot", {}).get("timestamp_capture")
            if not isinstance(locator, dict):
                return {"is_valid": False, "reason": "New captured manifest has no signed capture locator."}
            if (locator.get("schema") != CAPTURE_SCHEMA
                    or locator.get("capture_id") != payload.get("capture_id")
                    or locator.get("relative_path") != payload.get("evidence_id") + "/" + payload.get("capture_id") + "/capture_manifest.json"):
                return {"is_valid": False, "reason": "Capture locator does not match the signed sidecar identity."}
            if capture_root is not None:
                try:
                    actual_relative = os.path.relpath(path, Path(capture_root).expanduser().absolute()).replace("\\", "/")
                    if actual_relative != locator["relative_path"]:
                        return {"is_valid": False, "reason": f"Capture sidecar path differs from the signed locator ({actual_relative!r} != {locator['relative_path']!r})."}
                except (OSError, KeyError, TypeError) as exc:
                    return {"is_valid": False, "reason": f"Signed capture locator cannot be resolved safely ({type(exc).__name__})."}

            token = manifest.get("tsa_token")
            if not isinstance(token, dict) or not isinstance(tsa_ca_file, (str, Path)):
                return {"is_valid": False, "reason": "Captured RFC 3161 token or explicit TSA trust anchor is missing."}
            try:
                import base64
                from pyasn1.codec.der import decoder, encoder
                from pyasn1_modules import rfc3161
                from cctv_forensics.m2_integrity.signer import RFC3161Client
                from cctv_forensics.shared.canonical_json import canonical_json_dumps

                raw_response = artifact_bytes["response.tsr"]
                request_der = artifact_bytes["request.tsq"]
                token_der = artifact_bytes["token.der"]
                response, remainder = decoder.decode(raw_response, asn1Spec=rfc3161.TimeStampResp())
                if remainder or int(response["status"]["status"]) not in (0, 1) or not response["timeStampToken"].hasValue():
                    return {"is_valid": False, "reason": "Captured raw TSA response is not a granted RFC 3161 response."}
                response_token_der = encoder.encode(response["timeStampToken"])
                manifest_token_der = base64.b64decode(token.get("token_der_b64", ""), validate=True)
                if token_der != response_token_der or token_der != manifest_token_der:
                    return {"is_valid": False, "reason": "Captured CMS token differs from raw response or signed manifest token."}

                signed_fields = {
                    key: value for key, value in manifest.items()
                    if key not in ("signature_hex", "public_key_pem", "tsa_token")
                }
                expected_imprint = hashlib.sha256(canonical_json_dumps(signed_fields).encode("utf-8")).hexdigest()
                request, remainder = decoder.decode(request_der, asn1Spec=rfc3161.TimeStampReq())
                request_algorithm = str(request["messageImprint"]["hashAlgorithm"]["algorithm"])
                if (remainder or request_algorithm != "2.16.840.1.101.3.4.2.1"
                        or bytes(request["messageImprint"]["hashedMessage"]).hex() != expected_imprint):
                    return {"is_valid": False, "reason": "Captured timestamp request does not bind to the signed manifest digest."}

                trust_anchor_bytes = artifact_bytes["certificates/trust-anchor.pem"]
                trust_anchor = payload.get("trust_anchor")
                if (not isinstance(trust_anchor, dict)
                        or hashlib.sha256(trust_anchor_bytes).hexdigest() != trust_anchor.get("sha256")
                        or len(trust_anchor_bytes) != trust_anchor.get("size_bytes")):
                    return {"is_valid": False, "reason": "Captured trust-anchor artifact does not match its signed identity."}
                configured_ca_path = Path(tsa_ca_file)
                configured_ca_root = Path(configured_ca_path.anchor)
                configured_ca = read_file_bytes_no_follow(
                    configured_ca_path,
                    root=configured_ca_root,
                    max_bytes=8 * 1024 * 1024,
                )
                if hashlib.sha256(configured_ca).hexdigest() != trust_anchor.get("sha256"):
                    return {"is_valid": False, "reason": "Captured trust anchor differs from the verifier's explicit trust anchor."}

                token_value = dict(token)
                verification = RFC3161Client().verify_timestamp_token_detailed(
                    token_value, expected_imprint, tsa_ca_bytes=trust_anchor_bytes
                )
                expected_provider = manifest.get("timestamp_provider")
                expected_status = "TEST_TSA_ONLY" if expected_provider == "TEST_TSA" else "TRUSTED"
                expected_token_provider = {
                    "TEST_TSA": "TEST_TSA",
                    "REAL": "RFC3161_QUALIFIED_TSA",
                }.get(expected_provider)
                if (expected_token_provider is None
                        or verification.get("status") != "TRUSTED"
                        or payload.get("status") != expected_status
                        or payload.get("provider") != expected_token_provider
                        or token.get("provider_type") != expected_token_provider):
                    return {"is_valid": False, "reason": "Captured timestamp trust result or provider classification is invalid."}
            except Exception:
                return {"is_valid": False, "reason": "Captured RFC 3161 artifacts could not be independently verified."}
            return {"is_valid": True, "payload": payload, "timestamp_status": payload.get("status")}
        return {"is_valid": True, "payload": payload, "timestamp_status": payload.get("status")}
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {"is_valid": False, "reason": "Capture sidecar could not be safely read or verified."}

