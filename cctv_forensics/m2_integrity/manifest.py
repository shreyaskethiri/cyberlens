"""
M2: Evidence Manifest creation, signing and verification.
"""

import hashlib
from typing import Dict, Any, Optional
from cctv_forensics.shared.canonical_json import canonical_json_dumps, canonical_json_bytes, canonical_json_sha256
from cctv_forensics.shared.crypto import verify_signature_ed25519, load_public_key_pem
from cctv_forensics.m2_integrity.signer import (
    ForensicSigner,
    RFC3161Client,
    SimulatedTimeStampProvider,
)


class EvidenceManifestManager:
    @staticmethod
    def create_manifest_dict(
        evidence_id: str,
        case_id: str,
        file_sha256: str,
        file_sha3_256: str,
        stream_params_hash: str,
        chain_root: str,
        merkle_root: str,
        total_frames: int,
        pinned_decoder: str,
        retention_policy: Optional[Dict[str, Any]] = None,
        packet_ranges: Optional[list[Dict[str, Any]]] = None,
        verified_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create standard manifest dictionary (unsigned)."""
        policy = retention_policy or {
            "retention_days": None,
            "retention_until_iso": None,
            "mode": "UNVERIFIED",
            "backend": "UNVERIFIED",
        }
        return {
            "version": "CCTVFORENSIC-v2" if verified_snapshot is not None else "CCTVFORENSIC-v1",
            "evidence_id": evidence_id,
            "case_id": case_id,
            "file_sha256": file_sha256,
            "file_sha3_256": file_sha3_256,
            "stream_params_hash": stream_params_hash,
            "chain_root": chain_root,
            "merkle_root": merkle_root,
            "total_frames": total_frames,
            "pinned_decoder": pinned_decoder,
            "retention_policy": policy,
            "packet_ranges": packet_ranges or [],
            **({"verified_snapshot": verified_snapshot} if verified_snapshot is not None else {}),
        }

    @staticmethod
    def sign_manifest(manifest_dict: Dict[str, Any], signer: ForensicSigner) -> Dict[str, Any]:
        """Sign manifest dictionary and attach Ed25519 signature + TSA token."""
        signed, _capture_reference = EvidenceManifestManager._sign_manifest(
            manifest_dict, signer, capture=False
        )
        return signed

    @staticmethod
    def sign_manifest_with_capture(
        manifest_dict: Dict[str, Any], signer: ForensicSigner
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Sign a manifest while preserving the RFC 3161 exchange sidecar."""
        if not signer.require_timestamp_capture:
            raise ValueError("Timestamp capture is required for this signing operation.")
        signed, reference = EvidenceManifestManager._sign_manifest(
            manifest_dict, signer, capture=True
        )
        if reference is None:
            raise ValueError("Required timestamp capture did not produce a sidecar reference.")
        return signed, reference

    @staticmethod
    def _sign_manifest(
        manifest_dict: Dict[str, Any], signer: ForensicSigner, *, capture: bool
    ) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        if signer.require_timestamp_capture and not capture:
            raise ValueError(
                "Configured RFC 3161 signing requires a durable capture; use sign_manifest_with_capture()."
            )
        signer_fingerprint = hashlib.sha256(signer.public_key_pem.strip().encode("utf-8")).hexdigest().lower()
        if isinstance(signer.tsa_provider, SimulatedTimeStampProvider):
            ts_provider_label = "SIMULATED"
        elif isinstance(signer.tsa_provider, RFC3161Client):
            ts_provider_label = (
                "TEST_TSA"
                if getattr(signer.tsa_provider, "PROVIDER_TYPE", None) == "TEST_TSA"
                else "REAL"
            )
        else:
            raise ValueError("Unsupported timestamp provider; manifest labels require SIMULATED, TEST_TSA or RFC3161")

        # Clean copy for signing (exclude signatures themselves)
        signable_dict = {
            k: v for k, v in manifest_dict.items()
            if k not in ("signature_hex", "public_key_pem", "tsa_token")
        }
        signable_dict["signer_fingerprint_sha256"] = signer_fingerprint
        signable_dict["timestamp_provider"] = ts_provider_label

        capture_writer = None
        if capture:
            provider = signer.tsa_provider
            if not isinstance(provider, RFC3161Client):
                raise ValueError("Durable RFC 3161 capture is supported only for RFC3161Client providers.")
            if signer.timestamp_capture_dir is None or signer.tsa_ca_file is None:
                raise ValueError("Timestamp capture directory and trust anchor are required.")
            snapshot = signable_dict.get("verified_snapshot")
            if not isinstance(snapshot, dict):
                raise ValueError("New captured evidence requires signed verified_snapshot metadata.")
            from cctv_forensics.m2_integrity.timestamp_capture import TimestampCaptureWriter
            capture_writer = TimestampCaptureWriter(
                signer.timestamp_capture_dir, str(signable_dict["evidence_id"])
            )
            signable_dict["verified_snapshot"] = {
                **snapshot,
                "timestamp_capture": capture_writer.manifest_locator(),
            }

        raw_bytes = canonical_json_bytes(signable_dict)
        manifest_hash = canonical_json_sha256(signable_dict)
        
        signature_hex = signer.sign_manifest(raw_bytes)
        capture_reference = None
        if capture:
            provider = signer.tsa_provider
            partial_manifest = dict(signable_dict)
            partial_manifest["signature_hex"] = signature_hex
            partial_manifest["public_key_pem"] = signer.public_key_pem
            tsa_token, capture_reference = provider.generate_timestamp_token_with_capture(
                manifest_hash,
                capture_root=signer.timestamp_capture_dir,
                evidence_id=str(signable_dict["evidence_id"]),
                signed_manifest=partial_manifest,
                signer=signer,
                tsa_ca_file=signer.tsa_ca_file,
                capture_writer=capture_writer,
            )
        else:
            tsa_token = signer.generate_tsa_token(manifest_hash)

        result = dict(signable_dict)
        result["signature_hex"] = signature_hex
        result["public_key_pem"] = signer.public_key_pem
        result["tsa_token"] = tsa_token
        return result, capture_reference

    @staticmethod
    def verify_manifest_signature(
        signed_manifest: Dict[str, Any], trusted_public_key_pem: str
    ) -> bool:
        """Verify a signature only with a key supplied by the platform trust registry."""
        if "signature_hex" not in signed_manifest or "public_key_pem" not in signed_manifest:
            return False

        signature_hex = signed_manifest["signature_hex"]
        manifest_public_key_pem = signed_manifest["public_key_pem"].strip()
        trusted_public_key_pem = trusted_public_key_pem.strip()
        manifest_fingerprint = hashlib.sha256(manifest_public_key_pem.encode("utf-8")).hexdigest().lower()
        trusted_fingerprint = hashlib.sha256(trusted_public_key_pem.encode("utf-8")).hexdigest().lower()
        if manifest_fingerprint != trusted_fingerprint:
            return False

        signable_dict = {
            k: v for k, v in signed_manifest.items()
            if k not in ("signature_hex", "public_key_pem", "tsa_token")
        }
        raw_bytes = canonical_json_bytes(signable_dict)

        try:
            pub_key = load_public_key_pem(trusted_public_key_pem.encode("utf-8"))
            return verify_signature_ed25519(pub_key, signature_hex, raw_bytes)
        except Exception:
            return False

