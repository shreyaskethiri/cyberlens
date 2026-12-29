"""
M2: Digital Signer & RFC 3161 Timestamp Provider.
Provides:
- Ed25519 digital signing for manifests, recipes, and audit checkpoints
- ITimeStampProvider interface
- SimulatedTimeStampProvider (clearly labeled: SIMULATED in code, manifest, and output)
- RFC3161Client: Real RFC 3161 client supporting external/on-prem Time-Stamp Authorities
"""

import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
from cryptography.hazmat.primitives.asymmetric import ed25519
from cctv_forensics.shared.crypto import (
    generate_ed25519_keypair,
    export_private_key_pem,
    export_public_key_pem,
    sign_data_ed25519,
    verify_signature_ed25519
)
from cctv_forensics.shared.canonical_json import canonical_json_dumps


class TSAUnavailable(RuntimeError):
    """The configured timestamp authority or required verifier is unavailable."""


class TSAUntrusted(RuntimeError):
    """A timestamp token's CMS trust chain did not reach the supplied trust anchor."""


class TimestampCaptureError(TSAUnavailable):
    """An RFC 3161 acquisition was preserved but did not verify as acceptable."""

    def __init__(self, message: str, capture_reference: Dict[str, Any], status: str):
        super().__init__(message)
        self.capture_reference = capture_reference
        self.status = status


class ITimeStampProvider(ABC):
    @abstractmethod
    def generate_timestamp_token(self, data_hash_hex: str) -> Dict[str, Any]:
        """Generate time-stamp token for given cryptographic digest."""
        pass

    @abstractmethod
    def verify_timestamp_token(self, token_data: Dict[str, Any], expected_hash_hex: str) -> bool:
        """Verify time-stamp token against expected cryptographic digest."""
        pass


class SimulatedTimeStampProvider(ITimeStampProvider):
    """
    SIMULATED RFC 3161 TIMESTAMP PROVIDER.
    Used for local, offline, and unit testing environments.
    Explicitly labeled SIMULATED to prevent misrepresentation as a licensed external TSA.
    """
    PROVIDER_TYPE = "SIMULATED_RFC3161_LOCAL_TOKEN"

    def __init__(self, priv_key: Optional[ed25519.Ed25519PrivateKey] = None, pub_key_pem: Optional[str] = None):
        if priv_key is None or pub_key_pem is None:
            k_priv, k_pub = generate_ed25519_keypair()
            self.priv_key = k_priv
            self.pub_key_pem = export_public_key_pem(k_pub).decode("utf-8")
        else:
            self.priv_key = priv_key
            self.pub_key_pem = pub_key_pem

    def generate_timestamp_token(self, data_hash_hex: str) -> Dict[str, Any]:
        now_utc = datetime.now(timezone.utc).isoformat()
        tsa_payload = {
            "token_type": "SIMULATED",
            "provider_type": self.PROVIDER_TYPE,
            "version": 1,
            "policy": "1.3.6.1.4.1.forensic.simulated.tsa",
            "imprint_algorithm": "sha256",
            "imprint_hash": data_hash_hex.lower(),
            "gen_time_utc": now_utc,
            "nonce": int(time.time() * 1000),
            "disclaimer": "SIMULATED TIMESTAMP - NOT FOR EXTERNAL COURT PRESENTATION"
        }
        token_bytes = canonical_json_dumps(tsa_payload).encode("utf-8")
        token_sig = sign_data_ed25519(self.priv_key, token_bytes)
        return {
            "is_simulated": True,
            "tsa_payload": tsa_payload,
            "tsa_signature_hex": token_sig,
            "tsa_public_key_pem": self.pub_key_pem
        }

    def verify_timestamp_token(self, token_data: Dict[str, Any], expected_hash_hex: str) -> bool:
        payload = token_data.get("tsa_payload", {})
        imprint_hash = payload.get("imprint_hash", "").lower()
        if imprint_hash != expected_hash_hex.lower():
            return False

        sig_hex = token_data.get("tsa_signature_hex", "")
        pub_pem = token_data.get("tsa_public_key_pem", "")
        if not sig_hex or not pub_pem:
            return False

        # Verify signature
        from cctv_forensics.shared.crypto import load_public_key_pem
        try:
            pub_key = load_public_key_pem(pub_pem.encode("utf-8"))
            token_bytes = canonical_json_dumps(payload).encode("utf-8")
            return verify_signature_ed25519(pub_key, sig_hex, token_bytes)
        except Exception:
            return False


class RFC3161Client(ITimeStampProvider):
    """
    Real RFC 3161 Time-Stamp Authority Client & Verifier.
    Communicates with external or on-prem RFC 3161 compliant TSA servers.
    Verifies CMS SignedData, X.509 certificate chains, TSTInfo message imprint, and ExtendedKeyUsage.
    """
    PROVIDER_TYPE = "RFC3161_QUALIFIED_TSA"

    def __init__(self, tsa_url: Optional[str] = None):
        self.tsa_url = tsa_url or os.getenv("TSA_SERVER_URL", "http://timestamp.digicert.com")

    @staticmethod
    def supported_openssl_executable() -> str:
        """Resolve and verify the supported OpenSSL 3.5 LTS executable.

        OPENSSL_BIN may name an administrator-selected executable. Invocation
        always uses an argv list (never a shell) and a short version-probe timeout.
        """
        configured = os.getenv("OPENSSL_BIN")
        executable = configured or shutil.which("openssl")
        if not executable:
            raise TSAUnavailable(
                "TSAUnavailable: OpenSSL 3.5.x LTS is required; install/provision it "
                "and set OPENSSL_BIN or add it to PATH."
            )
        path = Path(executable)
        if not path.is_file():
            raise TSAUnavailable(f"TSAUnavailable: configured OpenSSL executable does not exist: {path}")
        try:
            result = subprocess.run(
                [str(path), "version"], capture_output=True, text=True,
                timeout=5, check=False, shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TSAUnavailable(f"TSAUnavailable: OpenSSL version check failed: {exc}") from exc
        version_text = (result.stdout or result.stderr or "").strip()
        match = re.match(r"OpenSSL\s+(\d+)\.(\d+)\.(\d+)(?:\s|$)", version_text)
        if result.returncode != 0 or not match:
            raise TSAUnavailable(
                f"TSAUnavailable: expected OpenSSL 3.5.x LTS; version probe returned {version_text!r}"
            )
        version = tuple(int(part) for part in match.groups())
        if version[:2] != (3, 5):
            raise TSAUnavailable(
                f"TSAUnavailable: OpenSSL 3.5.x LTS is the supported series; found {version_text!r}"
            )
        return str(path.resolve())

    @staticmethod
    def _decode_tst_info(token_der: bytes):
        from pyasn1.codec.der import decoder
        from pyasn1_modules import rfc3161, rfc5652

        content_info, rest = decoder.decode(token_der, asn1Spec=rfc5652.ContentInfo())
        if rest or str(content_info["contentType"]) != "1.2.840.113549.1.7.2":
            raise ValueError("RFC 3161 token is not a DER CMS SignedData ContentInfo")
        signed_data, rest = decoder.decode(
            content_info["content"].asOctets(), asn1Spec=rfc5652.SignedData()
        )
        if rest:
            raise ValueError("CMS SignedData contains trailing data")
        encap = signed_data["encapContentInfo"]
        if str(encap["eContentType"]) != "1.2.840.113549.1.9.16.1.4":
            raise ValueError("CMS content type is not id-ct-TSTInfo")
        if not encap["eContent"].hasValue():
            raise ValueError("RFC 3161 CMS content is detached")
        tst_der = bytes(encap["eContent"].asOctets())
        tst_info, rest = decoder.decode(tst_der, asn1Spec=rfc3161.TSTInfo())
        if rest:
            raise ValueError("TSTInfo contains trailing data")
        return tst_info, tst_der

    @staticmethod
    def _parse_gen_time(generalized_time: str) -> datetime:
        import re

        match = re.fullmatch(r"(\d{14})(?:\.(\d+))?Z", generalized_time)
        if not match:
            raise ValueError("RFC 3161 genTime must be a UTC GeneralizedTime ending in Z")
        value = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
        fraction = match.group(2) or ""
        if fraction:
            value = value.replace(microsecond=int((fraction + "000000")[:6]))
        return value.replace(tzinfo=timezone.utc)

    @staticmethod
    def generate_local_test_token(data_hash_hex: str) -> Dict[str, Any]:
        """Generate a real local RFC 3161 token with ``openssl ts`` for integration tests."""
        import base64
        openssl = RFC3161Client.supported_openssl_executable()
        bash = shutil.which("bash")
        if not bash:
            raise TSAUnavailable("TSAUnavailable: local RFC 3161 test generation requires bash")
        repo_root = Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "ci_local_tsa_smoke.sh"
        with tempfile.TemporaryDirectory(prefix="cctv-rfc3161-test-") as temp_dir:
            env = os.environ.copy()
            env["CCTV_TSA_WORKDIR"] = temp_dir
            env["CCTV_TSA_IMPRINT"] = data_hash_hex
            env["OPENSSL_BIN"] = openssl
            try:
                result = subprocess.run(
                    [bash, str(script)],
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise TSAUnavailable(f"TSAUnavailable: local OpenSSL TSA failed to run: {exc}") from exc
            if result.returncode != 0:
                raise TSAUnavailable(
                    f"TSAUnavailable: local OpenSSL TSA failed: {result.stdout}{result.stderr}"
                )
            token_der = (Path(temp_dir) / "token.der").read_bytes()
            tst_info, tst_der = RFC3161Client._decode_tst_info(token_der)
            imprint_algorithm = str(tst_info["messageImprint"]["hashAlgorithm"]["algorithm"])
            imprint_hash = bytes(tst_info["messageImprint"]["hashedMessage"]).hex()
            gen_time = RFC3161Client._parse_gen_time(str(tst_info["genTime"]))
        return {
            "is_simulated": False,
            "provider_type": "TEST_TSA",
            "token_der_b64": base64.b64encode(token_der).decode("ascii"),
            "tst_der_b64": base64.b64encode(tst_der).decode("ascii"),
            "tsa_payload": {
                "token_type": "TEST_TSA",
                "tsa_url": "local://TEST_TSA",
                "imprint_algorithm": imprint_algorithm,
                "imprint_hash": imprint_hash,
                "gen_time_utc": gen_time.isoformat(),
            }
        }

    def generate_timestamp_token(self, data_hash_hex: str) -> Dict[str, Any]:
        """Request and parse a real RFC 3161 token; provider failures raise TSAUnavailable."""
        import base64
        import urllib.request
        from pyasn1_modules import rfc3161, rfc5280
        from pyasn1.codec.der import encoder

        req = rfc3161.TimeStampReq()
        req['version'] = 1
        req['messageImprint'] = rfc3161.MessageImprint()
        req['messageImprint']['hashAlgorithm'] = rfc5280.AlgorithmIdentifier()
        req['messageImprint']['hashAlgorithm']['algorithm'] = (2, 16, 840, 1, 101, 3, 4, 2, 1)
        req['messageImprint']['hashedMessage'] = bytes.fromhex(data_hash_hex)
        req['certReq'] = True
        req_der = encoder.encode(req)

        try:
            http_req = urllib.request.Request(
                self.tsa_url,
                data=req_der,
                headers={"Content-Type": "application/timestamp-query"}
            )
            with urllib.request.urlopen(http_req, timeout=4.0) as resp:
                resp_der = resp.read()
            from pyasn1.codec.der import decoder, encoder
            from pyasn1_modules import rfc3161

            response, rest = decoder.decode(resp_der, asn1Spec=rfc3161.TimeStampResp())
            status = int(response["status"]["status"])
            if rest or status not in (0, 1) or not response["timeStampToken"].hasValue():
                raise ValueError(f"TSA returned a non-granted timestamp response (status={status})")
            token_der = encoder.encode(response["timeStampToken"])
            tst_info, tst_der = self._decode_tst_info(token_der)
            imprint_algorithm = str(tst_info["messageImprint"]["hashAlgorithm"]["algorithm"])
            imprint_hash = bytes(tst_info["messageImprint"]["hashedMessage"]).hex()
            gen_time = self._parse_gen_time(str(tst_info["genTime"]))
            return {
                "is_simulated": False,
                "provider_type": self.PROVIDER_TYPE,
                "token_der_b64": base64.b64encode(token_der).decode("ascii"),
                "tst_der_b64": base64.b64encode(tst_der).decode("ascii"),
                "tsa_payload": {
                    "token_type": "QUALIFIED_RFC3161",
                    "tsa_url": self.tsa_url,
                    "imprint_algorithm": imprint_algorithm,
                    "imprint_hash": imprint_hash,
                    "gen_time_utc": gen_time.isoformat(),
                }
            }
        except Exception as exc:
            raise TSAUnavailable(
                f"TSAUnavailable: could not obtain a valid RFC 3161 response from {self.tsa_url}: {exc}"
            ) from exc

    def generate_timestamp_token_with_capture(
        self,
        data_hash_hex: str,
        *,
        capture_root: str | Path,
        evidence_id: str,
        signed_manifest: Dict[str, Any],
        signer: "ForensicSigner",
        tsa_ca_file: str | Path,
        capture_writer=None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Acquire, preserve, verify, and sign a capture sidecar for one timestamp.

        A failed acquisition still leaves a signed sidecar and every request or
        response byte received up to the failure. Only TRUSTED external tokens
        are returned for use in a REAL manifest. TEST_TSA remains test-only.
        """
        import base64
        import hashlib
        from urllib.parse import urlsplit

        from cctv_forensics.m2_integrity.timestamp_capture import TimestampCaptureWriter
        from cctv_forensics.shared.canonical_json import canonical_json_bytes

        if not re.fullmatch(r"[0-9a-fA-F]{64}", data_hash_hex):
            raise TSAUnavailable("RFC 3161 manifest imprint must be a 32-byte SHA-256 digest.")
        ca_path = Path(tsa_ca_file).expanduser().absolute()
        if ca_path.is_symlink() or not ca_path.is_file():
            raise TSAUnavailable("RFC 3161 trust-anchor file is missing or unsafe; no request was sent.")
        try:
            with ca_path.open("rb") as ca_stream:
                ca_bytes = ca_stream.read(8 * 1024 * 1024 + 1)
            if len(ca_bytes) > 8 * 1024 * 1024:
                raise TSAUnavailable("RFC 3161 trust-anchor file exceeds the size limit; no request was sent.")
            ca_hash = hashlib.sha256(ca_bytes).hexdigest()
            ca_stat = ca_path.stat()
        except OSError as exc:
            raise TSAUnavailable("RFC 3161 trust-anchor file could not be read; no request was sent.") from exc

        capture = capture_writer or TimestampCaptureWriter(capture_root, evidence_id)
        if capture.evidence_id != evidence_id or Path(capture_root).expanduser().absolute() != capture.root:
            raise ValueError("Prepared timestamp capture writer does not match the requested evidence/root.")
        captured_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        parsed_endpoint = urlsplit(self.tsa_url)
        safe_endpoint = f"{parsed_endpoint.scheme}://{parsed_endpoint.hostname or ''}"
        if parsed_endpoint.port:
            safe_endpoint += f":{parsed_endpoint.port}"
        safe_endpoint += parsed_endpoint.path or ""
        signable_manifest = {
            key: value for key, value in signed_manifest.items()
            if key not in ("signature_hex", "public_key_pem", "tsa_token")
        }
        binding = {
            "evidence_id": evidence_id,
            "manifest_sha256": hashlib.sha256(canonical_json_bytes(signable_manifest)).hexdigest(),
            "manifest_signature_sha256": hashlib.sha256(
                str(signed_manifest.get("signature_hex", "")).encode("ascii")
            ).hexdigest(),
            "manifest_version": signed_manifest.get("version"),
            "signer_fingerprint_sha256": signed_manifest.get("signer_fingerprint_sha256"),
        }
        trust_anchor = {
            "path": str(ca_path),
            "file_name": ca_path.name,
            "size_bytes": ca_stat.st_size,
            "sha256": ca_hash,
        }
        capture.write_artifact("certificates/trust-anchor.pem", ca_bytes)
        openssl_version = None
        try:
            openssl = self.supported_openssl_executable()
            version_result = subprocess.run(
                [openssl, "version"], capture_output=True, text=True,
                timeout=5, check=False, shell=False,
            )
            openssl_version = (version_result.stdout or version_result.stderr).strip()
            if version_result.returncode != 0:
                raise TSAUnavailable("OpenSSL version could not be confirmed.")
        except Exception as exc:
            reference = capture.finalize({
                "status": "VERIFICATION_UNAVAILABLE",
                "provider": self.PROVIDER_TYPE,
                "endpoint": safe_endpoint,
                "acquisition_time_utc": captured_at,
                "binding": binding,
                "trust_anchor": trust_anchor,
                "openssl_version": openssl_version,
                "verification": {"status": "NOT_RUN", "reason": "Supported OpenSSL is unavailable."},
            }, signer)
            raise TimestampCaptureError(
                "Supported OpenSSL is unavailable; timestamp capture was recorded but not trusted.",
                reference, "VERIFICATION_UNAVAILABLE",
            ) from exc

        from pyasn1.codec.der import encoder
        from pyasn1_modules import rfc3161, rfc5280

        request = rfc3161.TimeStampReq()
        request["version"] = 1
        request["messageImprint"] = rfc3161.MessageImprint()
        request["messageImprint"]["hashAlgorithm"] = rfc5280.AlgorithmIdentifier()
        request["messageImprint"]["hashAlgorithm"]["algorithm"] = (2, 16, 840, 1, 101, 3, 4, 2, 1)
        request["messageImprint"]["hashedMessage"] = bytes.fromhex(data_hash_hex)
        request["certReq"] = True
        request_der = encoder.encode(request)
        capture.write_artifact("request.tsq", request_der)

        response_der = None
        response_http_status = None
        try:
            http_request = urllib.request.Request(
                self.tsa_url,
                data=request_der,
                headers={"Content-Type": "application/timestamp-query"},
            )
            with urllib.request.urlopen(http_request, timeout=4.0) as response:
                response_der = response.read()
                response_http_status = getattr(response, "status", None)
        except urllib.error.HTTPError as exc:
            try:
                response_der = exc.read()
            except Exception:
                response_der = b""
            if response_der:
                capture.write_artifact("response.tsr", response_der)
            reference = capture.finalize({
                "status": "ACQUISITION_FAILED",
                "provider": self.PROVIDER_TYPE,
                "endpoint": safe_endpoint,
                "acquisition_time_utc": captured_at,
                "binding": binding,
                "trust_anchor": trust_anchor,
                "openssl_version": openssl_version,
                "response_http_status": exc.code,
                "verification": {"status": "NOT_RUN", "reason": "TSA returned an HTTP error."},
            }, signer)
            raise TimestampCaptureError("TSA acquisition failed with an HTTP error; request/response were preserved.", reference, "ACQUISITION_FAILED") from exc
        except Exception as exc:
            reference = capture.finalize({
                "status": "ACQUISITION_FAILED",
                "provider": self.PROVIDER_TYPE,
                "endpoint": safe_endpoint,
                "acquisition_time_utc": captured_at,
                "binding": binding,
                "trust_anchor": trust_anchor,
                "openssl_version": openssl_version,
                "verification": {"status": "NOT_RUN", "reason": f"TSA request failed ({type(exc).__name__})."},
            }, signer)
            raise TimestampCaptureError("TSA acquisition failed; the request was preserved.", reference, "ACQUISITION_FAILED") from exc

        capture.write_artifact("response.tsr", response_der)
        token_der = b""
        token = None
        tst_metadata: Dict[str, Any] = {}
        try:
            from pyasn1.codec.der import decoder
            response, rest = decoder.decode(response_der, asn1Spec=rfc3161.TimeStampResp())
            status_info = response["status"]
            status_code = int(status_info["status"])
            if rest or status_code not in (0, 1) or not response["timeStampToken"].hasValue():
                raise ValueError(f"TSA response was not granted (status={status_code}).")
            token_der = encoder.encode(response["timeStampToken"])
            capture.write_artifact("token.der", token_der)
            tst_info, tst_der = self._decode_tst_info(token_der)
            capture.write_artifact("tst_info.der", tst_der)
            tst_metadata = {
                "message_imprint_algorithm_oid": str(tst_info["messageImprint"]["hashAlgorithm"]["algorithm"]),
                "message_imprint_digest_hex": bytes(tst_info["messageImprint"]["hashedMessage"]).hex(),
                "policy_oid": str(tst_info["policy"]),
                "serial_number": int(tst_info["serialNumber"]),
                "gen_time_utc": self._parse_gen_time(str(tst_info["genTime"])).isoformat().replace("+00:00", "Z"),
                "rfc3161_status": status_code,
            }
            if (tst_metadata["message_imprint_algorithm_oid"] != "2.16.840.1.101.3.4.2.1"
                    or tst_metadata["message_imprint_digest_hex"].lower() != data_hash_hex.lower()):
                raise ValueError("TSTInfo imprint does not match the requested SHA-256 manifest hash.")
            token = {
                "is_simulated": False,
                "provider_type": self.PROVIDER_TYPE,
                "token_der_b64": base64.b64encode(token_der).decode("ascii"),
                "tst_der_b64": base64.b64encode(tst_der).decode("ascii"),
                "tsa_payload": {
                    "token_type": "TEST_TSA" if self.PROVIDER_TYPE == "TEST_TSA" else "QUALIFIED_RFC3161",
                    "tsa_url": "local://TEST_TSA" if self.PROVIDER_TYPE == "TEST_TSA" else safe_endpoint,
                    "imprint_algorithm": tst_metadata["message_imprint_algorithm_oid"],
                    "imprint_hash": tst_metadata["message_imprint_digest_hex"],
                    "gen_time_utc": tst_metadata["gen_time_utc"],
                },
            }
        except Exception as exc:
            reference = capture.finalize({
                "status": "MALFORMED_RESPONSE" if not token_der else "INVALID_TOKEN",
                "provider": self.PROVIDER_TYPE,
                "endpoint": safe_endpoint,
                "acquisition_time_utc": captured_at,
                "binding": binding,
                "trust_anchor": trust_anchor,
                "openssl_version": openssl_version,
                "response_http_status": response_http_status,
                "tst_info": tst_metadata or None,
                "verification": {"status": "NOT_RUN", "reason": str(exc)},
            }, signer)
            status = "MALFORMED_RESPONSE" if not token_der else "INVALID_TOKEN"
            raise TimestampCaptureError(
                "TSA response/token was malformed; received evidence was preserved.", reference, status,
            ) from exc

        from cryptography.hazmat.primitives.serialization import Encoding, pkcs7
        try:
            certificates = pkcs7.load_der_pkcs7_certificates(token_der)
            signer_certificate = self._timestamp_signer_certificate(token_der)
            if signer_certificate is None:
                raise ValueError("CMS signer certificate could not be identified for capture.")
            capture.write_artifact("certificates/signer.pem", signer_certificate.public_bytes(Encoding.PEM))
            signer_der = signer_certificate.public_bytes(Encoding.DER)
            embedded_index = 0
            for certificate in certificates:
                if certificate.public_bytes(Encoding.DER) == signer_der:
                    continue
                embedded_index += 1
                capture.write_artifact(
                    f"certificates/embedded-{embedded_index:03d}.pem",
                    certificate.public_bytes(Encoding.PEM),
                )
        except Exception as exc:
            reference = capture.finalize({
                "status": "INVALID_TOKEN",
                "provider": self.PROVIDER_TYPE,
                "endpoint": safe_endpoint,
                "acquisition_time_utc": captured_at,
                "binding": binding,
                "trust_anchor": trust_anchor,
                "openssl_version": openssl_version,
                "response_http_status": response_http_status,
                "tst_info": tst_metadata,
                "verification": {"status": "NOT_RUN", "reason": str(exc)},
            }, signer)
            raise TimestampCaptureError("TSA CMS certificate evidence was invalid; capture preserved.", reference, "INVALID_TOKEN") from exc

        verification = self.verify_timestamp_token_detailed(
            token, data_hash_hex, tsa_ca_bytes=ca_bytes
        )
        if verification.get("status") == "TRUSTED":
            capture_status = "TEST_TSA_ONLY" if self.PROVIDER_TYPE == "TEST_TSA" else "TRUSTED"
        elif verification.get("status") == "UNTRUSTED":
            capture_status = "UNTRUSTED_CHAIN"
        elif verification.get("status") == "INVALID":
            capture_status = "INVALID_TOKEN"
        else:
            capture_status = "VERIFICATION_UNAVAILABLE"

        reference = capture.finalize({
            "status": capture_status,
            "provider": self.PROVIDER_TYPE,
            "endpoint": safe_endpoint,
            "acquisition_time_utc": captured_at,
            "binding": binding,
            "trust_anchor": trust_anchor,
            "openssl_version": openssl_version,
            "response_http_status": response_http_status,
            "tst_info": tst_metadata,
            "verification": verification,
        }, signer)
        if capture_status not in {"TRUSTED", "TEST_TSA_ONLY"}:
            raise TimestampCaptureError(
                f"RFC 3161 verification failed ({capture_status}); capture evidence was preserved.",
                reference, capture_status,
            )
        return token, reference

    def verify_timestamp_token(
        self,
        token_data: Dict[str, Any],
        expected_hash_hex: str,
        tsa_ca_file: Optional[str] = None,
    ) -> bool:
        """Compatibility boolean API; detailed statuses are available below."""
        result = self.verify_timestamp_token_detailed(
            token_data, expected_hash_hex, tsa_ca_file=tsa_ca_file
        )
        return result["status"] == "TRUSTED"

    def verify_timestamp_token_detailed(
        self,
        token_data: Dict[str, Any],
        expected_hash_hex: str,
        tsa_ca_file: Optional[str] = None,
        tsa_ca_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """
        Verify RFC 3161 TimeStampToken:
        1. Checks message imprint hash matches expected manifest hash
        2. Parses CMS SignedData certificates
        3. Validates ExtendedKeyUsage contains id-kp-timeStamping (1.3.6.1.5.5.7.3.8)
        4. Validates TSTInfo message imprint
        """
        if not isinstance(token_data, dict) or not token_data:
            return {"status": "MISSING", "reason": "No timestamp token was supplied."}
        if token_data.get("is_simulated") is True:
            return {"status": "SIMULATED", "reason": "Simulated token is not an external trusted timestamp."}
        if tsa_ca_bytes is None and not tsa_ca_file:
            raise TSAUnavailable("TSAUnavailable: a TSA CA trust store is required to verify a real token")
        if tsa_ca_bytes is None:
            ca_path = os.fspath(tsa_ca_file)
            try:
                ca_file_path = Path(ca_path)
                if ca_file_path.is_symlink() or not ca_file_path.is_file():
                    raise TSAUnavailable("TSAUnavailable: TSA CA trust store does not exist or is unsafe")
                with ca_file_path.open("rb") as ca_stream:
                    tsa_ca_bytes = ca_stream.read(8 * 1024 * 1024 + 1)
            except OSError as exc:
                raise TSAUnavailable("TSAUnavailable: TSA CA trust store could not be read") from exc
        if len(tsa_ca_bytes) > 8 * 1024 * 1024:
            raise TSAUnavailable("TSAUnavailable: TSA CA trust store exceeds the 8 MiB verification limit")
        openssl = self.supported_openssl_executable()
        try:
            import base64
            from cryptography.x509.oid import ExtendedKeyUsageOID, ExtensionOID

            token_der = base64.b64decode(token_data["token_der_b64"], validate=True)
            tst_info, tst_der = self._decode_tst_info(token_der)
            tst_b64 = token_data.get("tst_der_b64")
            if tst_b64 and base64.b64decode(tst_b64, validate=True) != tst_der:
                return {"status": "INVALID", "reason": "TSTInfo copy does not match the CMS token content."}
            imprint_algorithm = str(tst_info["messageImprint"]["hashAlgorithm"]["algorithm"])
            # Manifest timestamps currently use SHA-256; reject any different imprint algorithm.
            if imprint_algorithm != "2.16.840.1.101.3.4.2.1":
                return {"status": "INVALID", "reason": "RFC 3161 token uses an unsupported message-imprint algorithm."}
            actual_imprint = bytes(tst_info["messageImprint"]["hashedMessage"])
            expected_imprint = bytes.fromhex(expected_hash_hex)
            if len(expected_imprint) != 32 or actual_imprint != expected_imprint:
                return {"status": "INVALID", "reason": "RFC 3161 message imprint does not match the expected manifest hash."}
            payload = token_data.get("tsa_payload", {})
            payload_imprint = payload.get("imprint_hash")
            if payload_imprint is not None and str(payload_imprint).lower() != actual_imprint.hex():
                return {"status": "INVALID", "reason": "Token metadata imprint does not match CMS TSTInfo."}

            gen_time = self._parse_gen_time(str(tst_info["genTime"]))
            if gen_time.timestamp() > time.time() + 300:
                return {"status": "INVALID", "reason": "RFC 3161 genTime is more than five minutes in the future."}

            signer_cert = self._timestamp_signer_certificate(token_der)
            if signer_cert is None:
                return {"status": "INVALID", "reason": "CMS signer certificate could not be identified."}
            try:
                eku_ext = signer_cert.extensions.get_extension_for_oid(
                    ExtensionOID.EXTENDED_KEY_USAGE
                )
            except Exception:
                return {"status": "INVALID", "reason": "CMS signer certificate has no timeStamping EKU."}
            if not eku_ext.critical or list(eku_ext.value) != [ExtendedKeyUsageOID.TIME_STAMPING]:
                return {"status": "INVALID", "reason": "CMS signer certificate EKU is not critical timeStamping-only."}


            with tempfile.TemporaryDirectory(prefix="cctv-tsa-verify-") as temp_dir:
                token_path = os.path.join(temp_dir, "token.der")
                ca_snapshot_path = os.path.join(temp_dir, "tsa-trust.pem")
                with open(token_path, "wb") as token_file:
                    token_file.write(token_der)
                with open(ca_snapshot_path, "xb") as ca_file:
                    ca_file.write(tsa_ca_bytes)
                    ca_file.flush()
                    os.fsync(ca_file.fileno())
                try:
                    os.chmod(ca_snapshot_path, 0o600)
                except OSError:
                    pass
                verify_command = [
                    openssl, "ts", "-verify", "-token_in", "-in", token_path,
                    "-digest", expected_imprint.hex(), "-CAfile", ca_snapshot_path,
                    "-purpose", "timestampsign", "-attime", str(int(gen_time.timestamp())),
                ]
                result = subprocess.run(
                    verify_command,
                    capture_output=True,
                    text=True,
                    timeout=20,
                    shell=False,
                )
            openssl_version_result = subprocess.run(
                [openssl, "version"], capture_output=True, text=True,
                timeout=5, check=False, shell=False,
            )
            openssl_version = (openssl_version_result.stdout or openssl_version_result.stderr).strip()
            diagnostics = {
                "openssl_version": openssl_version,
                "command": verify_command,
                "exit_code": result.returncode,
                "stdout": result.stdout or "",
                "stderr": result.stderr or "",
            }
            if result.returncode == 0:
                return {
                    "status": "TRUSTED",
                    "reason": "CMS signature, TSA chain, purpose, validity time and imprint verified.",
                    **diagnostics,
                }
            diagnostic = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
            diagnostic_lower = diagnostic.lower()
            untrusted_markers = (
                "certificate verify error", "unable to get local issuer certificate",
                "self-signed certificate", "certificate has expired",
                "certificate is not yet valid", "unable to verify the first certificate",
                "error 20 at", "error 21 at", "certificate rejected",
            )
            if any(marker in diagnostic_lower for marker in untrusted_markers):
                return {
                    "status": "UNTRUSTED",
                    "reason": diagnostic or "TSA certificate chain is not trusted by the supplied CA file.",
                    **diagnostics,
                }
            return {
                "status": "INVALID",
                "reason": diagnostic or "OpenSSL rejected the timestamp token.",
                **diagnostics,
            }
        except TSAUnavailable:
            raise
        except ValueError:
            return {"status": "INVALID", "reason": "Malformed RFC 3161 token, imprint or time value."}
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TSAUnavailable(f"TSAUnavailable: RFC 3161 verification could not run: {exc}") from exc
        except Exception as exc:
            return {"status": "INVALID", "reason": f"RFC 3161 token verification failed: {exc}"}

    @staticmethod
    def _timestamp_signer_certificate(token_der: bytes):
        """Return the X.509 certificate identified by the token's CMS SignerInfo."""
        from cryptography.hazmat.primitives.serialization import pkcs7
        from cryptography.x509 import SubjectKeyIdentifier
        from pyasn1.codec.der import decoder, encoder
        from pyasn1_modules import rfc5652

        content_info, rest = decoder.decode(token_der, asn1Spec=rfc5652.ContentInfo())
        if rest:
            return None
        signed_data, rest = decoder.decode(
            content_info["content"].asOctets(), asn1Spec=rfc5652.SignedData()
        )
        if rest or len(signed_data["signerInfos"]) != 1:
            return None
        signer_id = signed_data["signerInfos"][0]["sid"]
        certs = pkcs7.load_der_pkcs7_certificates(token_der)
        if signer_id.getName() == "issuerAndSerialNumber":
            sid = signer_id["issuerAndSerialNumber"]
            serial_number = int(sid["serialNumber"])
            issuer_der = encoder.encode(sid["issuer"])
            matches = [
                cert for cert in certs
                if cert.serial_number == serial_number
                and cert.issuer.public_bytes() == issuer_der
            ]
        elif signer_id.getName() == "subjectKeyIdentifier":
            ski = bytes(signer_id["subjectKeyIdentifier"])
            matches = []
            for cert in certs:
                try:
                    cert_ski = cert.extensions.get_extension_for_class(SubjectKeyIdentifier).value.digest
                except Exception:
                    cert_ski = SubjectKeyIdentifier.from_public_key(cert.public_key()).digest
                if cert_ski == ski:
                    matches.append(cert)
        else:
            return None
        return matches[0] if len(matches) == 1 else None


class ForensicSigner:
    """
    Forensic Key Manager and Manifest Signer.
    """
    def __init__(
        self,
        private_key: Optional[ed25519.Ed25519PrivateKey] = None,
        tsa_provider: Optional[ITimeStampProvider] = None,
        timestamp_capture_dir: Optional[str | Path] = None,
        tsa_ca_file: Optional[str | Path] = None,
        require_timestamp_capture: bool = False,
    ):
        if private_key is None:
            self.priv_key, self.pub_key = generate_ed25519_keypair()
        else:
            self.priv_key = private_key
            self.pub_key = self.priv_key.public_key()

        self.tsa_provider = tsa_provider or SimulatedTimeStampProvider(self.priv_key, self.public_key_pem)
        self.timestamp_capture_dir = Path(timestamp_capture_dir) if timestamp_capture_dir else None
        self.tsa_ca_file = Path(tsa_ca_file) if tsa_ca_file else None
        self.require_timestamp_capture = bool(require_timestamp_capture)

    @classmethod
    def from_environment(
        cls,
        private_key: Optional[ed25519.Ed25519PrivateKey] = None,
    ) -> "ForensicSigner":
        """Construct a signer from an explicit TSA_PROVIDER setting.

        SIMULATED preserves the existing development default. RFC3161 is
        fail-closed: network, OpenSSL, or trust failures never switch providers.
        """
        configured_mode = os.getenv("TSA_PROVIDER")
        if not configured_mode:
            raise ValueError(
                "TSA_PROVIDER must be explicitly configured as SIMULATED or RFC3161; no timestamp provider was selected."
            )
        mode = configured_mode.strip().upper()
        if mode == "SIMULATED":
            return cls(private_key=private_key)
        if mode == "RFC3161":
            capture_dir = os.getenv("TSA_CAPTURE_DIR")
            ca_file = os.getenv("TSA_CA_FILE")
            if not capture_dir or not ca_file:
                raise ValueError(
                    "TSA_PROVIDER=RFC3161 requires TSA_CAPTURE_DIR and TSA_CA_FILE; "
                    "external timestamp acquisition will not run without evidence capture and trust verification."
                )
            return cls(
                private_key=private_key,
                tsa_provider=RFC3161Client(),
                timestamp_capture_dir=capture_dir,
                tsa_ca_file=ca_file,
                require_timestamp_capture=True,
            )
        raise ValueError("TSA_PROVIDER must be explicitly set to SIMULATED or RFC3161")

    @property
    def public_key_pem(self) -> str:
        return export_public_key_pem(self.pub_key).decode("utf-8")

    def sign_manifest(self, manifest_payload: bytes) -> str:
        """Sign manifest bytes with Ed25519 and return hex signature."""
        return sign_data_ed25519(self.priv_key, manifest_payload)

    def generate_tsa_token(self, data_hash_hex: str) -> Dict[str, Any]:
        """Generate Time-Stamp Authority token."""
        return self.tsa_provider.generate_timestamp_token(data_hash_hex)

    def verify_tsa_token(
        self,
        token_data: Dict[str, Any],
        expected_hash_hex: str,
        tsa_ca_file: Optional[str] = None,
    ) -> bool:
        if isinstance(self.tsa_provider, RFC3161Client):
            return self.tsa_provider.verify_timestamp_token(
                token_data, expected_hash_hex, tsa_ca_file=tsa_ca_file
            )
        return self.tsa_provider.verify_timestamp_token(token_data, expected_hash_hex)
