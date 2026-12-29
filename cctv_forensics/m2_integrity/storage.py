"""
M2: Write-Once-Read-Many (WORM) Storage Architecture.
Defines:
- StorageBackend interface
- LocalSimulatedWORM (explicitly labeled: Simulation Only, Not Hardware Compliance Mode)
- S3MinIOObjectLockStorage (S3 Object Lock in COMPLIANCE mode)
- Verify-on-Read: re-hashes on every file access
- Replica Scrubbing Job: detects bit rot or divergence across storage mirrors
"""

import os
import hashlib
import shutil
import stat
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Union, Dict, Any, List, Optional
from urllib.parse import urlsplit
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.crypto import hash_file_dual_streaming


class StorageBackend(ABC):
    """Abstract interface for forensic evidence storage backends."""

    @abstractmethod
    def store_evidence(
        self,
        source_path: Union[str, Path],
        evidence_id: str,
        retention_days: int = 2555,
        consume_source: bool = False,
        source_extension: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest and lock raw evidence with specified retention period (default 2555 days / 7 years)."""
        pass

    @abstractmethod
    def verify_on_read(self, storage_path: Union[str, Path], expected_sha256: str) -> bool:
        """Re-hash and verify bit-for-bit integrity before allowing read access."""
        pass

    @abstractmethod
    def delete_evidence(self, storage_path: Union[str, Path]) -> None:
        """Attempt to delete evidence. Must be blocked under WORM compliance retention."""
        pass

    @abstractmethod
    def overwrite_evidence(self, storage_path: Union[str, Path], new_content: bytes) -> None:
        """Attempt to overwrite evidence. Must be blocked under WORM compliance retention."""
        pass

    @abstractmethod
    def scrub_replicas(self, primary_path: Union[str, Path], replica_paths: List[Union[str, Path]]) -> Dict[str, Any]:
        """Scrub and compare primary storage against replica mirrors."""
        pass


class LocalSimulatedWORM(StorageBackend):
    """
    LOCAL SIMULATION ONLY - NOT HARDWARE COMPLIANCE MODE.
    Emulates write-once behavior using OS read-only attributes (0o444) and verify-on-read integrity checking.
    For production law-enforcement compliance, S3MinIOObjectLockStorage with hardware-enforced retention is required.
    """
    BACKEND_TYPE = "LOCAL_SIMULATION_NOT_COMPLIANCE_MODE"

    def __init__(self, evidence_dir: Union[str, Path] = settings.EVIDENCE_DIR):
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

    def store_evidence(
        self,
        source_path: Union[str, Path],
        evidence_id: str,
        retention_days: int = 2555,
        consume_source: bool = False,
        source_extension: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source evidence file not found: {source_path}")

        from cctv_forensics.shared.types import validate_safe_identifier
        validate_safe_identifier(evidence_id, "evidence_id")
        ext = src.suffix if source_extension is None else source_extension
        if ext and not re.fullmatch(r"\.[A-Za-z0-9]{1,16}", ext):
            raise ValueError("Source extension is invalid for evidence storage")
        base_dir = self.evidence_dir.resolve()
        dest_filename = f"{evidence_id}{ext}"
        dest_path = (base_dir / dest_filename).resolve()
        if dest_path.parent != base_dir:
            raise ValueError(f"Evidence storage path escapes evidence directory: {evidence_id}")

        retain_until = datetime.now(timezone.utc) + timedelta(days=retention_days)

        if dest_path.exists():
            raise FileExistsError(f"Evidence ID '{evidence_id}' already exists in storage")

        # Exclusive creation prevents a concurrent intake from replacing an existing object.
        try:
            # Staging/source bytes also enter through EvidenceReader before storage.
            from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

            with EvidenceReader(self).open_binary(src) as source, open(dest_path, "xb") as dest:
                shutil.copyfileobj(source, dest, length=1024 * 1024)
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            raise
        try:
            sha256, sha3_256 = hash_file_dual_streaming(dest_path)
            lock_status = self._lock_file(dest_path)
        except Exception:
            if dest_path.exists():
                dest_path.unlink()
            raise
        if consume_source:
            # Upload staging is consumed only after the stored copy is verified and locked.
            src.unlink()

        return {
            "backend": self.BACKEND_TYPE,
            "evidence_id": evidence_id,
            "storage_path": str(dest_path),
            "sha256": sha256,
            "sha3_256": sha3_256,
            "file_size_bytes": dest_path.stat().st_size,
            "lock_status": lock_status,
            "retention_days": retention_days,
            "retention_until_iso": retain_until.isoformat(),
            "compliance_mode": False,
            "notice": "LOCAL SIMULATION ONLY - NOT HARDWARE COMPLIANCE MODE"
        }

    def _lock_file(self, path: Path):
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        except OSError as exc:
            raise PermissionError(f"Could not set evidence file read-only: {path}") from exc
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise PermissionError(f"Evidence file remains writable after lock attempt: {path}")
        return "locked_simulated_read_only"

    def verify_on_read(self, storage_path: Union[str, Path], expected_sha256: str) -> bool:
        """
        Verify-On-Read: Re-computes streaming SHA-256 upon every access.
        Fails if bit rot, filesystem tampering, or disk corruption occurred.
        """
        p = Path(storage_path)
        if not p.is_file():
            return False
        current_sha256, _ = hash_file_dual_streaming(p)
        return current_sha256.lower() == expected_sha256.lower()

    def open_verified(self, storage_path: Union[str, Path], expected_sha256: str) -> bytes:
        """
        Compatibility wrapper. EvidenceReader owns the open and verifies before
        returning bytes; callers should use EvidenceReader directly.
        """
        # H5 allowlist: delegate to EvidenceReader; no independent file read occurs here.
        from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

        with EvidenceReader(self).open_binary(storage_path, expected_sha256) as evidence:
            return evidence.read()

    def delete_evidence(self, storage_path: Union[str, Path]) -> None:
        """Delete attempt is prohibited on locked evidence."""
        p = Path(storage_path)
        if not p.exists():
            return
        mode = p.stat().st_mode
        if not (mode & stat.S_IWUSR):
            raise PermissionError(
                f"WORM Violation: Evidence '{storage_path}' is write-locked. Deletion is prohibited by policy."
            )
        try:
            p.unlink()
        except PermissionError:
            raise PermissionError(
                f"WORM Violation: Evidence '{storage_path}' is write-locked. Deletion is prohibited by policy."
            )

    def overwrite_evidence(self, storage_path: Union[str, Path], new_content: bytes) -> None:
        """Overwrite attempt is prohibited on locked evidence."""
        p = Path(storage_path)
        if not p.exists():
            raise FileNotFoundError(f"Storage path not found: {storage_path}")
        mode = p.stat().st_mode
        if not (mode & stat.S_IWUSR):
            raise PermissionError(
                f"WORM Violation: Evidence '{storage_path}' is write-locked. Overwrite is prohibited by policy."
            )
        try:
            with open(p, "wb") as f:
                f.write(new_content)
        except PermissionError:
            raise PermissionError(
                f"WORM Violation: Evidence '{storage_path}' is write-locked. Overwrite is prohibited by policy."
            )

    def scrub_replicas(self, primary_path: Union[str, Path], replica_paths: List[Union[str, Path]]) -> Dict[str, Any]:
        """Scrubbing Job: Recomputes hashes across replicas to detect bit rot."""
        p_prim = Path(primary_path)
        if not p_prim.is_file():
            raise FileNotFoundError(f"Primary evidence not found: {primary_path}")

        primary_sha256, _ = hash_file_dual_streaming(p_prim)
        discrepancies = []
        valid_replicas = 0

        for r_path in replica_paths:
            rp = Path(r_path)
            if not rp.is_file():
                discrepancies.append({"path": str(rp), "error": "MISSING_REPLICA"})
                continue
            rep_sha256, _ = hash_file_dual_streaming(rp)
            if rep_sha256.lower() != primary_sha256.lower():
                discrepancies.append({
                    "path": str(rp),
                    "error": "HASH_MISMATCH",
                    "replica_sha256": rep_sha256,
                    "actual_sha256": rep_sha256,
                    "expected_sha256": primary_sha256
                })
            else:
                valid_replicas += 1

        is_healthy = len(discrepancies) == 0
        return {
            "primary_path": str(p_prim),
            "primary_sha256": primary_sha256,
            "is_healthy": is_healthy,
            "valid_replicas_count": valid_replicas,
            "discrepancies": discrepancies
        }


class S3MinIOObjectLockStorage(StorageBackend):
    """
    S3 / MinIO Object Lock adapter.

    It reports COMPLIANCE only after the service confirms bucket lock support,
    object retention, and a read-back hash. Service errors propagate to callers.
    """
    BACKEND_TYPE = "S3_MINIO_OBJECT_LOCK_COMPLIANCE"

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        bucket_name: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        s3_client=None,
    ):
        self.endpoint_url = endpoint_url or os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
        self.bucket_name = bucket_name or os.getenv("EVIDENCE_BUCKET", "cctv-evidence-locked")
        self.access_key = access_key or os.getenv("MINIO_ACCESS_KEY")
        self.secret_key = secret_key or os.getenv("MINIO_SECRET_KEY")
        if not self.access_key or not self.secret_key:
            raise ValueError("MINIO_ACCESS_KEY and MINIO_SECRET_KEY must be configured")
        self._client = s3_client

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import boto3
            from botocore.client import Config
        except ImportError as exc:
            raise RuntimeError("boto3 and botocore are required for S3/MinIO evidence storage") from exc
        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            config=Config(signature_version="s3v4"),
        )
        return self._client

    def _object_key(self, storage_path: Union[str, Path]) -> str:
        uri = str(storage_path)
        parsed = urlsplit(uri)
        if (parsed.scheme != "s3" or parsed.netloc != self.bucket_name
                or not parsed.path.startswith("/") or not parsed.path[1:]
                or parsed.query or parsed.fragment or parsed.username or parsed.password):
            raise ValueError(f"Expected an S3 URI for bucket {self.bucket_name}: {uri}")
        return parsed.path[1:]

    def _ensure_object_key_available(self, s3, object_key: str) -> None:
        """Reject an existing key before PUT so intake cannot create a new version."""
        try:
            s3.head_object(Bucket=self.bucket_name, Key=object_key)
        except Exception as exc:
            response = getattr(exc, "response", {})
            error = response.get("Error", {}) if isinstance(response, dict) else {}
            code = str(error.get("Code", ""))
            status_code = response.get("ResponseMetadata", {}).get("HTTPStatusCode") if isinstance(response, dict) else None
            if code in {"404", "NoSuchKey", "NotFound"} or status_code == 404:
                pass
            else:
                raise
        else:
            raise FileExistsError(f"Evidence object key already exists: s3://{self.bucket_name}/{object_key}")

        # HEAD can report an absent current version when a delete marker hides
        # an older retained version. Inspect version history before permitting
        # a new PUT so the same evidence ID cannot create another version.
        try:
            response = s3.list_object_versions(
                Bucket=self.bucket_name, Prefix=object_key, MaxKeys=1000
            )
            pages = 0
            while True:
                pages += 1
                if pages > 1000:
                    raise RuntimeError("S3 object-version listing exceeded the safety limit")
                for field in ("Versions", "DeleteMarkers"):
                    rows = response.get(field, [])
                    if not isinstance(rows, list):
                        raise RuntimeError("S3 returned malformed object-version history")
                    if any(isinstance(row, dict) and row.get("Key") == object_key for row in rows):
                        raise FileExistsError(f"Evidence object key already exists: s3://{self.bucket_name}/{object_key}")
                if not response.get("IsTruncated"):
                    break
                key_marker = response.get("NextKeyMarker")
                version_marker = response.get("NextVersionIdMarker")
                if not key_marker:
                    raise RuntimeError("S3 returned incomplete object-version pagination markers")
                response = s3.list_object_versions(
                    Bucket=self.bucket_name,
                    Prefix=object_key,
                    MaxKeys=1000,
                    KeyMarker=key_marker,
                    VersionIdMarker=version_marker,
                )
        except FileExistsError:
            raise
        except Exception as exc:
            raise RuntimeError("Cannot confirm that the S3 evidence key has no prior versions") from exc

    def download_verified_snapshot(
        self,
        storage_uri: Union[str, Path],
        snapshot_dir: Union[str, Path],
        *,
        expected_sha256: str,
        expected_sha3_256: Optional[str] = None,
        expected_size: Optional[int] = None,
    ):
        """Stream an S3 object to an independently verified local snapshot."""
        object_key = self._object_key(storage_uri)
        response = self._get_client().get_object(Bucket=self.bucket_name, Key=object_key)
        body = response.get("Body")
        if body is None or not hasattr(body, "read"):
            raise IOError("S3 object response did not contain a readable body")
        content_length = response.get("ContentLength")
        if content_length is not None:
            if not isinstance(content_length, int) or isinstance(content_length, bool) or content_length < 0:
                close = getattr(body, "close", None)
                if close:
                    close()
                raise IOError("S3 object returned an invalid content length")
            if expected_size is not None and content_length != expected_size:
                close = getattr(body, "close", None)
                if close:
                    close()
                raise IOError("S3 object content length does not match the registered evidence size")
            expected_size = content_length if expected_size is None else expected_size
        from cctv_forensics.m2_integrity.evidence_snapshot import create_verified_snapshot_from_stream
        try:
            return create_verified_snapshot_from_stream(
                body,
                snapshot_dir,
                expected_sha256=expected_sha256,
                expected_sha3_256=expected_sha3_256,
                expected_size=expected_size,
            )
        finally:
            close = getattr(body, "close", None)
            if close is not None:
                close()

    def _read_object_sha256(self, object_key: str) -> str:
        response = self._get_client().get_object(Bucket=self.bucket_name, Key=object_key)
        body = response["Body"]
        digest = hashlib.sha256()
        try:
            while chunk := body.read(1024 * 1024):
                digest.update(chunk)
        finally:
            close = getattr(body, "close", None)
            if close is not None:
                close()
        return digest.hexdigest()

    def store_evidence(
        self,
        source_path: Union[str, Path],
        evidence_id: str,
        retention_days: int = 2555,
        consume_source: bool = False,
        source_extension: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source evidence file not found: {source_path}")
        if retention_days <= 0:
            raise ValueError("retention_days must be a positive integer")
        from cctv_forensics.shared.types import validate_safe_identifier
        validate_safe_identifier(evidence_id, "evidence_id")
        sha256, sha3_256 = hash_file_dual_streaming(src)
        extension = src.suffix if source_extension is None else source_extension
        if extension and not re.fullmatch(r"\.[A-Za-z0-9]{1,16}", extension):
            raise ValueError("Source extension is invalid for an immutable S3 object key")
        object_key = f"{evidence_id}{extension}"
        requested_until = datetime.now(timezone.utc) + timedelta(days=retention_days)
        retain_until = requested_until.replace(microsecond=0)

        if retain_until < requested_until:
           retain_until += timedelta(seconds=1)
        storage_uri = f"s3://{self.bucket_name}/{object_key}"
        s3 = self._get_client()
        s3.head_bucket(Bucket=self.bucket_name)
        lock_config = s3.get_object_lock_configuration(Bucket=self.bucket_name)
        bucket_config = lock_config.get("ObjectLockConfiguration", {})
        if bucket_config.get("ObjectLockEnabled") != "Enabled":
            raise RuntimeError(f"Bucket {self.bucket_name} does not have Object Lock enabled")
        self._ensure_object_key_available(s3, object_key)

        from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

        with EvidenceReader(self).open_binary(src) as source:
            try:
                s3.put_object(
                    Bucket=self.bucket_name,
                    Key=object_key,
                    Body=source,
                    ObjectLockMode="COMPLIANCE",
                    ObjectLockRetainUntilDate=retain_until,
                    Metadata={"sha256": sha256, "sha3_256": sha3_256},
                    IfNoneMatch="*",
                )
            except Exception as exc:
                response = getattr(exc, "response", {})
                error = response.get("Error", {}) if isinstance(response, dict) else {}
                code = str(error.get("Code", ""))
                status_code = response.get("ResponseMetadata", {}).get("HTTPStatusCode") if isinstance(response, dict) else None
                if code in {"PreconditionFailed", "ConditionalRequestConflict", "412"} or status_code in {409, 412}:
                    raise FileExistsError(
                        f"Evidence object key already exists: s3://{self.bucket_name}/{object_key}"
                    ) from exc
                raise

        stored = s3.head_object(Bucket=self.bucket_name, Key=object_key)
        if stored.get("ContentLength") is not None and stored["ContentLength"] != src.stat().st_size:
            raise IOError(f"S3 stored object size mismatch for {storage_uri}")
        stored_until = stored.get("ObjectLockRetainUntilDate")
        stored_mode = stored.get("ObjectLockMode")
        if stored_until is None or stored_mode != "COMPLIANCE":
            raise RuntimeError(f"Object retention was not confirmed for {storage_uri}")
        if stored_until.tzinfo is None:
            stored_until = stored_until.replace(tzinfo=timezone.utc)
        if stored_until < retain_until:
            raise RuntimeError(f"Object retention is shorter than requested for {storage_uri}")

        readback_sha256 = self._read_object_sha256(object_key)
        if readback_sha256.lower() != sha256.lower():
            raise ValueError(
                f"S3 read-back hash mismatch for {storage_uri}: expected {sha256}, got {readback_sha256}"
            )

        if consume_source:
            src.unlink()

        return {
            "backend": self.BACKEND_TYPE,
            "evidence_id": evidence_id,
            "storage_path": storage_uri,
            "sha256": sha256,
            "sha3_256": sha3_256,
            "file_size_bytes": stored.get("ContentLength", src.stat().st_size),
            "lock_status": "locked_compliance_verified",
            "compliance_mode": True,
            "retention_mode": "COMPLIANCE",
            "retention_days": retention_days,
            "retention_until_iso": stored_until.isoformat(),
            "readback_sha256": readback_sha256,
        }

    def verify_on_read(self, storage_path: Union[str, Path], expected_sha256: str) -> bool:
        object_key = self._object_key(storage_path)
        current_sha256 = self._read_object_sha256(object_key)
        return current_sha256.lower() == expected_sha256.lower()

    def delete_evidence(self, storage_path: Union[str, Path]) -> None:
        """Blocked under COMPLIANCE mode."""
        raise PermissionError(
            f"WORM Violation: S3/MinIO Object Lock in COMPLIANCE mode strictly blocks deletion of '{storage_path}' until retention expires."
        )

    def overwrite_evidence(self, storage_path: Union[str, Path], new_content: bytes) -> None:
        """Blocked under COMPLIANCE mode."""
        raise PermissionError(
            f"WORM Violation: S3/MinIO Object Lock in COMPLIANCE mode strictly blocks overwrite of '{storage_path}'."
        )

    def scrub_replicas(self, primary_path: Union[str, Path], replica_paths: List[Union[str, Path]]) -> Dict[str, Any]:
        primary_key = self._object_key(primary_path)
        primary_sha256 = self._read_object_sha256(primary_key)
        discrepancies = []
        valid_replicas = 0
        for replica_path in replica_paths:
            replica_key = self._object_key(replica_path)
            replica_sha256 = self._read_object_sha256(replica_key)
            if replica_sha256.lower() == primary_sha256.lower():
                valid_replicas += 1
            else:
                discrepancies.append({
                    "path": str(replica_path),
                    "error": "HASH_MISMATCH",
                    "expected_sha256": primary_sha256,
                    "actual_sha256": replica_sha256,
                })
        return {
            "primary_path": str(primary_path),
            "primary_sha256": primary_sha256,
            "is_healthy": not discrepancies,
            "backend": self.BACKEND_TYPE,
            "replicas_checked": len(replica_paths),
            "valid_replicas_count": valid_replicas,
            "discrepancies": discrepancies,
        }


# Default alias for backwards compatibility
WORMStorage = LocalSimulatedWORM


def create_storage_backend(backend_name: Optional[str] = None) -> StorageBackend:
    """Create the configured backend; default to local simulation explicitly."""
    selected = (backend_name if backend_name is not None else os.getenv("STORAGE_BACKEND", "local"))
    if not isinstance(selected, str):
        raise ValueError("STORAGE_BACKEND must be either 'local' or 's3'")
    selected = selected.strip().lower()
    if selected == "local":
        return LocalSimulatedWORM()
    if selected == "s3":
        try:
            return S3MinIOObjectLockStorage()
        except ValueError as exc:
            raise ValueError("STORAGE_BACKEND=s3 requires MINIO_ACCESS_KEY and MINIO_SECRET_KEY") from exc
    raise ValueError("STORAGE_BACKEND must be either 'local' or 's3'; no fallback was performed")
