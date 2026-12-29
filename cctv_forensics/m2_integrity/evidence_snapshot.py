"""Create short-lived, independently verified snapshots for evidence intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import stat
import uuid
from typing import BinaryIO, Optional, Union


@dataclass(frozen=True)
class VerifiedSnapshot:
    snapshot_id: str
    path: Path
    size_bytes: int
    sha256: str
    sha3_256: str
    created_at: str
    source_device: Optional[int]
    source_inode: Optional[int]
    source_mtime_ns: Optional[int]
    snapshot_device: int
    snapshot_inode: int

    def manifest_metadata(self) -> dict:
        return {
            "snapshot_id": self.snapshot_id,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "sha3_256": self.sha3_256,
            "created_at": self.created_at,
            "source_device": self.source_device,
            "source_inode": self.source_inode,
            "source_mtime_ns": self.source_mtime_ns,
            "snapshot_device": self.snapshot_device,
            "snapshot_inode": self.snapshot_inode,
        }


def _open_source(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return os.open(path, flags)


def _stream_to_snapshot(source_stream: BinaryIO, target: Path, chunk_size: int):
    """Copy one stream into an exclusive file while hashing the exact bytes."""
    sha256 = hashlib.sha256()
    sha3 = hashlib.sha3_256()
    size = 0
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as target_stream:
            while True:
                chunk = source_stream.read(chunk_size)
                if not chunk:
                    break
                written = target_stream.write(chunk)
                if written != len(chunk):
                    raise IOError("Incomplete write while creating verified snapshot")
                sha256.update(chunk)
                sha3.update(chunk)
                size += len(chunk)
            target_stream.flush()
            os.fsync(fd)
    except Exception:
        os.close(fd)
        fd = None
        try:
            target.chmod(stat.S_IWUSR | stat.S_IRUSR)
            target.unlink()
        except OSError:
            pass
        raise
    finally:
        if fd is not None:
            os.close(fd)
    return size, sha256.hexdigest(), sha3.hexdigest()


def _independently_verify_snapshot(target: Path, size: int, sha256_hex: str, sha3_hex: str, chunk_size: int):
    sha256, sha3, verified_size = hashlib.sha256(), hashlib.sha3_256(), 0
    with target.open("rb") as check:
        while chunk := check.read(chunk_size):
            sha256.update(chunk)
            sha3.update(chunk)
            verified_size += len(chunk)
    if (verified_size != size or sha256.hexdigest() != sha256_hex
            or sha3.hexdigest() != sha3_hex):
        raise IOError("Completed snapshot failed independent reopen verification")


def create_verified_snapshot(
    source_path: Union[str, Path],
    snapshot_dir: Union[str, Path],
    *,
    expected_sha256: Optional[str] = None,
    expected_sha3_256: Optional[str] = None,
    expected_size: Optional[int] = None,
    chunk_size: int = 1024 * 1024,
) -> VerifiedSnapshot:
    """Stream one opened source handle to a unique snapshot and verify its bytes.

    Read-only file permissions are an application-level guard only; a privileged
    administrator can still alter files. Consumers must use the registered,
    separately WORM-stored copy and verify its digest before use.
    """
    source = Path(source_path)
    directory = Path(snapshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        path_stat = source.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"Cannot safely open evidence source: {source}") from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise ValueError("Evidence snapshot source cannot be a symbolic link")
    snap_id = uuid.uuid4().hex
    target = directory / f"{snap_id}.snapshot"
    src_fd = _open_source(source)
    dst_fd = None
    created = False
    try:
        before = os.fstat(src_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Evidence snapshot source must be a regular file")
        if (before.st_dev, before.st_ino) != (path_stat.st_dev, path_stat.st_ino):
            raise IOError("Evidence source path changed while it was being opened")
        with os.fdopen(src_fd, "rb", closefd=False) as source_stream:
            size, sha256_hex, sha3_hex = _stream_to_snapshot(source_stream, target, chunk_size)
        created = True
        after = os.fstat(src_fd)
        stable_attrs = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, k) != getattr(after, k) for k in stable_attrs):
            raise IOError("Evidence source changed while snapshot was being created")
        if size != before.st_size:
            raise IOError("Snapshot byte count does not match opened source size")
        if expected_size is not None and size != expected_size:
            raise IOError("Snapshot size does not match registered intake size")
        if expected_sha256 and sha256_hex.lower() != expected_sha256.lower():
            raise IOError("Snapshot SHA-256 hash mismatch: does not match registered intake hash")
        if expected_sha3_256 and sha3_hex.lower() != expected_sha3_256.lower():
            raise IOError("Snapshot SHA3-256 hash mismatch: does not match registered intake hash")

        os.chmod(target, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.close(src_fd)
        src_fd = -1

        # Reopen and independently verify the completed snapshot.
        _independently_verify_snapshot(target, size, sha256_hex, sha3_hex, chunk_size)
        snap_stat = target.stat()
        return VerifiedSnapshot(
            snapshot_id=snap_id,
            path=target,
            size_bytes=size,
            sha256=sha256_hex,
            sha3_256=sha3_hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_device=before.st_dev,
            source_inode=before.st_ino,
            source_mtime_ns=before.st_mtime_ns,
            snapshot_device=snap_stat.st_dev,
            snapshot_inode=snap_stat.st_ino,
        )
    except Exception:
        if dst_fd is not None:
            try:
                os.close(dst_fd)
            except OSError:
                pass
            dst_fd = None
        if created:
            try:
                target.chmod(stat.S_IWUSR | stat.S_IRUSR)
                target.unlink()
            except OSError:
                pass
        raise
    finally:
        if dst_fd is not None:
            os.close(dst_fd)
        if src_fd >= 0:
            os.close(src_fd)


def create_verified_snapshot_from_stream(
    source_stream: BinaryIO,
    snapshot_dir: Union[str, Path],
    *,
    expected_sha256: Optional[str] = None,
    expected_sha3_256: Optional[str] = None,
    expected_size: Optional[int] = None,
    chunk_size: int = 1024 * 1024,
) -> VerifiedSnapshot:
    """Create and independently verify a local snapshot from a remote stream.

    The caller owns and must close source_stream. Remote source filesystem
    attributes are unavailable and are represented as None in the result.
    """
    directory = Path(snapshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    snap_id = uuid.uuid4().hex
    target = directory / f"{snap_id}.snapshot"
    created = False
    try:
        size, sha256_hex, sha3_hex = _stream_to_snapshot(source_stream, target, chunk_size)
        created = True
        if expected_size is not None and size != expected_size:
            raise IOError("Snapshot size does not match registered object size")
        if expected_sha256 and sha256_hex.lower() != expected_sha256.lower():
            raise IOError("Snapshot SHA-256 hash mismatch: does not match registered object hash")
        if expected_sha3_256 and sha3_hex.lower() != expected_sha3_256.lower():
            raise IOError("Snapshot SHA3-256 hash mismatch: does not match registered object hash")
        os.chmod(target, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        _independently_verify_snapshot(target, size, sha256_hex, sha3_hex, chunk_size)
        snap_stat = target.stat()
        return VerifiedSnapshot(
            snapshot_id=snap_id,
            path=target,
            size_bytes=size,
            sha256=sha256_hex,
            sha3_256=sha3_hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            source_device=None,
            source_inode=None,
            source_mtime_ns=None,
            snapshot_device=snap_stat.st_dev,
            snapshot_inode=snap_stat.st_ino,
        )
    except Exception:
        if created:
            try:
                target.chmod(stat.S_IWUSR | stat.S_IRUSR)
                target.unlink()
            except OSError:
                pass
        raise


def verify_snapshot(snapshot: VerifiedSnapshot) -> bool:
    """Re-open a snapshot and verify its recorded size and both digests."""
    sha256, sha3, size = hashlib.sha256(), hashlib.sha3_256(), 0
    try:
        with snapshot.path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                sha256.update(chunk)
                sha3.update(chunk)
                size += len(chunk)
        current = snapshot.path.stat()
    except OSError:
        return False
    return (
        size == snapshot.size_bytes
        and sha256.hexdigest() == snapshot.sha256
        and sha3.hexdigest() == snapshot.sha3_256
        and current.st_dev == snapshot.snapshot_device
        and current.st_ino == snapshot.snapshot_inode
    )
