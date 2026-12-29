"""Read entry point for stored evidence; verify bytes before exposing a decode handle."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import tempfile
from typing import Union, Optional

import cv2

from cctv_forensics.m2_integrity.storage import create_storage_backend
from cctv_forensics.m2_integrity.evidence_snapshot import create_verified_snapshot


def is_s3_uri(value: Union[str, Path]) -> bool:
    return isinstance(value, str) and value.startswith("s3://")


@contextmanager
def verified_snapshot_path(
    storage_path: Union[str, Path], expected_sha256: str,
    expected_sha3_256: Optional[str] = None,
    expected_size: Optional[int] = None,
    *, storage=None,
):
    """Yield a local path containing bytes bound to registered evidence digests."""
    tempdir = tempfile.TemporaryDirectory(prefix="cctv-verified-input-")
    try:
        reader = EvidenceReader(storage)
        if is_s3_uri(storage_path):
            download = getattr(reader.storage, "download_verified_snapshot", None)
            if download is None:
                raise ValueError("S3 evidence URI requires the configured S3 storage backend")
            snapshot = download(
                storage_path,
                tempdir.name,
                expected_sha256=expected_sha256,
                expected_sha3_256=expected_sha3_256,
                expected_size=expected_size,
            )
        else:
            snapshot = create_verified_snapshot(
                storage_path,
                tempdir.name,
                expected_sha256=expected_sha256,
                expected_sha3_256=expected_sha3_256,
                expected_size=expected_size,
            )
        yield snapshot.path
    finally:
        for child in Path(tempdir.name).glob("*"):
            try:
                child.chmod(0o600)
            except OSError:
                pass
        tempdir.cleanup()


class VerifiedVideoCapture:
    """OpenCV capture backed by a verified temporary byte snapshot."""
    def __init__(self, capture, temporary_directory):
        self._capture = capture
        self._temporary_directory = temporary_directory
        self._released = False

    def __getattr__(self, name):
        return getattr(self._capture, name)

    def release(self):
        if not self._released:
            self._capture.release()
            for child in Path(self._temporary_directory.name).glob("*"):
                try:
                    child.chmod(0o600)
                except OSError:
                    pass
            self._temporary_directory.cleanup()
            self._released = True

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class EvidenceReader:
    def __init__(self, storage=None):
        self.storage = storage or create_storage_backend()

    def verify_path(self, storage_path: Union[str, Path], expected_sha256: str) -> Union[str, Path]:
        if is_s3_uri(storage_path):
            try:
                valid = self.storage.verify_on_read(str(storage_path), expected_sha256)
            except Exception as exc:
                raise IOError("Evidence object verify-on-read failed") from exc
            if not valid:
                raise IOError("Evidence object verify-on-read hash mismatch")
            return str(storage_path)
        path = Path(storage_path)
        if not path.is_file():
            raise FileNotFoundError(f"Evidence file not found: {path}")
        try:
            valid = self.storage.verify_on_read(path, expected_sha256)
        except Exception as exc:
            raise IOError(f"Evidence verify-on-read failed for {path}: {exc}") from exc
        if not valid:
            raise IOError(f"Evidence verify-on-read hash mismatch: {path}")
        return path

    @contextmanager
    def open_binary(self, storage_path: Union[str, Path], expected_sha256: str = None):
        """Open bytes through the reader, verifying stored evidence when a digest is supplied."""
        if is_s3_uri(storage_path):
            if not expected_sha256:
                raise ValueError("A registered SHA-256 is required before reading an S3 evidence URI")
            with verified_snapshot_path(
                storage_path,
                expected_sha256,
                storage=self.storage,
            ) as snapshot_path:
                with snapshot_path.open("rb") as stream:
                    yield stream
            return
        path = Path(storage_path)
        if not path.is_file():
            raise FileNotFoundError(f"Evidence file not found: {path}")
        with path.open("rb") as stream:
            if expected_sha256 is not None:
                digest = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                if digest.hexdigest().lower() != expected_sha256.lower():
                    raise IOError(f"Evidence verify-on-read hash mismatch: {path}")
                stream.seek(0)
            yield stream

    def read_prefix(
        self,
        storage_path: Union[str, Path],
        length: int,
        expected_sha256: str = None,
    ) -> bytes:
        with self.open_binary(storage_path, expected_sha256) as stream:
            return stream.read(length)

    @staticmethod
    def hash_file_dual(storage_path: Union[str, Path], chunk_size: int = 1024 * 1024, storage=None):
        """Return SHA-256 and SHA3-256 while opening the path through this reader."""
        sha256 = hashlib.sha256()
        sha3_256 = hashlib.sha3_256()
        reader = EvidenceReader(storage)
        with reader.open_binary(storage_path) as stream:
            while chunk := stream.read(chunk_size):
                sha256.update(chunk)
                sha3_256.update(chunk)
        return sha256.hexdigest(), sha3_256.hexdigest()

    def open_video(self, storage_path: Union[str, Path], expected_sha256: str):
        tempdir = tempfile.TemporaryDirectory(prefix="cctv-verified-decode-")
        try:
            snapshot = create_verified_snapshot(
                storage_path, tempdir.name, expected_sha256=expected_sha256,
            ) if not is_s3_uri(storage_path) else self.storage.download_verified_snapshot(
                storage_path,
                tempdir.name,
                expected_sha256=expected_sha256,
            )
            capture = cv2.VideoCapture(str(snapshot.path))
        except Exception:
            for child in Path(tempdir.name).glob("*"):
                try:
                    child.chmod(0o600)
                except OSError:
                    pass
            tempdir.cleanup()
            raise
        if not capture.isOpened():
            capture.release()
            for child in Path(tempdir.name).glob("*"):
                try:
                    child.chmod(0o600)
                except OSError:
                    pass
            tempdir.cleanup()
            raise IOError(f"Verified evidence snapshot could not be opened by the decoder: {storage_path}")
        return VerifiedVideoCapture(capture, tempdir)
