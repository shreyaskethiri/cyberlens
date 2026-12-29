"""Cooperative read-only dataset policy for standalone M4 experiments.

This protects M4-managed output APIs from writing under the registered source
tree. It is not an OS permission boundary and does not resist a privileged user
or a concurrent filesystem redirection attack.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path, PurePosixPath


class DatasetPolicyError(ValueError):
    """Raised when an experiment would write into the source dataset."""


def _regular_files(root: Path) -> list[Path]:
    """Enumerate all regular files, refusing symlinks and reparse-like links."""
    result: list[Path] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        for dirname in list(dirnames):
            child = current / dirname
            if child.is_symlink() or (hasattr(child, "is_junction") and child.is_junction()):
                raise DatasetPolicyError(f"dataset contains a symlink directory: {child.relative_to(root)}")
        dirnames.sort()
        for filename in sorted(filenames):
            child = current / filename
            if child.is_symlink() or not child.is_file():
                raise DatasetPolicyError(f"dataset contains a non-regular or symlink file: {child.relative_to(root)}")
            result.append(child)
    return result


def _hash_stable_file(path: Path) -> tuple[int, str]:
    """Stream hash and reject ordinary size/mtime changes during the read."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
        after = os.fstat(source.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != after.st_size:
        raise DatasetPolicyError(f"file changed while hashing: {path.name}")
    return size, digest.hexdigest()


def create_dataset_inventory(dataset_root: Path, manifest_path: Path) -> dict[str, object]:
    """Create a full SHA-256 inventory outside dataset_root, without overwriting."""
    root = Path(dataset_root).resolve(strict=True)
    output = ensure_output_outside_dataset(root, Path(manifest_path))
    files: list[dict[str, object]] = []
    for path in _regular_files(root):
        size, sha256 = _hash_stable_file(path)
        files.append({"path": path.relative_to(root).as_posix(), "size_bytes": size, "sha256": sha256})
    inventory: dict[str, object] = {
        "schema_version": 1,
        "algorithm": "sha256",
        "dataset_label": root.name,
        "created_date": date.today().isoformat(),
        "file_count": len(files),
        "excluded_paths": [],
        "files": files,
        "provenance_note": "Point-in-time local baseline; not independently authenticated publisher provenance.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            created = True
            json.dump(inventory, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        if created:
            output.unlink(missing_ok=True)
        raise
    return inventory


def verify_dataset_inventory(dataset_root: Path, manifest_path: Path) -> dict[str, object]:
    """Verify complete file-set equality and SHA-256 values from an external JSON inventory."""
    root = Path(dataset_root).resolve(strict=True)
    manifest = Path(manifest_path).resolve(strict=True)
    try:
        manifest.relative_to(root)
    except ValueError:
        pass
    else:
        raise DatasetPolicyError("dataset inventory manifest must be outside the dataset")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetPolicyError("dataset inventory manifest cannot be read") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1 or data.get("algorithm") != "sha256":
        raise DatasetPolicyError("unsupported dataset inventory schema or hash algorithm")
    if data.get("excluded_paths") != []:
        raise DatasetPolicyError("dataset inventory exclusions are not permitted")
    entries = data.get("files")
    if not isinstance(entries, list) or data.get("file_count") != len(entries):
        raise DatasetPolicyError("dataset inventory file list is malformed")
    expected: dict[str, tuple[int, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise DatasetPolicyError("dataset inventory entry is malformed")
        name, size, digest = entry.get("path"), entry.get("size_bytes"), entry.get("sha256")
        if (not isinstance(name, str) or "\\" in name or PurePosixPath(name).is_absolute()
                or any(part in {"", ".", ".."} for part in PurePosixPath(name).parts)
                or not isinstance(size, int) or size < 0
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise DatasetPolicyError("dataset inventory entry contains invalid path, size, or digest")
        if name in expected:
            raise DatasetPolicyError("dataset inventory contains duplicate paths")
        expected[name] = (size, digest)

    actual_paths = _regular_files(root)
    actual = {p.relative_to(root).as_posix(): p for p in actual_paths}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise DatasetPolicyError(f"dataset file set differs from inventory (missing={len(missing)}, extra={len(extra)})")
    for name, path in actual.items():
        size, digest = _hash_stable_file(path)
        expected_size, expected_digest = expected[name]
        if size != expected_size or digest != expected_digest:
            raise DatasetPolicyError(f"dataset inventory mismatch: {name}")
    return {"file_count": len(actual), "verified": True}


def _resolved(path: Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def ensure_output_outside_dataset(dataset_root: Path, output_path: Path) -> Path:
    """Return resolved output path, rejecting any path inside the dataset.

    Resolving existing symlink/junction components catches ordinary redirects;
    this function does not claim race-resistant handle-based path resolution.
    """
    root = _resolved(Path(dataset_root))
    output = _resolved(Path(output_path))
    try:
        output.relative_to(root)
    except ValueError:
        return output
    raise DatasetPolicyError("experiment output must be outside the source dataset")


def open_experiment_output(dataset_root: Path, output_path: Path, mode: str = "wb"):
    """Open an experiment output only after enforcing the dataset boundary."""
    if not any(flag in mode for flag in ("w", "a", "x", "+")):
        raise ValueError("open_experiment_output requires a write-capable mode")
    safe_path = ensure_output_outside_dataset(dataset_root, output_path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    return safe_path.open(mode)


def verify_sha256sums(dataset_root: Path, checksum_file: Path | None = None) -> list[dict[str, object]]:
    """Verify every SHA-256 entry in the dataset's SHA256SUMS file.

    Entries must be simple relative filenames and regular, non-symlink files
    beneath dataset_root. Hashes are streamed. The returned match is integrity
    against this checksum list, not independent proof of provenance.
    """
    root = Path(dataset_root).resolve(strict=True)
    manifest = Path(checksum_file) if checksum_file else root / "SHA256SUMS"
    entries: list[tuple[str, str]] = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})[ \t]+[*]?([^/\\]+)", line)
        if not match:
            raise DatasetPolicyError(f"invalid checksum entry at line {line_number}")
        entries.append((match.group(2), match.group(1).lower()))
    if not entries:
        raise DatasetPolicyError("checksum manifest is empty")

    results: list[dict[str, object]] = []
    for name, expected in entries:
        candidate = root / name
        if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()) or not candidate.is_file():
            raise DatasetPolicyError(f"checksum target is missing, non-file, or symlink: {name}")
        resolved = candidate.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise DatasetPolicyError(f"checksum target escapes dataset root: {name}") from exc
        digest = hashlib.sha256()
        size = 0
        with candidate.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
        actual = digest.hexdigest()
        results.append({"path": name, "size_bytes": size, "expected_sha256": expected,
                        "actual_sha256": actual, "matches": actual == expected})
    return results


def verify_dataset_for_run(dataset_root: Path, checksum_file: Path | None = None):
    """Fail closed unless every manifest-listed source file matches.

    M4 experiment entry points must call this before reading dataset inputs.
    The checksum list itself is co-located and unsigned, so this is change
    detection relative to the checked-in manifest, not provenance validation.
    """
    if checksum_file is not None:
        manifest = Path(checksum_file)
    else:
        root = Path(dataset_root).resolve(strict=True)
        is_songdo = root.name.lower() == "songdo" and tuple(part.lower() for part in root.parts[-2:]) == ("data", "songdo")
        if is_songdo:
            manifest = Path(__file__).resolve().parents[1] / "reports" / "m4_standalone" / "songdo_sha256_inventory.json"
            if not manifest.is_file():
                raise DatasetPolicyError("complete Songdo SHA-256 inventory is required before a run")
        else:
            manifest = root / "SHA256SUMS"
    if manifest.suffix.lower() == ".json":
        return verify_dataset_inventory(dataset_root, manifest)
    results = verify_sha256sums(dataset_root, manifest)
    mismatches = [str(result["path"]) for result in results if not result["matches"]]
    if mismatches:
        raise DatasetPolicyError("dataset checksum mismatch: " + ", ".join(mismatches))
    return results
