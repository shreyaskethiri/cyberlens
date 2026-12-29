"""Verify signed packet byte ranges and the complete registered evidence stream."""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List

from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, is_s3_uri, verified_snapshot_path


_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _invalid(index: int, reason: str, **details) -> Dict[str, Any]:
    return {
        "is_valid": False,
        "failure_type": "PACKET_RANGES_INVALID",
        "first_failing_index": index,
        "reason": reason,
        "localization": {"kind": "structural", "index": index},
        "all_failures": [{"failure_type": "PACKET_RANGES_INVALID", "reason": reason}],
        **details,
    }


def _validate_ranges(packet_ranges: Any, file_size: int, current_digest_mismatch: bool = False):
    if not isinstance(packet_ranges, list) or not packet_ranges:
        return None, {
            "is_valid": False,
            "failure_type": "PACKET_RANGES_MISSING",
            "reason": "Signed packet byte ranges are missing or empty.",
            "localization": {"kind": "structural"},
            "all_failures": [{"failure_type": "PACKET_RANGES_MISSING", "reason": "Signed packet byte ranges are missing or empty."}],
        }
    # Disjoint, non-empty ranges cannot outnumber bytes in the file. This bound
    # rejects impossible/pathological manifests without an arbitrary frame cap.
    if len(packet_ranges) > file_size:
        return None, _invalid(0, "Packet range count exceeds the maximum possible for this file size.")

    normalized = []
    for expected_index, packet in enumerate(packet_ranges):
        if not isinstance(packet, dict):
            return None, _invalid(expected_index, f"Signed packet range {expected_index} must be an object.")
        index, offset, size, pts = (packet.get(k) for k in ("frame_index", "packet_offset", "packet_size", "pts"))
        digest = packet.get("packet_hash")
        # bool is an int subclass in Python; reject it to avoid ambiguous JSON values.
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (index, offset, size, pts)):
            return None, _invalid(expected_index, f"Signed packet range {expected_index} has non-integer fields.")
        if index != expected_index:
            return None, _invalid(expected_index, f"Signed packet range {expected_index} has an invalid frame index.")
        if offset < 0 or size <= 0:
            return None, _invalid(expected_index, f"Signed packet range {expected_index} has a negative offset or non-positive size.")
        if offset > file_size or size > file_size - offset:
            if current_digest_mismatch:
                return None, {
                    "is_valid": False,
                    "failure_type": "FILE_HASH_MISMATCH",
                    "file_hash_mismatch": True,
                    "first_failing_index": expected_index,
                    "first_differing_packet_offset": None,
                    "expected_packet_size": size,
                    "first_missing_byte_offset": None,
                    "packet_mismatch_count": 1,
                    "localization": {"kind": "packet", "index": expected_index, "offset": offset, "size": size},
                    "all_failures": [{"failure_type": "FILE_HASH_MISMATCH", "localization": {"kind": "packet", "index": expected_index, "offset": offset, "size": size}}],
                    "reason": f"Evidence is shorter than signed packet range {expected_index}.",
                }
            return None, _invalid(expected_index, f"Signed packet range {expected_index} exceeds the evidence file length.")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            return None, _invalid(expected_index, f"Signed packet range {expected_index} has an invalid SHA-256 digest.")
        normalized.append({"index": index, "offset": offset, "size": size, "hash": digest.lower()})

    by_offset = sorted(normalized, key=lambda row: (row["offset"], row["size"]))
    previous_end = 0
    for row in by_offset:
        if row["offset"] < previous_end:
            return None, _invalid(row["index"], "Signed packet ranges overlap.", first_differing_packet_offset=row["offset"])
        previous_end = row["offset"] + row["size"]

    gaps = []
    cursor = 0
    for row in by_offset:
        if cursor < row["offset"]:
            gaps.append({"start_offset": cursor, "end_offset_exclusive": row["offset"]})
        cursor = row["offset"] + row["size"]
    if cursor < file_size:
        gaps.append({"start_offset": cursor, "end_offset_exclusive": file_size})
    return (normalized, gaps), None


def verify_packet_ranges(
    video_path: str | Path,
    packet_ranges: Any,
    expected_sha256: str = None,
    expected_sha3_256: str = None,
) -> Dict[str, Any]:
    """Check packet digests and, when registered digests are supplied, full bytes.

    A full-file mismatch with matching packet ranges is localized only to the
    complement of declared packet ranges. These are candidate unclassified
    regions, not an assertion of the exact changed byte or its semantic type.
    """
    if is_s3_uri(video_path):
        if not expected_sha256:
            return {
                "is_valid": False,
                "failure_type": "EXPECTED_DIGEST_MISSING",
                "reason": "A registered SHA-256 is required before reading an S3 evidence URI.",
            }
        reader = EvidenceReader()
        try:
            with verified_snapshot_path(
                video_path,
                expected_sha256,
                expected_sha3_256,
                storage=reader.storage,
            ) as snapshot_path:
                return verify_packet_ranges(
                    snapshot_path,
                    packet_ranges,
                    expected_sha256=expected_sha256,
                    expected_sha3_256=expected_sha3_256,
                )
        except Exception:
            return {
                "is_valid": False,
                "failure_type": "EVIDENCE_READ_FAILED",
                "reason": "Stored evidence could not be retrieved and verified for packet checking.",
            }

    path = Path(video_path)
    if not path.is_file():
        return {"is_valid": False, "failure_type": "VIDEO_FILE_NOT_FOUND", "reason": f"Raw evidence file is missing: {path}"}

    packet_mismatches: List[Dict[str, Any]] = []
    with EvidenceReader().open_binary(path) as video:
        file_size = video.seek(0, 2)
        actual_file_sha256 = actual_file_sha3_256 = None
        file_hash_mismatch = False
        if expected_sha256 is not None or expected_sha3_256 is not None:
            sha256 = hashlib.sha256()
            sha3 = hashlib.sha3_256()
            video.seek(0)
            while chunk := video.read(1024 * 1024):
                sha256.update(chunk)
                sha3.update(chunk)
            actual_file_sha256, actual_file_sha3_256 = sha256.hexdigest(), sha3.hexdigest()
            sha256_mismatch = expected_sha256 is not None and actual_file_sha256.lower() != expected_sha256.lower()
            sha3_mismatch = expected_sha3_256 is not None and actual_file_sha3_256.lower() != expected_sha3_256.lower()
            file_hash_mismatch = bool(sha256_mismatch or sha3_mismatch)

        validated, error = _validate_ranges(packet_ranges, file_size, file_hash_mismatch)
        if error is not None:
            if file_hash_mismatch and error.get("failure_type") == "PACKET_MISMATCH":
                error["failure_type"] = "FILE_HASH_MISMATCH"
            return error
        normalized, uncovered_ranges = validated

        for row in normalized:
            video.seek(row["offset"])
            packet_bytes = video.read(row["size"])
            actual_hash = hashlib.sha256(packet_bytes).hexdigest()
            if len(packet_bytes) != row["size"] or actual_hash != row["hash"]:
                packet_mismatches.append({
                    "first_failing_index": row["index"],
                    "first_differing_packet_offset": None,
                    "packet_range_offset": row["offset"],
                    "first_missing_byte_offset": None,
                    "expected_packet_hash": row["hash"],
                    "actual_packet_hash": actual_hash,
                    "expected_packet_size": row["size"],
                    "actual_packet_size": len(packet_bytes),
                })

    common = {
        "file_hash_mismatch": file_hash_mismatch,
        "actual_file_sha256": actual_file_sha256,
        "actual_file_sha3_256": actual_file_sha3_256,
        "packet_ranges_checked": len(normalized),
        "packet_mismatch_count": len(packet_mismatches),
        "file_size": file_size,
    }
    if packet_mismatches:
        mismatch = packet_mismatches[0]
        localization = {
            "kind": "packet",
            "index": mismatch["first_failing_index"],
            "offset": mismatch.get("packet_range_offset", mismatch.get("localization_offset", mismatch.get("first_differing_packet_offset"))),
            "size": mismatch["expected_packet_size"],
        }
        failure_type = "FILE_HASH_MISMATCH" if file_hash_mismatch else "PACKET_MISMATCH"
        failures = [{"failure_type": failure_type, "localization": localization}]
        return {
            "is_valid": False,
            "failure_type": failure_type,
            **common,
            **mismatch,
            "localization": localization,
            "all_failures": failures,
            "reason": f"Raw packet bytes differ within signed packet range {mismatch['first_failing_index']}.",
        }
    if file_hash_mismatch:
        if uncovered_ranges:
            first_gap = uncovered_ranges[0]
            localization = {
                "kind": "non_packet",
                "offset": first_gap["start_offset"],
                "size": first_gap["end_offset_exclusive"] - first_gap["start_offset"],
            }
            return {
                "is_valid": False,
                "failure_type": "FILE_HASH_MISMATCH",
                **common,
                "first_failing_index": None,
                "first_differing_packet_offset": None,
                "first_unclassified_offset": uncovered_ranges[0]["start_offset"],
                "unclassified_candidate_ranges": uncovered_ranges,
                "localization": localization,
                "all_failures": [{"failure_type": "FILE_HASH_MISMATCH", "localization": localization}],
                "reason": "Whole-file digest differs while all signed packet ranges match. This is consistent with a discrepancy outside declared packet ranges, but the verifier cannot distinguish changed uncovered bytes from an incorrectly registered whole-file digest. Candidate uncovered ranges are reported; exact changed offsets and semantic byte roles are not inferable from these hashes.",
            }
        return {
            "is_valid": False,
            "failure_type": "FILE_HASH_MISMATCH",
            **common,
            "first_failing_index": None,
            "localization": {"kind": "structural"},
            "all_failures": [{"failure_type": "FILE_HASH_MISMATCH", "localization": {"kind": "structural"}}],
            "reason": "Whole-file digest differs although packet ranges cover the entire file and match; registered digest/range metadata is inconsistent or a cryptographic collision is assumed outside this verifier's ability to localize.",
        }
    return {
        "is_valid": True,
        **common,
        "unclassified_candidate_ranges": uncovered_ranges,
        "reason": "Whole-file digest and all signed packet ranges match." if expected_sha256 is not None or expected_sha3_256 is not None else "All signed packet ranges match; whole-file verification was not requested.",
    }
