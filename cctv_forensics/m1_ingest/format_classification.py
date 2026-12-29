"""Content-based format triage for M1.

This module deliberately separates content identification from decoding. A
positive signature only identifies a candidate; M1 promotes standard media to
SUPPORTED only after its existing probe and decode preflight complete.
Opaque vendor samples are recognized only by exact baseline SHA-256 and remain
unsupported. Their fingerprints do not claim support for other files in a
vendor family.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader


def _annex_b_nal_inventory(data: bytes, *, hevc: bool = False) -> Dict[str, Any]:
    """Parse a bounded Annex-B prefix; recognition alone does not prove decoding."""
    starts = []
    index = 0
    while index < len(data) - 3:
        if data[index:index + 4] == b"\x00\x00\x00\x01":
            starts.append((index, 4))
            index += 4
        elif data[index:index + 3] == b"\x00\x00\x01":
            starts.append((index, 3))
            index += 3
        else:
            index += 1
    nal_types = []
    for start, prefix_size in starts:
        at = start + prefix_size
        if at >= len(data) or data[at] & 0x80:
            continue
        if hevc:
            if at + 1 >= len(data) or not (data[at + 1] & 0x07):
                continue
            nal_type = (data[at] >> 1) & 0x3f
            if nal_type <= 40:
                nal_types.append(nal_type)
        else:
            nal_type = data[at] & 0x1f
            if 1 <= nal_type <= 23:
                nal_types.append(nal_type)
    return {
        "start_codes": len(starts),
        "starts_at_beginning": bool(starts and starts[0][0] <= 3),
        "nal_types": nal_types,
        "has_parameter_sets": ({32, 33, 34}.issubset(nal_types) if hevc else {7, 8}.issubset(nal_types)),
        "has_vcl": (any(value in {0, 1, 2, 3, 4, 5, 19, 20, 21} for value in nal_types)
                    if hevc else any(value in {1, 2, 3, 4, 5} for value in nal_types)),
    }


# Exact acquired specimens only. These hashes are evidence identities from the
# B-06 baseline, not generalized vendor-format signatures.
_KNOWN_OPAQUE_SAMPLES = {
    "ee3961f0221ed0bb6277c176ccee1a1ad3fa2ac6dffd447311929120c6f540d4": {
        "format_id": "DXA_SAMPLE",
        "reason": "Exact B-06 DXA candidate fingerprint; no approved decoder is available.",
        "vendor_attribution": "Bosch claim appears in accompanying source note; not independently verified.",
    },
    "f71fb105c77ef7ba40f837177a3c8c6d1d5f5691952b4b6149e7870ac6210406": {
        "format_id": "DYNACOLOR_SAMPLE",
        "reason": "Exact B-06 DynaColor candidate fingerprint; no approved decoder is available.",
        "vendor_attribution": "Accompanying descriptor calls this a proprietary surveillance container; device model unknown.",
    },
    "5acf1c5d94f3b67220abbdc6158bb84916b48b3670f8a6b1913f32231a6cc7df": {
        "format_id": "VVF_SAMPLE",
        "reason": "Exact B-06 VVF candidate fingerprint; structure and decoder are not validated.",
        "vendor_attribution": "Unverified legacy-format label from dataset inventory.",
    },
    "28794b0cfa65a95ba8c228757ddcf35b799515b80e3fad71ecfa98ca8162ef32": {
        "format_id": "AJP_SAMPLE_CANDIDATE",
        "reason": "Exact B-06 AJP-labeled specimen fingerprint; no generic AJP signature or authorized decoder has been validated.",
        "vendor_attribution": "AJP label comes from the acquired sample inventory only; format attribution is not independently established.",
    },
}

def _assessment(
    status: str,
    format_id: str,
    recognition_method: str,
    reason: str,
    *,
    vendor_attribution: str = "Not established",
) -> Dict[str, Any]:
    return {
        "schema": "ps09.format-assessment.v1",
        "status": status,
        "format_id": format_id,
        "recognition_method": recognition_method,
        "reason": reason,
        "vendor_attribution": vendor_attribution,
        "decoder_status": "NOT_ATTEMPTED",
    }


def classify_evidence_format(
    file_path: Union[str, Path],
    *,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify known media from bounded content checks and verified identity.

    Returns ``SUPPORTED_CANDIDATE`` for standard containers that must still
    pass M1's normal probe/decode path; ``RECOGNIZED_NOT_SUPPORTED`` for known
    but unavailable processing paths; ``MALFORMED_OR_CORRUPT`` for truncated
    recognizable headers; and ``UNKNOWN_FORMAT`` otherwise.
    """
    path = Path(file_path)
    size = path.stat().st_size
    if size == 0:
        return _assessment("MALFORMED_OR_CORRUPT", "EMPTY", "file_size", "Evidence file is empty.")

    # read_prefix verifies the expected digest when supplied and avoids reading
    # the entire media file just to inspect its header.
    head = EvidenceReader().read_prefix(path, 512, expected_sha256)
    digest = expected_sha256.lower() if expected_sha256 else None

    if head.startswith(b"DHAV"):
        if size < 16 or len(head) < 16:
            return _assessment("MALFORMED_OR_CORRUPT", "DHAV", "signature:DHAV", "Truncated DHAV header.")
        return _assessment(
            "SUPPORTED_CANDIDATE", "DHAV", "signature:DHAV", 
            "DHAV header detected; success requires the configured FFmpeg probe and frame decode preflight.",
            vendor_attribution="Dahua-family attribution is probable from the sample source; device/model not established.",
        )

    # ISO Base Media File Format: validate the initial box marker and length.
    if len(head) >= 8 and head[4:8] == b"ftyp":
        box_size = int.from_bytes(head[:4], "big")
        if box_size == 1:
            extended_size = int.from_bytes(head[8:16], "big") if len(head) >= 16 else 0
            if len(head) < 16 or extended_size < 16 or extended_size > size:
                return _assessment("MALFORMED_OR_CORRUPT", "ISO_BMFF", "box:ftyp", "Invalid or truncated extended ftyp box.")
        elif box_size < 16 or box_size >= size:
            return _assessment("MALFORMED_OR_CORRUPT", "ISO_BMFF", "box:ftyp", "Invalid ftyp box length.")
        return _assessment("SUPPORTED_CANDIDATE", "ISO_BMFF", "box:ftyp", "ISO BMFF/MP4-family header detected; codec and streams require probing.")
    if len(head) < 8 and len(head) >= 4 and head[-4:] == b"ftyp":
        return _assessment("MALFORMED_OR_CORRUPT", "ISO_BMFF", "box:ftyp", "Truncated ftyp box header.")

    if head.startswith(b"RIFF"):
        if len(head) < 12:
            return _assessment("MALFORMED_OR_CORRUPT", "AVI", "riff_header", "Truncated RIFF header.")
        if head[8:12] == b"AVI ":
            riff_size = int.from_bytes(head[4:8], "little")
            if riff_size < 4:
                return _assessment("MALFORMED_OR_CORRUPT", "AVI", "riff_header", "Invalid AVI RIFF length.")
            return _assessment("SUPPORTED_CANDIDATE", "AVI", "signature:RIFF/AVI ", "AVI container signature detected; codec/timing require probing.")

    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return _assessment("SUPPORTED_CANDIDATE", "MATROSKA_EBML", "signature:EBML", "Matroska/EBML header detected; streams require probing.")

    # MPEG-TS sync byte at the first packet position. This recognizes a
    # standard container used by the generated Track A fixtures.
    if len(head) >= 377 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return _assessment("SUPPORTED_CANDIDATE", "MPEG_TS", "packet_sync:0x47", "MPEG transport-stream sync pattern detected; streams require probing.")

    # Exact known opaque specimens take precedence over incidental start-code
    # byte patterns inside proprietary containers.
    if digest is None:
        # Exact specimen fingerprints are content identities. The production
        # intake supplies the snapshot digest and avoids a second full-file
        # read; standalone callers compute it incrementally through the shared
        # evidence hashing utility rather than consulting the filename.
        digest = EvidenceReader.hash_file_dual(path)[0]
    if digest in _KNOWN_OPAQUE_SAMPLES:
        item = _KNOWN_OPAQUE_SAMPLES[digest]
        assessment = _assessment(
            "RECOGNIZED_NOT_SUPPORTED", item["format_id"], "exact_known_sample_sha256",
            item["reason"], vendor_attribution=item["vendor_attribution"],
        )
        assessment["source_sha256"] = digest
        assessment["identity_scope"] = "exact_sample_only"
        return assessment

    # Annex-B elementary streams are recognized from NAL structure, not their
    # suffix. Both H.264 and H.265/HEVC remain candidates until FFprobe and full
    # frame-to-packet decode succeed in IntakeService. Conflicting H.264+HEVC
    # parameter sets in the same bounded prefix are rejected as ambiguous.
    h264_nals = _annex_b_nal_inventory(head)
    hevc_nals = _annex_b_nal_inventory(head, hevc=True)
    if (
        (h264_nals["starts_at_beginning"] or hevc_nals["starts_at_beginning"])
        and h264_nals["has_parameter_sets"]
        and hevc_nals["has_parameter_sets"]
    ):
        return _assessment(
            "MALFORMED_OR_CORRUPT",
            "ANNEX_B_AMBIGUOUS",
            "annex_b_ambiguous_parameter_sets",
            "Annex-B prefix contains conflicting H.264 and HEVC parameter sets; stream format is ambiguous.",
        )
    if hevc_nals["starts_at_beginning"] and hevc_nals["has_parameter_sets"]:
        return _assessment(
            "SUPPORTED_CANDIDATE",
            "RAW_HEVC",
            "annex_b_hevc_nal_structure",
            "Annex-B H.265/HEVC VPS/SPS/PPS detected; VCL decoding and complete M1 acceptance require FFprobe and full decode.",
        )
    if h264_nals["starts_at_beginning"]:
        if not h264_nals["has_parameter_sets"]:
            if size > len(head):
                return _assessment(
                    "RECOGNIZED_NOT_SUPPORTED", "ANNEX_B_ELEMENTARY_STREAM", "annex_b_bounded_nal_structure",
                    "Annex-B stream detected, but required H.264 parameter sets are not established in the bounded header; Tier B timestamp reconstruction/stream validation remains unsupported.",
                )
            return _assessment(
                "MALFORMED_OR_CORRUPT", "ANNEX_B", "annex_b_nal_structure",
                "Annex-B prefix lacks plausible H.264 SPS and PPS parameter sets.",
            )
        return _assessment(
            "SUPPORTED_CANDIDATE", "RAW_H264", "annex_b_h264_nal_structure",
            "Annex-B H.264 SPS/PPS detected; VCL decoding and complete M1 acceptance require FFprobe and full decode.",
        )

    if head.startswith(b" XGV"):
        assessment = _assessment(
            "RECOGNIZED_NOT_SUPPORTED", "VGZ_CANDIDATE", "signature:space-XGV", 
            "Observed VGZ sample signature detected; no validated decoder is available.",
            vendor_attribution="DigitalVDO label is based on the B-06 dataset candidate record; model unverified.",
        )
        assessment["source_sha256"] = digest
        assessment["identity_scope"] = "signature_candidate"
        return assessment

    # The AJP candidate has no validated structural signature or decoder. Its
    # extension is intentionally ignored; it remains UNKNOWN_FORMAT.
    return _assessment("UNKNOWN_FORMAT", "UNKNOWN", "none", "No supported structural signature or known sample fingerprint.")
