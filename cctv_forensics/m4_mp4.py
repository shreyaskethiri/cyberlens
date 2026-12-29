"""Verified local MP4 handoff from an M2 bundle to standalone M4.

This is a Windows prototype path. It leaves the signed bundle and source bytes
untouched, and never represents a simulated timestamp as independent trust.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
from fractions import Fraction
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

try:
    import av
except ImportError:
    av = None

AV_DECODE_ERRORS = (OSError, ValueError) if av is None else (OSError, ValueError, av.error.FFmpegError)

from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.format_probe import probe_video_stream
from cctv_forensics.database.models import AuditLog, EvidenceObject, FrameHash, StreamMetadata
from cctv_forensics.m2_integrity.evidence_reader import verified_snapshot_path
from cctv_forensics.shared.canonical_json import canonical_json_sha256
from cctv_forensics.verifier.standalone_verifier import MAX_BUNDLE_JSON_BYTES, verify_bundle
from m4_standalone.sequence import SequenceResult, process_sequence


# process_sequence retains decoded inputs, rendered frames and validity masks.
# Bound this in-memory prototype; this is not an M4 accuracy threshold.
MAX_SEQUENCE_PIXELS = 80_000_000


@dataclass(frozen=True)
class MP4M4Result:
    source_sha256: str
    codec: str
    verification_verdict: str
    timestamp_trust_status: str
    total_source_frames: int
    start_frame: int
    processed_frames: int
    partial_sequence: bool
    pts_source: str
    sequence: SequenceResult


def bundle_from_intake(intake_result: dict, db) -> dict:
    """Export M1's existing signed manifest, frame rows and case audit chain."""
    if not isinstance(intake_result, dict) or not isinstance(intake_result.get("signed_manifest"), dict):
        raise ValueError("M1 intake result has no signed manifest")
    manifest = intake_result["signed_manifest"]
    evidence_id = intake_result.get("evidence_id")
    if (manifest.get("evidence_id") != evidence_id or
            manifest.get("file_sha256") != intake_result.get("file_sha256")):
        raise ValueError("M1 intake identity differs from its signed manifest")
    rows = db.query(FrameHash).filter_by(evidence_id=evidence_id).order_by(FrameHash.frame_index).all()
    if len(rows) != manifest.get("total_frames"):
        raise ValueError("M1 database frame count differs from the signed manifest")
    packet_ranges = manifest.get("packet_ranges")
    if not isinstance(packet_ranges, list) or len(packet_ranges) != len(rows):
        raise ValueError("M1 signed packet ranges differ from database frame count")
    for index, (row, packet) in enumerate(zip(rows, packet_ranges)):
        if (row.frame_index != index or not isinstance(packet, dict)
                or type(packet.get("packet_offset")) is not int
                or packet["packet_offset"] < 0 or any(
            getattr(row, field) != packet.get(field)
            for field in ("frame_index", "pts", "packet_size", "packet_hash")
        )):
            raise ValueError("M1 database frame differs from signed packet metadata")
    audit_rows = db.query(AuditLog).filter_by(case_id=manifest["case_id"]).order_by(AuditLog.seq).all()
    if not audit_rows:
        raise ValueError("M1 case has no audit chain")
    return {
        "manifest": manifest,
        "frames": [
            {
                "frame_index": row.frame_index, "pts": row.pts, "dts": row.dts,
                "packet_offset": packet["packet_offset"],
                "packet_size": row.packet_size, "packet_hash": row.packet_hash,
                "decoded_hash": row.decoded_hash, "chain_hash": row.chain_hash,
            }
            for row, packet in zip(rows, packet_ranges)
        ],
        "audit_logs": [
            {
                "seq": row.seq, "prev_entry_hash": row.prev_entry_hash,
                "entry_hash": row.entry_hash, "payload": json.loads(row.details_json),
            }
            for row in audit_rows
        ],
    }


def bundle_from_database(db, evidence_id: str) -> tuple[dict, str]:
    """Reconstruct the stored signed M1 bundle for a local evidence record.

    The standalone verifier checks the reconstructed manifest's original
    Ed25519 signature before any processing; missing historical fields fail.
    """
    evidence = db.query(EvidenceObject).filter_by(id=evidence_id).one_or_none()
    metadata = db.query(StreamMetadata).filter_by(evidence_id=evidence_id).one_or_none()
    if evidence is None or evidence.manifest is None or metadata is None:
        raise ValueError("Evidence, manifest or stream metadata is unavailable")
    row = evidence.manifest
    try:
        token = json.loads(row.tsa_token_hex or "{}")
        packet_ranges = json.loads(row.packet_ranges_json or "null")
        retention = json.loads(row.retention_policy_json or "null")
        snapshot = json.loads(row.snapshot_metadata_json or "null")
    except (TypeError, ValueError) as exc:
        raise ValueError("Stored signed-manifest fields are malformed") from exc
    if not isinstance(token, dict) or not isinstance(packet_ranges, list) or not isinstance(retention, dict):
        raise ValueError("Stored signed-manifest fields have invalid types")
    provider = ("SIMULATED" if token.get("is_simulated") is True else
                "TEST_TSA" if token.get("provider_type") == "TEST_TSA" else
                "REAL" if token.get("token_der_b64") else "UNVERIFIED")
    public_pem = row.public_key_pem
    fingerprint = hashlib.sha256(public_pem.strip().encode()).hexdigest()
    manifest = {
        "version": row.version, "evidence_id": evidence.id, "case_id": evidence.case_id,
        "file_sha256": evidence.sha256_hash, "file_sha3_256": evidence.sha3_256_hash,
        "stream_params_hash": canonical_json_sha256({
            "codec": metadata.codec_name, "width": metadata.width,
            "height": metadata.height, "fps": metadata.fps,
            "total_frames": metadata.total_frames, "scan_type": metadata.scan_type,
        }),
        "chain_root": row.chain_root, "merkle_root": row.merkle_root,
        "total_frames": row.total_frames, "pinned_decoder": row.pinned_decoder,
        "retention_policy": retention, "packet_ranges": packet_ranges,
        "signer_fingerprint_sha256": fingerprint, "timestamp_provider": provider,
        "signature_hex": row.signature_hex, "public_key_pem": public_pem,
        "tsa_token": token,
    }
    if row.version == "CCTVFORENSIC-v2":
        if not isinstance(snapshot, dict):
            raise ValueError("Stored v2 snapshot metadata is unavailable")
        manifest["verified_snapshot"] = snapshot
    return bundle_from_intake({
        "signed_manifest": manifest, "evidence_id": evidence.id,
        "file_sha256": evidence.sha256_hash,
    }, db), evidence.storage_path


def process_intake_mp4(intake_result: dict, db, *, trusted_fingerprint: str, **options) -> MP4M4Result:
    """Run the verified local M1/M2-to-M4 handoff from an intake result."""
    bundle = bundle_from_intake(intake_result, db)
    return process_verified_mp4(
        bundle, intake_result["storage_path"], trusted_fingerprint=trusted_fingerprint,
        **options,
    )


def process_verified_mp4(
    bundle: dict,
    source_path: str | Path,
    *,
    trusted_fingerprint: str,
    allow_non_independent_timestamp: bool = False,
    start_frame: int = 0,
    frame_limit: int | None = None,
    infer_foreground: bool = False,
    osd_roi: tuple[int, int, int, int] | None = None,
    osd_roi_source: str | None = None,
) -> MP4M4Result:
    """Verify the entire bundle and decode, then run M4 on the selected prefix.

    ``frame_limit`` is explicit and is reported as partial when it truncates a
    clip. PTS values are observed MP4 presentation times, never camera time.
    No identity transform is substituted for an unreliable M4 estimate.
    """
    if os.name != "nt":
        raise OSError("This MP4-to-M4 prototype is supported on Windows only")
    if not isinstance(trusted_fingerprint, str) or len(trusted_fingerprint) != 64:
        raise ValueError("An explicit trusted signer fingerprint is required")
    if type(allow_non_independent_timestamp) is not bool:
        raise ValueError("Timestamp override must be an explicit boolean")
    if frame_limit is not None and (type(frame_limit) is not int or frame_limit < 2):
        raise ValueError("frame_limit must be at least two frames")
    if type(start_frame) is not int or start_frame < 0:
        raise ValueError("start_frame must be a nonnegative decoded-frame index")
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError("Local evidence file is unavailable")

    verification = verify_bundle(
        bundle, raw_video_path=str(source), trusted_fingerprint=trusted_fingerprint,
    )
    verdict = verification.get("verdict")
    allowed = verdict == "PASS" or (
        allow_non_independent_timestamp and verdict == "TIMESTAMP_NOT_INDEPENDENT"
    )
    if not allowed or verification.get("all_failures"):
        raise ValueError(
            "M2 bundle verification did not authorize processing: "
            f"{verdict}/{verification.get('failure_type')}"
        )

    manifest = bundle["manifest"]
    expected_hash = manifest["file_sha256"]
    expected_sha3 = manifest["file_sha3_256"]
    snapshot_meta = manifest.get("verified_snapshot") or {}
    expected_size = snapshot_meta.get("size_bytes")
    with verified_snapshot_path(source, expected_hash, expected_sha3, expected_size) as snapshot:
        assessment = classify_evidence_format(snapshot, expected_sha256=expected_hash)
        probe = probe_video_stream(snapshot, expected_sha256=expected_hash)
        streams = probe["raw_metadata"]["streams"]
        videos = [row for row in streams if row.get("codec_type") == "video"]
        codec = probe["codec_name"]
        if (assessment["format_id"] != "ISO_BMFF" or codec not in {"h264", "hevc"}
                or len(videos) != 1 or "mp4" not in probe["raw_metadata"]["format"].get("format_name", "").split(",")):
            raise ValueError("Only single-video-stream MP4 with H.264 or H.265 is supported")
        if probe["scan_type"] != "progressive":
            raise ValueError("Interlaced MP4 requires separate field-order handling")

        source_frames = demux_and_decode_video(
            snapshot, expected_sha256=expected_hash, retain_frame_pixels=False,
        )
        signed_frames = bundle["frames"]
        if len(source_frames) != len(signed_frames) or len(source_frames) != probe["total_frames"]:
            raise ValueError("Decoded frame count differs from the verified M1/M2 records")
        for decoded, signed in zip(source_frames, signed_frames):
            if (decoded.frame_index != signed.get("frame_index") or
                    decoded.decoded_hash != signed.get("decoded_hash") or
                    decoded.packet_hash != signed.get("packet_hash") or
                    decoded.pts != signed.get("pts") or decoded.pts_kind != "container"):
                raise ValueError("Decoded frame or container PTS differs from the verified M1/M2 records")

        available = len(source_frames) - start_frame
        selected = available if frame_limit is None else min(frame_limit, available)
        if selected < 2 or selected * probe["width"] * probe["height"] > MAX_SEQUENCE_PIXELS:
            raise ValueError("Selected sequence exceeds the Windows prototype frame or memory bound")
        try:
            time_base = Fraction(videos[0]["time_base"])
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise ValueError("MP4 stream has no usable container PTS time base") from exc
        if time_base <= 0:
            raise ValueError("MP4 stream has an invalid container PTS time base")
        pts = [float(item.pts * time_base) for item in source_frames[start_frame:start_frame + selected]]
        intervals = np.diff(pts)
        if not np.all(np.isfinite(pts)) or not np.all(intervals > 0):
            raise ValueError("Selected MP4 frames lack strictly increasing container PTS")

        try:
            grays = _decode_pyav(snapshot, source_frames, start_frame, selected)
        except AV_DECODE_ERRORS:
            # M1 itself uses FFmpeg when PyAV cannot decode a damaged but
            # count-reconciled MP4. Exact BGR frame hashes still must match M1.
            grays = _decode_ffmpeg(snapshot, source_frames, start_frame, selected,
                                   probe["width"], probe["height"])

        sequence = process_sequence(
            grays,
            [f"{manifest['evidence_id']}:frame:{i}" for i in range(start_frame, start_frame + selected)],
            pts,
            nominal_interval=float(np.median(intervals)),
            infer_foreground=infer_foreground,
            osd_roi=osd_roi,
            osd_roi_source=osd_roi_source,
        )
        return MP4M4Result(
            source_sha256=expected_hash,
            codec=codec,
            verification_verdict=verdict,
            timestamp_trust_status=verification.get("timestamp_trust_status", "UNVERIFIED"),
            total_source_frames=len(source_frames),
            start_frame=start_frame,
            processed_frames=selected,
            partial_sequence=start_frame != 0 or selected != len(source_frames),
            pts_source="observed_container_pts_not_device_time",
            sequence=sequence,
        )


def _decode_pyav(path, source_frames, start, count):
    if av is None:
        raise OSError("PyAV is unavailable")
    grays = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if index >= start + count:
                break
            if index < start:
                continue
            bgr = np.ascontiguousarray(frame.to_ndarray(format="bgr24"))
            if hashlib.sha256(bgr.tobytes()).hexdigest() != source_frames[index].decoded_hash:
                raise ValueError("PyAV pixels differ from verified M1 frame pixels")
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if len(grays) != count:
        raise ValueError("PyAV returned an incomplete frame sequence")
    return grays


def _decode_ffmpeg(path, source_frames, start, count, width, height):
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
        "-an", "-sn", "-dn", "-frames:v", str(start + count),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    grays = []
    frame_bytes = width * height * 3
    try:
        if process.stdout is None:
            raise OSError("FFmpeg decoder pipe is unavailable")
        for index in range(start + count):
            parts = bytearray()
            while len(parts) < frame_bytes:
                chunk = process.stdout.read(frame_bytes - len(parts))
                if not chunk:
                    break
                parts.extend(chunk)
            if len(parts) != frame_bytes:
                raise ValueError("FFmpeg returned an incomplete M4 frame")
            if index < start:
                continue
            if hashlib.sha256(parts).hexdigest() != source_frames[index].decoded_hash:
                raise ValueError("FFmpeg pixels differ from verified M1 frame pixels")
            bgr = np.frombuffer(parts, dtype=np.uint8).reshape(height, width, 3)
            grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        process.stdout.close()
        if process.wait(timeout=120) != 0:
            raise ValueError("FFmpeg could not complete M4 frame decoding")
        return grays
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def save_derived_frames(result: MP4M4Result, output_dir: str | Path) -> Path:
    """Write a new, clearly derived PNG sequence and its hash inventory."""
    destination = Path(output_dir)
    destination.mkdir(exist_ok=False)
    files = []
    for index, frame in enumerate(result.sequence.frames):
        for kind, image in (
            ("image", frame.image),
            ("valid_mask", frame.valid_mask.astype(np.uint8) * 255),
        ):
            name = f"frame_{index:06d}_{kind}.png"
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise IOError("Could not encode a derived M4 frame")
            content = encoded.tobytes()
            with (destination / name).open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            files.append({"name": name, "sha256": hashlib.sha256(content).hexdigest()})
    record = {
        "schema": "PS09-M4-MP4-WINDOWS-v1",
        "classification": "DERIVED_M4_OUTPUT_NOT_ORIGINAL_EVIDENCE",
        "source_sha256": result.source_sha256,
        "codec": result.codec,
        "verification_verdict": result.verification_verdict,
        "timestamp_trust_status": result.timestamp_trust_status,
        "total_source_frames": result.total_source_frames,
        "start_frame": result.start_frame,
        "processed_frames": result.processed_frames,
        "partial_sequence": result.partial_sequence,
        "pts_source": result.pts_source,
        "events": [asdict(event) for event in result.sequence.events],
        "scene_ids": result.sequence.scene_ids,
        "records": result.sequence.records,
        "segment_crops": result.sequence.segment_crops,
        "files": files,
    }

    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Unsupported result value: {type(value).__name__}")

    with (destination / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True, indent=2, allow_nan=False, default=json_default)
        stream.flush()
        os.fsync(stream.fileno())
    return destination / "result.json"


def main(argv: list[str] | None = None) -> int:
    class UsageParser(argparse.ArgumentParser):
        def error(self, message):
            self.print_usage(sys.stderr)
            raise SystemExit(64)

    parser = UsageParser(description="Verify a local MP4 bundle and run standalone M4 on Windows")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--trusted-fingerprint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--frame-limit", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--allow-non-independent-timestamp", action="store_true")
    args = parser.parse_args(argv)
    try:
        with Path(args.bundle).open("rb") as stream:
            raw = stream.read(MAX_BUNDLE_JSON_BYTES + 1)
        if len(raw) > MAX_BUNDLE_JSON_BYTES:
            raise ValueError("Bundle JSON exceeds the verifier size limit")
        bundle = json.loads(raw)
        result = process_verified_mp4(
            bundle, args.video,
            trusted_fingerprint=args.trusted_fingerprint,
            allow_non_independent_timestamp=args.allow_non_independent_timestamp,
            start_frame=args.start_frame,
            frame_limit=args.frame_limit,
        )
        report = save_derived_frames(result, args.output_dir)
    except OSError as exc:
        print(f"M4_MP4_RESULT=IO_ERROR; REASON={type(exc).__name__}: {exc}", file=sys.stderr)
        return 64
    except (ValueError, KeyError, TypeError) as exc:
        print(f"M4_MP4_RESULT=FAIL; REASON={type(exc).__name__}: {exc}", file=sys.stderr)
        return 20
    print(f"M4_MP4_RESULT={result.verification_verdict}; FRAMES={result.processed_frames}/{result.total_source_frames}; REPORT={report}")
    return 0 if result.verification_verdict == "PASS" else 10


if __name__ == "__main__":
    raise SystemExit(main())
