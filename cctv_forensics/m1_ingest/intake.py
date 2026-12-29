"""
M1: Intake Coordination Service.
Coordinates the end-to-end evidence intake pipeline:
1. Hands raw bytes to M2 WORM storage FIRST for file hashing and locking.
2. Formats and stream probing.
3. Lossless working copy normalization (FFV1).
4. Frame demuxing, packet hashing, and decoded frame hashing.
5. Chain computation and Merkle tree generation (M2).
6. Manifest generation and Ed25519 signing (M2).
7. Audit log event recording (M2).
"""

from pathlib import Path
import json
import subprocess
from typing import Dict, Any, Union, Optional, Tuple
from sqlalchemy.orm import Session
from cctv_forensics.shared.config import settings, get_installed_decoder_version
from cctv_forensics.shared.canonical_json import canonical_json_sha256, canonical_json_dumps
from cctv_forensics.m2_integrity.storage import StorageBackend, create_storage_backend
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, verified_snapshot_path, is_s3_uri
from cctv_forensics.m2_integrity.evidence_snapshot import create_verified_snapshot
from cctv_forensics.m2_integrity.hasher import compute_genesis_hash
from cctv_forensics.m2_integrity.chain import build_frame_chain
from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m1_ingest.format_probe import detect_magic_signature, probe_video_stream
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video, timestamp_provenance
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.database.models import EvidenceObject, StreamMetadata, FrameHash, EvidenceManifest


class IntakeService:
    def __init__(self, db: Session, worm_storage: StorageBackend = None):
        self.db = db
        self.worm_storage = worm_storage or create_storage_backend()

    def process_evidence_intake(
        self,
        case_id: str,
        evidence_id: str,
        source_path: Union[str, Path],
        investigator_name: str,
        signer: ForensicSigner = None,
        precomputed_hashes: Optional[Tuple[str, str, int]] = None,
        consume_source: bool = False,
        retention_days: Optional[int] = None,
        video_stream_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute forensic intake pipeline.
        """
        from cctv_forensics.shared.types import validate_safe_identifier
        validate_safe_identifier(case_id, "case_id")
        validate_safe_identifier(evidence_id, "evidence_id")
        if self.db is not None and self.db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first():
            raise FileExistsError(f"Evidence ID '{evidence_id}' already exists in database")

        # Preserve the lexical final component so snapshot creation can reject
        # symlinks before opening, then bind the opened handle to lstat identity.
        src = Path(source_path).absolute()
        if not src.is_file():
            raise FileNotFoundError(f"Source evidence not found: {source_path}")

        snapshot = create_verified_snapshot(
            src,
            settings.STAGING_DIR / "verified_snapshots",
            expected_sha256=precomputed_hashes[0] if precomputed_hashes else None,
            expected_sha3_256=precomputed_hashes[1] if precomputed_hashes else None,
            expected_size=precomputed_hashes[2] if precomputed_hashes else None,
        )
        file_size_bytes = snapshot.size_bytes

        # Probe only the already-hashed, independently verified snapshot. This
        # preflight rejects unsupported ingestion shapes before a permanent
        # storage object or evidence row is created.
        try:
            format_assessment = classify_evidence_format(
                snapshot.path, expected_sha256=snapshot.sha256
            )
            if format_assessment["status"] != "SUPPORTED_CANDIDATE":
                message = (
                    f"{format_assessment['status']}: {format_assessment['format_id']}: "
                    f"{format_assessment['reason']} Evidence was not registered; "
                    f"source_sha256={snapshot.sha256}; source_size_bytes={snapshot.size_bytes}. "
                    "The source was not modified and no decoder or derivative was created."
                )
                if format_assessment["status"] == "RECOGNIZED_NOT_SUPPORTED":
                    raise NotImplementedError(message)
                raise ValueError(message)
            probe_kwargs: Dict[str, Any] = {"expected_sha256": snapshot.sha256}
            if video_stream_index is not None:
                probe_kwargs["video_stream_index"] = int(video_stream_index)
            try:
                media_sig = detect_magic_signature(snapshot.path, expected_sha256=snapshot.sha256)
                stream_probe = probe_video_stream(snapshot.path, **probe_kwargs)
            except (subprocess.CalledProcessError, OSError, ValueError) as exc:
                if video_stream_index is not None and "Requested video stream index" in str(exc):
                    raise ValueError(str(exc)) from exc
                raise ValueError(
                    "MALFORMED_OR_CORRUPT: FFprobe or media signature validation rejected the content; "
                    "no evidence was registered."
                ) from exc
            streams = stream_probe.get("raw_metadata", {}).get("streams", [])
            video_streams = [item for item in streams if item.get("codec_type") == "video"]
            if not video_streams:
                raise ValueError(
                    "MALFORMED_OR_CORRUPT: Probed media contains no video stream; no evidence was registered."
                )
            if len(video_streams) > 1 and video_stream_index is None:
                raise NotImplementedError(
                    "Multiple video streams (including main/sub-stream or multiplexed channels) are NOT_SUPPORTED by M1 intake; no evidence was registered."
                )
            demux_kwargs: Dict[str, Any] = {
                "expected_sha256": snapshot.sha256,
                # Intake needs packet/pixel digests, not a retained image for
                # every frame. This bounds memory to the active decoder frame.
                "retain_frame_pixels": False,
            }
            if video_stream_index is not None:
                demux_kwargs["video_stream_index"] = int(video_stream_index)
            preflight_demux_results = demux_and_decode_video(snapshot.path, **demux_kwargs)
            expected_frames = int(stream_probe["total_frames"])
            if len(preflight_demux_results) != expected_frames:
                raise ValueError(
                    "Decoded frame count differs from the probed stream frame count "
                    f"({len(preflight_demux_results)} != {expected_frames}); possible decode loss or corruption. "
                    "Evidence was not registered."
                )
            # This status is signed with the evidence manifest below. A header
            # match alone never claims support; it is promoted only after the
            # existing probe, decode, and frame-count checks succeed.
            format_assessment["status"] = "SUPPORTED"
            format_assessment["decoder_status"] = "M1_PROBE_AND_DECODE_PREFLIGHT_PASSED"
            format_assessment["observed_codec"] = stream_probe["codec_name"]
            format_assessment["observed_container"] = (
                stream_probe.get("raw_metadata", {}).get("format", {}).get("format_name")
            )
            format_assessment["stream_count"] = len(streams)
            format_assessment["decoded_frame_count"] = len(preflight_demux_results)
            format_assessment["observed_streams"] = [
                {
                    key: stream.get(key)
                    for key in (
                        "index", "codec_type", "codec_name", "codec_tag_string",
                        "width", "height", "pix_fmt", "sample_rate", "channels",
                        "time_base", "start_pts", "start_time", "duration_ts",
                        "duration", "r_frame_rate", "avg_frame_rate", "field_order",
                        "tags",
                    )
                    if key in stream
                }
                for stream in streams
            ]
            selected_stream_idx = int(stream_probe.get("selected_stream_index", video_streams[0].get("index", 0)))
            video_stream = next(
                (item for item in video_streams if int(item.get("index", -1)) == selected_stream_idx),
                video_streams[0],
            )
            if len(video_streams) > 1:
                format_assessment["multi_stream_selection"] = {
                    "policy": "EXPLICIT_STREAM_INDEX_ONLY",
                    "video_stream_count": len(video_streams),
                    "selected_video_stream": {
                        "index": selected_stream_idx,
                        "id": video_stream.get("id"),
                        "codec_name": video_stream.get("codec_name"),
                        "width": video_stream.get("width"),
                        "height": video_stream.get("height"),
                        "total_frames": int(stream_probe["total_frames"]),
                    },
                    "omitted_video_streams": [
                        {
                            "index": item.get("index"),
                            "id": item.get("id"),
                            "codec_name": item.get("codec_name"),
                            "width": item.get("width"),
                            "height": item.get("height"),
                            "nb_frames": item.get("nb_frames"),
                            "nb_read_frames": item.get("nb_read_frames"),
                            "reason": "Additional stream preserved in source WORM container; omitted from single-stream FrameHash/Manifest under explicit video_stream_index selection.",
                        }
                        for item in video_streams
                        if int(item.get("index", -1)) != selected_stream_idx
                    ],
                }
            pts_values = [result.pts for result in preflight_demux_results]
            is_raw_elementary = format_assessment["format_id"] in {"RAW_H264", "RAW_HEVC"}
            uses_synthetic_ordinal = is_raw_elementary or (
                bool(preflight_demux_results)
                and all(result.pts_kind == "synthetic_frame_ordinal" for result in preflight_demux_results)
            )
            if is_raw_elementary:
                timing_meaning = (
                    f"Synthetic decoded-frame ordinal assigned because raw Annex-B {format_assessment['format_id']} "
                    "contains no authenticated absolute recording clock."
                )
            elif uses_synthetic_ordinal:
                timing_meaning = (
                    "Synthetic decoded-frame ordinal assigned because container packets lack presentation "
                    "timestamps (PTS); not a camera wall-clock recording time."
                )
            else:
                timing_meaning = "Container presentation timestamps (PTS); not a camera wall-clock recording time."

            format_assessment["presentation_timing"] = {
                "meaning": timing_meaning,
                "kind": "synthetic_frame_ordinal" if uses_synthetic_ordinal else "container_pts",
                "classification": "derived/assumed" if uses_synthetic_ordinal else "observed",
                "source": "assumed" if uses_synthetic_ordinal else "container_pts",
                "recorded_timestamp": False,
                "embedded_timestamp_observation": {
                    "status": "NOT_EXTRACTED",
                    "reason": "No authorized, format-specific device-clock parser is configured in M1.",
                    "recorded_timestamp": False,
                },
                "time_base": None if uses_synthetic_ordinal else video_stream.get("time_base"),
                "start_pts": None if uses_synthetic_ordinal else video_stream.get("start_pts"),
                "start_time": None if uses_synthetic_ordinal else video_stream.get("start_time"),
                "duration": None if uses_synthetic_ordinal else video_stream.get("duration"),
                "pts_count": len(pts_values),
                "pts_missing_count": sum(value is None for value in pts_values),
                "pts_monotonic_non_decreasing": all(
                    left <= right for left, right in zip(pts_values, pts_values[1:])
                    if left is not None and right is not None
                ),
            }
            if uses_synthetic_ordinal:
                format_assessment["presentation_timing"]["ffprobe_observations"] = {
                    "reported_time_base": video_stream.get("time_base"),
                    "reported_start_pts": video_stream.get("start_pts"),
                    "reported_start_time": video_stream.get("start_time"),
                    "reported_duration": video_stream.get("duration"),
                    "interpretation": "Probe-derived stream values are preserved as observations only; they are not source packet PTS or device recording time.",
                }
            if is_raw_elementary:
                format_assessment["recording_time"] = {
                    "status": "UNKNOWN",
                    "reason": f"Raw {format_assessment['format_id']} contains no validated device clock, timezone, camera identity, or channel identity.",
                }
                format_assessment["source_nal_metadata"] = {
                    "source_preserved": True,
                    "derived_copy_carries_original_sei_or_signature_nals": False,
                    "signature_verification": "not performed",
                    "reason": "The FFV1 derivative is decoded/re-encoded video and does not carry the original Annex-B NAL/SEI byte stream; original evidence and its packet hashes remain preserved separately.",
                }
            if format_assessment["format_id"] == "DHAV":
                format_assessment["device_recording_timestamp"] = {
                    "status": "NOT_EXTRACTED",
                    "reason": (
                        "FFprobe exposes stream/container timing only. No validated DHAV camera-clock "
                        "field or device-time specification was established for this sample."
                    ),
                    "raw_format_start_time": stream_probe.get("raw_metadata", {}).get("format", {}).get("start_time"),
                }
                format_assessment["camera_channel_metadata"] = {
                    "status": "OBSERVED_FIELDS_ONLY",
                    "values": {
                        "format_tags": stream_probe.get("raw_metadata", {}).get("format", {}).get("tags", {}),
                        "video_stream_tags": video_stream.get("tags", {}),
                    },
                }
            stream_probe.setdefault("raw_metadata", {})[
                "cctv_forensics_format_assessment"
            ] = format_assessment
        except Exception:
            if snapshot.path.exists():
                try:
                    snapshot.path.chmod(0o600)
                    snapshot.path.unlink()
                except OSError:
                    pass
            raise

        signer = signer or ForensicSigner.from_environment()
        audit_logger = ForensicAuditLogger(self.db, case_id)

        # 1. M2: Store and lock original file FIRST before any processing
        storage_kwargs = {"consume_source": consume_source}
        if retention_days is not None:
            storage_kwargs["retention_days"] = retention_days
        try:
            storage_info = self.worm_storage.store_evidence(
                snapshot.path, evidence_id, consume_source=False,
                source_extension=src.suffix,
                **{k: v for k, v in storage_kwargs.items() if k != "consume_source"}
            )
        finally:
            if snapshot.path.exists():
                try:
                    snapshot.path.chmod(0o600)
                    snapshot.path.unlink()
                except OSError:
                    pass
        storage_uri = str(storage_info["storage_path"])
        permanent_storage_path = storage_uri if is_s3_uri(storage_uri) else str(Path(storage_uri).resolve())
        sha256_hash = storage_info["sha256"]
        sha3_256_hash = storage_info["sha3_256"]
        if (sha256_hash.lower() != snapshot.sha256.lower()
                or sha3_256_hash.lower() != snapshot.sha3_256.lower()
                or storage_info.get("file_size_bytes", snapshot.size_bytes) != snapshot.size_bytes):
            raise IOError("WORM-stored evidence does not match the verified snapshot")

        if is_s3_uri(storage_uri):
            with verified_snapshot_path(
                storage_uri,
                sha256_hash,
                sha3_256_hash,
                snapshot.size_bytes,
                storage=self.worm_storage,
            ) as analysis_path:
                return self._process_verified_storage(
                    case_id, evidence_id, src, investigator_name, signer, snapshot,
                    precomputed_hashes, storage_info, permanent_storage_path, analysis_path,
                    media_sig, stream_probe, preflight_demux_results,
                    video_stream_index=video_stream_index,
                )

        analysis_path = Path(storage_uri)
        EvidenceReader(self.worm_storage).verify_path(analysis_path, sha256_hash)
        return self._process_verified_storage(
            case_id, evidence_id, src, investigator_name, signer, snapshot,
            precomputed_hashes, storage_info, permanent_storage_path, analysis_path,
            media_sig, stream_probe, preflight_demux_results,
            video_stream_index=video_stream_index,
        )

    def _process_verified_storage(
        self,
        case_id,
        evidence_id,
        src,
        investigator_name,
        signer,
        snapshot,
        precomputed_hashes,
        storage_info,
        permanent_storage_path,
        analysis_path,
        media_sig,
        stream_probe,
        demux_results,
        video_stream_index: Optional[int] = None,
    ):
        file_size_bytes = snapshot.size_bytes
        sha256_hash = storage_info["sha256"]
        sha3_256_hash = storage_info["sha3_256"]
        audit_logger = ForensicAuditLogger(self.db, case_id)

        if precomputed_hashes:
            p_sha256, p_sha3, p_size = precomputed_hashes
            if p_sha256.lower() != sha256_hash.lower():
                raise ValueError(
                    f"Integrity check failed: streaming upload hash {p_sha256} does not match stored hash {sha256_hash}"
                )
            if p_sha3.lower() != sha3_256_hash.lower() or p_size != file_size_bytes:
                raise ValueError("Integrity check failed: streaming upload SHA3-256 or byte size differs from snapshot")

        # 2. Probe format & stream metadata
        stream_params_hash = canonical_json_sha256({
            "codec": stream_probe["codec_name"],
            "width": stream_probe["width"],
            "height": stream_probe["height"],
            "fps": stream_probe["fps"],
            "total_frames": stream_probe["total_frames"],
            "scan_type": stream_probe["scan_type"]
        })

        # 3. Create lossless working copy (FFV1)
        wc_kwargs: Dict[str, Any] = {
            "expected_sha256": sha256_hash,
            "expected_video_frames": int(stream_probe["total_frames"]),
            "source_streams": stream_probe.get("raw_metadata", {}).get("streams", []),
            "return_metadata": True,
        }
        if video_stream_index is not None:
            wc_kwargs["video_stream_index"] = int(video_stream_index)
        working_copy_path, working_copy_metadata = create_lossless_working_copy(
            analysis_path,
            evidence_id,
            **wc_kwargs,
        )
        assessment = stream_probe["raw_metadata"]["cctv_forensics_format_assessment"]
        assessment["native_pixel_preservation"] = {
            "decoded_native_formats": sorted({r.native_pix_fmt for r in demux_results if r.native_pix_fmt}),
            "decoded_native_bit_depths": sorted({r.bit_depth for r in demux_results if r.bit_depth is not None}),
            "native_plane_hashes_computed": bool(demux_results) and all(
                r.native_decoded_hash is not None for r in demux_results
            ),
            "working_copy_video_preservation": working_copy_metadata.get("video_preservation"),
            "m2_chain_decoded_hash_pixel_format": "bgr24",
        }
        committed = False
        try:
            # 4. Demux packets and decode frames
            frames_data = [
                {
                    "frame_index": r.frame_index,
                    "pts": r.pts,
                    "dts": r.dts,
                    "packet_size": r.packet_size,
                    "packet_offset": r.packet_offset,
                    "packet_hash": r.packet_hash,
                    "decoded_hash": r.decoded_hash,
                    "pts_kind": r.pts_kind,
                    "timestamp_provenance": timestamp_provenance(r.pts_kind),
                }
                for r in demux_results
            ]

            # 5. Build frame hash chain and Merkle tree
            chain_res = build_frame_chain(
                case_id=case_id,
                file_sha256_hex=sha256_hash,
                stream_params_hash_hex=stream_params_hash,
                frames_data=frames_data
            )

            # 6. Read real decoder version dynamically
            real_decoder_version = get_installed_decoder_version()

            # 7. Create and sign Evidence Manifest
            unsigned_manifest = EvidenceManifestManager.create_manifest_dict(
                evidence_id=evidence_id,
                case_id=case_id,
                file_sha256=sha256_hash,
                file_sha3_256=sha3_256_hash,
                stream_params_hash=stream_params_hash,
                chain_root=chain_res.chain_root,
                merkle_root=chain_res.merkle_root,
                total_frames=chain_res.total_frames,
                pinned_decoder=real_decoder_version,
                packet_ranges=[
                    {
                        "frame_index": r.frame_index,
                        "packet_offset": r.packet_offset,
                        "packet_size": r.packet_size,
                        "pts": r.pts,
                        "packet_hash": r.packet_hash,
                        "pts_kind": r.pts_kind,
                        "timestamp_provenance": timestamp_provenance(r.pts_kind),
                    }
                    for r in demux_results
                ],
                verified_snapshot={
                    **snapshot.manifest_metadata(),
                    "stored_path": permanent_storage_path,
                    "storage_backend": storage_info.get("backend", "unknown"),
                    "format_assessment": stream_probe["raw_metadata"]["cctv_forensics_format_assessment"],
                    "derived_working_copy": working_copy_metadata,
                },
                retention_policy={
                    "retention_days": storage_info.get("retention_days"),
                    "retention_until_iso": storage_info.get("retention_until_iso"),
                    "mode": storage_info.get("retention_mode") or (
                        "SIMULATED" if storage_info.get("compliance_mode") is False else "UNVERIFIED"
                    ),
                    "backend": storage_info.get("backend", "unknown"),
                },
            )
            timestamp_capture_reference = None
            if signer.require_timestamp_capture:
                signed_manifest, timestamp_capture_reference = (
                    EvidenceManifestManager.sign_manifest_with_capture(unsigned_manifest, signer)
                )
            else:
                signed_manifest = EvidenceManifestManager.sign_manifest(unsigned_manifest, signer)

            # 8. Persist to Database
            ev_obj = EvidenceObject(
                id=evidence_id,
                case_id=case_id,
                original_filename=src.name,
                media_type=media_sig,
                file_size_bytes=file_size_bytes,
                sha256_hash=sha256_hash,
                sha3_256_hash=sha3_256_hash,
                snapshot_id=snapshot.snapshot_id,
                snapshot_metadata_json=json.dumps({
                    **snapshot.manifest_metadata(),
                    "stored_path": permanent_storage_path,
                    "storage_backend": storage_info.get("backend", "unknown"),
                    "format_assessment": stream_probe["raw_metadata"]["cctv_forensics_format_assessment"],
                    "derived_working_copy": working_copy_metadata,
                    **({"timestamp_capture": timestamp_capture_reference} if timestamp_capture_reference else {}),
                }, sort_keys=True, separators=(",", ":"), allow_nan=False),
                storage_path=permanent_storage_path,
                storage_lock_status=storage_info.get("lock_status", "locked_simulated_read_only")
            )
            self.db.add(ev_obj)

            meta_obj = StreamMetadata(
                evidence_id=evidence_id,
                codec_name=stream_probe["codec_name"],
                width=stream_probe["width"],
                height=stream_probe["height"],
                fps=stream_probe["fps"],
                total_frames=chain_res.total_frames,
                duration_seconds=stream_probe["duration_seconds"],
                scan_type=stream_probe["scan_type"],
                color_space=stream_probe["color_space"],
                bitrate=stream_probe["bitrate"],
                raw_metadata_json=canonical_json_dumps(stream_probe["raw_metadata"])
            )
            self.db.add(meta_obj)

            for idx, r in enumerate(demux_results):
                fh = FrameHash(
                    evidence_id=evidence_id,
                    frame_index=r.frame_index,
                    pts=r.pts,
                    dts=r.dts,
                    packet_size=r.packet_size,
                    packet_hash=r.packet_hash,
                    decoded_hash=r.decoded_hash,
                    chain_hash=chain_res.chain_hashes[idx].hex()
                )
                self.db.add(fh)

            man_obj = EvidenceManifest(
                evidence_id=evidence_id,
                version=signed_manifest["version"],
                chain_root=signed_manifest["chain_root"],
                merkle_root=signed_manifest["merkle_root"],
                total_frames=signed_manifest["total_frames"],
                pinned_decoder=signed_manifest["pinned_decoder"],
                signature_hex=signed_manifest["signature_hex"],
                public_key_pem=signed_manifest["public_key_pem"],
                tsa_token_hex=canonical_json_dumps(signed_manifest["tsa_token"]),
                retention_policy_json=canonical_json_dumps(signed_manifest["retention_policy"]),
                packet_ranges_json=canonical_json_dumps(signed_manifest["packet_ranges"]),
                snapshot_metadata_json=json.dumps(
                    signed_manifest["verified_snapshot"],
                    sort_keys=True, separators=(",", ":"), allow_nan=False,
                ),
            )
            self.db.add(man_obj)

            self.db.commit()
            committed = True
        except Exception:
            self.db.rollback()
            raise
        finally:
            if not committed and working_copy_path.exists():
                try:
                    working_copy_path.chmod(0o600)
                    working_copy_path.unlink()
                except OSError:
                    pass

        # 9. Audit Log Event
        audit_logger.log_event(
            action="EVIDENCE_ACQUIRED_AND_LOCKED",
            actor=investigator_name,
            details={
                "evidence_id": evidence_id,
                "file_sha256": sha256_hash,
                "chain_root": chain_res.chain_root,
                "merkle_root": chain_res.merkle_root,
                "total_frames": chain_res.total_frames,
                "decoder": real_decoder_version,
                **({"timestamp_capture": timestamp_capture_reference} if timestamp_capture_reference else {}),
            }
        )

        return {
            "evidence_id": evidence_id,
            "case_id": case_id,
            "storage_path": permanent_storage_path,
            "storage_uri": permanent_storage_path,
            "file_sha256": sha256_hash,
            "file_sha3_256": sha3_256_hash,
            "chain_root": chain_res.chain_root,
            "merkle_root": chain_res.merkle_root,
            "total_frames": chain_res.total_frames,
            "pinned_decoder": real_decoder_version,
            "working_copy_path": str(working_copy_path),
            "working_copy_metadata": working_copy_metadata,
            "snapshot_id": snapshot.snapshot_id,
            "snapshot_size_bytes": snapshot.size_bytes,
            "snapshot_sha256": snapshot.sha256,
            "snapshot_sha3_256": snapshot.sha3_256,
            **({"timestamp_capture": timestamp_capture_reference} if timestamp_capture_reference else {}),
            "signed_manifest": signed_manifest
        }
