"""Create and verify a lossless FFV1 video copy with lossless audio streams."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, verified_snapshot_path
from cctv_forensics.shared.config import settings


def _ffprobe_json(path: Union[str, Path], *, audio_packets: bool = False) -> Dict[str, Any]:
    command = ["ffprobe", "-v", "error", "-print_format", "json"]
    if audio_packets:
        command += [
            "-select_streams", "a", "-show_packets", "-show_data_hash", "sha256",
            "-show_entries", "packet=stream_index,size,data_hash,pts,dts,duration",
        ]
    else:
        command += ["-count_frames", "-show_streams", "-show_format"]
    command.append(str(path))
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    try:
        return json.loads(result.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("FFprobe returned malformed JSON while validating working-copy streams") from exc


def _audio_inventory(path: Union[str, Path], streams: list[dict]) -> list[dict]:
    audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
    packets = _ffprobe_json(path, audio_packets=True).get("packets", [])
    per_stream: Dict[str, list] = {str(item.get("index")): [] for item in audio_streams}
    for packet in packets:
        stream_index = str(packet.get("stream_index"))
        if stream_index not in per_stream:
            raise ValueError("FFprobe returned an audio packet for an unlisted stream")
        data_hash = str(packet.get("data_hash", ""))
        if not data_hash.startswith("SHA256:") or len(data_hash) != 71:
            raise ValueError("FFprobe could not provide a SHA-256 payload hash for an audio packet")
        per_stream[stream_index].append(data_hash.lower())
    empty_streams = [index for index, hashes in per_stream.items() if not hashes]
    if empty_streams:
        raise ValueError(f"Audio stream(s) have no verifiable packets: {', '.join(empty_streams)}")
    return [
        {
            "stream_index": item.get("index"),
            "codec_name": item.get("codec_name"),
            "time_base": item.get("time_base"),
            "start_pts": item.get("start_pts"),
            "start_time": item.get("start_time"),
            "duration_ts": item.get("duration_ts"),
            "duration": item.get("duration"),
            "sample_rate": item.get("sample_rate"),
            "channels": item.get("channels"),
            "packet_count": len(per_stream[str(item.get("index"))]),
            "packet_payload_sha256_sequence_digest": hashlib.sha256(
                "\n".join(per_stream[str(item.get("index"))]).encode("ascii")
            ).hexdigest(),
        }
        for item in audio_streams
    ]


def _stream_report(path: Path) -> Dict[str, Any]:
    probed = _ffprobe_json(path)
    streams = probed.get("streams", [])
    videos = [item for item in streams if item.get("codec_type") == "video"]
    if len(videos) != 1:
        raise ValueError(f"Working copy must contain exactly one video stream; found {len(videos)}")
    return {
        "streams": streams,
        "video_frames": int(videos[0].get("nb_read_frames") or videos[0].get("nb_frames") or 0),
        "audio": _audio_inventory(path, streams),
        "format": probed.get("format", {}),
    }


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value) if value not in (None, "N/A") else None
    except (TypeError, ValueError):
        return None


def _publish_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish in the same directory without replacing a target."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        move_file_ex = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move_file_ex.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move_file_ex.restype = wintypes.BOOL
        # MOVEFILE_WRITE_THROUGH; deliberately omit MOVEFILE_REPLACE_EXISTING.
        if not move_file_ex(str(source), str(destination), 0x00000008):
            error = ctypes.get_last_error()
            if destination.exists():
                raise FileExistsError(f"Working-copy destination already exists: {destination.name}")
            raise OSError(error, "Atomic no-replace working-copy publication failed")
        return
    # POSIX hard-link creation is atomic and fails when destination exists.
    os.link(source, destination)
    source.unlink()


def _extract_color_hdr_metadata(path: Path, stream_dict: Dict[str, Any], stream_index: int) -> Dict[str, Any]:
    """Capture bit depth, pixel format, color tags, and HDR side-data without assuming HDR presence."""
    pix_fmt = stream_dict.get("pix_fmt")
    bits = stream_dict.get("bits_per_raw_sample")
    if bits in (None, "N/A", "") and isinstance(pix_fmt, str):
        for candidate_bits in ("16", "12", "10"):
            if candidate_bits in pix_fmt:
                bits = candidate_bits
                break
        else:
            bits = "8"
    stream_sd = [
        sd.get("side_data_type")
        for sd in stream_dict.get("side_data_list", [])
        if sd.get("side_data_type")
    ]
    frame_sd: list[str] = []
    hdr_indicators = ("10", "12", "16")
    is_hdr_like = (
        (isinstance(pix_fmt, str) and any(tok in pix_fmt for tok in hdr_indicators))
        or stream_dict.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        or stream_dict.get("color_primaries") == "bt2020"
    )
    if is_hdr_like:
        try:
            res = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", str(stream_index),
                    "-show_frames", "-read_intervals", "%+#1",
                    "-show_entries", "frame=side_data_list",
                    "-of", "json", str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            frames = json.loads(res.stdout).get("frames", [])
            if frames:
                frame_sd = [
                    sd.get("side_data_type")
                    for sd in frames[0].get("side_data_list", [])
                    if sd.get("side_data_type")
                ]
        except Exception:
            frame_sd = []
    combined_sd = []
    for item in (*stream_sd, *frame_sd):
        if item not in combined_sd:
            combined_sd.append(item)
    return {
        "pix_fmt": pix_fmt,
        "bits_per_raw_sample": str(bits) if bits is not None else None,
        "color_range": stream_dict.get("color_range"),
        "color_space": stream_dict.get("color_space"),
        "color_primaries": stream_dict.get("color_primaries"),
        "color_transfer": stream_dict.get("color_transfer"),
        "chroma_location": stream_dict.get("chroma_location"),
        "side_data_types": combined_sd,
    }


def create_lossless_working_copy(
    source_path: Union[str, Path],
    evidence_id: str,
    output_dir: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
    *,
    expected_video_frames: Optional[int] = None,
    source_streams: Optional[list[dict]] = None,
    timeout_seconds: Optional[float] = 1800,
    return_metadata: bool = False,
    video_stream_index: Optional[int] = None,
):
    """Create a complete FFV1/MKV derivative without overwriting existing files.

    Video is encoded with FFV1. Every audio stream is copied packet-for-packet;
    audio payload-hash sequences, codec and stream count must match. Any audio
    probing/preservation problem aborts publication and removes only temporary
    output. The default return remains a Path for existing callers.
    """
    if expected_sha256 is not None:
        with verified_snapshot_path(source_path, expected_sha256) as snapshot_path:
            kwargs: Dict[str, Any] = {
                "output_dir": output_dir,
                "expected_video_frames": expected_video_frames,
                "source_streams": source_streams,
                "timeout_seconds": timeout_seconds,
                "return_metadata": return_metadata,
            }
            if video_stream_index is not None:
                kwargs["video_stream_index"] = video_stream_index
            return create_lossless_working_copy(
                snapshot_path,
                evidence_id,
                **kwargs,
            )

    # H5 allowlist: FFmpeg consumes a generic path after EvidenceReader verifies stored inputs.
    from cctv_forensics.shared.types import validate_safe_identifier
    validate_safe_identifier(evidence_id, "evidence_id")
    src = Path(source_path).resolve()
    out_dir = Path(output_dir if output_dir is not None else settings.WORKING_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = (out_dir / f"{evidence_id}_working_ffv1.mkv").resolve()
    if dest.parent != out_dir:
        raise ValueError(f"Working-copy destination escapes working directory: {evidence_id}")
    if dest.exists():
        raise FileExistsError(f"Working-copy destination already exists: {dest.name}")

    if source_streams is None:
        source_streams = _ffprobe_json(src).get("streams", [])
    video_streams = [item for item in source_streams if item.get("codec_type") == "video"]
    audio_streams = [item for item in source_streams if item.get("codec_type") == "audio"]
    if video_stream_index is None:
        if len(video_streams) != 1:
            raise ValueError(f"Source must contain exactly one video stream; found {len(video_streams)}")
        selected_video = video_streams[0]
        video_map = "0:v:0"
    else:
        matched_videos = [
            item for item in video_streams if int(item.get("index", -1)) == int(video_stream_index)
        ]
        if not matched_videos:
            raise ValueError(f"Requested video stream index {video_stream_index} not found in source")
        selected_video = matched_videos[0]
        video_map = f"0:{int(video_stream_index)}"

    # Payload hashes establish whether the copied audio packets stayed intact.
    source_audio = _audio_inventory(src, source_streams)
    fd, temp_name = tempfile.mkstemp(prefix=f".{evidence_id}-", suffix=".working.mkv", dir=out_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    published = False
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(src), "-map", video_map, "-map", "0:a?", "-map_metadata", "0",
        "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
        "-g", "1", "-slices", "4", "-fps_mode", "passthrough", "-c:a", "copy",
        str(temp_path),
    ]
    try:
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=timeout_seconds)
        output = _stream_report(temp_path)
        actual_audio = output["audio"]
        if len(actual_audio) != len(source_audio):
            raise ValueError(
                f"Working copy audio stream count differs from source ({len(actual_audio)} != {len(source_audio)})"
            )
        for index, (source, derived) in enumerate(zip(source_audio, actual_audio)):
            for field in ("codec_name", "packet_count", "packet_payload_sha256_sequence_digest"):
                if source[field] != derived[field]:
                    raise ValueError(f"Audio stream {index} failed lossless preservation check: {field} differs")
        actual_frames = output["video_frames"]
        required_frames = expected_video_frames
        if required_frames is None:
            required_frames = int(selected_video.get("nb_read_frames") or selected_video.get("nb_frames") or 0)
        if required_frames and actual_frames != required_frames:
            raise ValueError(
                f"Working copy frame count is incomplete ({actual_frames} != expected {required_frames})"
            )
        if actual_frames <= 0:
            raise ValueError("Working copy has no independently counted video frames")

        derived_video = next(item for item in output["streams"] if item.get("codec_type") == "video")
        video_source = selected_video

        def av_offsets(audio_inventory: list[dict], video_stream: dict) -> list[dict]:
            video_start = _float_or_none(video_stream.get("start_time"))
            video_duration = _float_or_none(video_stream.get("duration"))
            return [
                {
                    "audio_stream_index": audio.get("stream_index"),
                    "audio_start_minus_video_start_seconds": (
                        _float_or_none(audio.get("start_time")) - video_start
                        if _float_or_none(audio.get("start_time")) is not None and video_start is not None else None
                    ),
                    "audio_duration_minus_video_duration_seconds": (
                        _float_or_none(audio.get("duration")) - video_duration
                        if _float_or_none(audio.get("duration")) is not None and video_duration is not None else None
                    ),
                    "status": "OBSERVED" if video_start is not None else "TIMING_UNAVAILABLE",
                }
                for audio in audio_inventory
            ]

        source_video_pres = _extract_color_hdr_metadata(src, video_source, int(video_source.get("index", 0))) if return_metadata else {}
        derived_video_pres = _extract_color_hdr_metadata(temp_path, derived_video, int(derived_video.get("index", 0))) if return_metadata else {}
        hdr_tags = {"Mastering display metadata", "Content light level metadata"}
        src_hdr = [s for s in source_video_pres.get("side_data_types", []) if s in hdr_tags]
        drv_hdr = [s for s in derived_video_pres.get("side_data_types", []) if s in hdr_tags]

        sha256, sha3_256 = EvidenceReader.hash_file_dual(temp_path)
        size_bytes = temp_path.stat().st_size
        _publish_no_replace(temp_path, dest)
        published = True
        metadata = {
            "schema": "ps09.m1.working-copy.v1",
            "status": "COMPLETE_VERIFIED",
            "path": str(dest),
            "container": "matroska",
            "video_codec": next(item for item in output["streams"] if item.get("codec_type") == "video").get("codec_name"),
            "selected_video_stream_index": int(video_source.get("index", 0)),
            "video_frames_expected": required_frames,
            "video_frames_processed": actual_frames,
            "source_size_bytes": src.stat().st_size,
            "derived_size_bytes": size_bytes,
            "sha256": sha256,
            "sha3_256": sha3_256,
            "video_preservation": {
                "source": source_video_pres,
                "derived": derived_video_pres,
                "native_pix_fmt_preserved": (
                    source_video_pres.get("pix_fmt") is not None
                    and source_video_pres.get("pix_fmt") == derived_video_pres.get("pix_fmt")
                ),
                "bit_depth_preserved": (
                    source_video_pres.get("bits_per_raw_sample") is not None
                    and source_video_pres.get("bits_per_raw_sample") == derived_video_pres.get("bits_per_raw_sample")
                ),
                "color_metadata_preserved": all(
                    source_video_pres.get(k) == derived_video_pres.get(k)
                    for k in ("color_range", "color_space", "color_primaries", "color_transfer")
                    if source_video_pres.get(k) is not None
                ),
                "hdr_metadata_preserved": set(src_hdr).issubset(drv_hdr) if src_hdr else True,
            },
            "audio_preservation": {
                "method": "packet stream copy; each audio packet SHA-256 sequence compared",
                "source_streams": source_audio,
                "derived_streams": actual_audio,
                "timing_comparison": [
                    {
                        "source": {key: source.get(key) for key in ("time_base", "start_pts", "start_time", "duration_ts", "duration")},
                        "derived": {key: derived.get(key) for key in ("time_base", "start_pts", "start_time", "duration_ts", "duration")},
                        "interpretation": "Observed container timing only; no audio/video synchronization guarantee is asserted.",
                    }
                    for source, derived in zip(source_audio, actual_audio)
                ],
                "synchronization_claim": "NOT_ESTABLISHED",
                "status": "NO_AUDIO_PRESENT" if not audio_streams else "VERIFIED_LOSSLESS_PACKET_COPY",
            },
            "av_timing_observation": {
                "source_video": {key: video_source.get(key) for key in ("time_base", "start_pts", "start_time", "duration_ts", "duration")},
                "derived_video": {key: derived_video.get(key) for key in ("time_base", "start_pts", "start_time", "duration_ts", "duration")},
                "source_audio_offsets": av_offsets(source_audio, video_source),
                "derived_audio_offsets": av_offsets(actual_audio, derived_video),
                "interpretation": "Container timing comparisons are descriptive only; no synchronization or recorder-clock guarantee is asserted.",
            },
            "unmapped_source_streams": [
                {
                    "index": item.get("index"),
                    "codec_type": item.get("codec_type"),
                    "codec_name": item.get("codec_name"),
                    "reason": (
                        f"Additional video stream omitted per explicit video_stream_index={video_source.get('index')} selection; original evidence preserves all streams."
                        if item.get("codec_type") == "video"
                        else "Working-copy profile maps only the selected video stream and all audio streams."
                    ),
                }
                for item in source_streams
                if item.get("index") != video_source.get("index") and item.get("codec_type") != "audio"
            ],
            "processing": {"video_codec": "FFV1 level 3", "audio_codec": "stream copy", "ffmpeg_args": command},
            "derived_streams": output["streams"],
        }
        return (dest, metadata) if return_metadata else dest
    except Exception:
        if not published:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
