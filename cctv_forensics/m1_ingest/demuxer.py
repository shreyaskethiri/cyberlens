"""
M1: Video Demuxer & Frame Extractor.
Demuxes elementary stream packets and decodes frames into numpy ndarrays.
Supports PyAV when available, with automatic high-performance FFprobe + OpenCV fallback.
Extracts:
- Per-frame PTS / DTS
- Demuxed packet SHA-256
- Decoded raw pixel buffer SHA-256
"""

import json
import logging
import subprocess
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Union, Generator, Tuple, Optional
import numpy as np
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, verified_snapshot_path
from cctv_forensics.m1_ingest.format_probe import probe_video_stream

try:
    import av
    PYAV_AVAILABLE = True
except ImportError:
    PYAV_AVAILABLE = False

logger = logging.getLogger(__name__)


class FrameDemuxResult:
    def __init__(
        self,
        frame_index: int,
        pts: int,
        dts: int,
        packet_size: int,
        packet_offset: int | None,
        packet_hash: str,
        decoded_hash: str,
        frame_ndarray: Optional[np.ndarray],
        pts_kind: str = "container",
        native_decoded_hash: Optional[str] = None,
        native_pix_fmt: Optional[str] = None,
        bit_depth: Optional[int] = None,
    ):
        self.frame_index = frame_index
        self.pts = pts
        self.dts = dts
        self.packet_size = packet_size
        self.packet_offset = packet_offset
        self.packet_hash = packet_hash
        self.decoded_hash = decoded_hash
        self.frame_ndarray = frame_ndarray
        self.pts_kind = pts_kind
        self.native_decoded_hash = native_decoded_hash
        self.native_pix_fmt = native_pix_fmt
        self.bit_depth = bit_depth


def timestamp_provenance(pts_kind: str) -> Dict[str, Any]:
    """Describe PTS provenance without presenting it as a device recording clock."""
    if pts_kind == "synthetic_frame_ordinal":
        return {
            "classification": "derived/assumed",
            "source": "assumed",
            "value_kind": "frame_ordinal",
            "recorded_timestamp": False,
        }
    if pts_kind == "container":
        return {
            "classification": "observed",
            "source": "container_pts",
            "value_kind": "stream_ticks",
            "recorded_timestamp": False,
        }
    return {
        "classification": "unknown",
        "source": "unknown",
        "value_kind": "unknown",
        "recorded_timestamp": False,
    }


def compare_timestamp_sources(container_pts: Any, embedded_timestamp: Any) -> Dict[str, Any]:
    """Preserve competing observations and refuse to choose on disagreement.

    This does not parse or authenticate vendor timestamps. Callers must supply
    values already expressed in the same declared domain before comparison.
    """
    if container_pts is None or embedded_timestamp is None:
        return {
            "status": "NOT_COMPARABLE_MISSING_SOURCE",
            "container_pts": container_pts,
            "embedded_timestamp": embedded_timestamp,
            "selected_timestamp": None,
            "recorded_timestamp": False,
        }
    if container_pts != embedded_timestamp:
        return {
            "status": "CONFLICT_UNRESOLVED",
            "container_pts": container_pts,
            "embedded_timestamp": embedded_timestamp,
            "selected_timestamp": None,
            "recorded_timestamp": False,
        }
    return {
        "status": "OBSERVATIONS_MATCH",
        "container_pts": container_pts,
        "embedded_timestamp": embedded_timestamp,
        "selected_timestamp": None,
        "recorded_timestamp": False,
    }


def _stream_selector(video_stream_index: Optional[int]) -> str:
    return str(int(video_stream_index)) if video_stream_index is not None else "v:0"


def _compute_native_plane_hash(frame) -> Tuple[str, str, int]:
    """Hash decoded frame pixels/planes at native bit depth without stride padding."""
    fmt = getattr(frame, "format", None)
    fmt_name = str(getattr(fmt, "name", "unknown"))
    components = list(getattr(fmt, "components", ()) or ())
    bit_depth = max((int(getattr(comp, "bits", 8) or 8) for comp in components), default=8)
    planes = list(getattr(frame, "planes", ()) or ())

    hasher = hashlib.sha256()
    if planes and len(components) == len(planes):
        for comp, plane in zip(components, planes):
            comp_bits = int(getattr(comp, "bits", bit_depth) or bit_depth)
            bytes_per_sample = max(1, (comp_bits + 7) // 8)
            row_bytes = int(plane.width) * bytes_per_sample
            height = int(plane.height)
            line_size = int(plane.line_size)
            raw = bytes(plane)
            if line_size == row_bytes:
                hasher.update(raw[: row_bytes * height])
            else:
                for row in range(height):
                    start = row * line_size
                    hasher.update(raw[start : start + row_bytes])
        return hasher.hexdigest(), fmt_name, bit_depth

    arr = np.ascontiguousarray(frame.to_ndarray())
    hasher.update(arr.tobytes())
    return hasher.hexdigest(), fmt_name, bit_depth


def extract_packet_info(
    file_path: Union[str, Path],
    expected_sha256: str = None,
    *,
    video_stream_index: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Extract packet timestamps and offsets using ffprobe."""
    if expected_sha256 is not None:
        with verified_snapshot_path(file_path, expected_sha256) as snapshot_path:
            return extract_packet_info(snapshot_path, video_stream_index=video_stream_index)
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", _stream_selector(video_stream_index),
        "-show_packets",
        "-print_format", "json",
        str(file_path)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True, timeout=120)
    data = json.loads(res.stdout)
    packets = data.get("packets", [])
    return packets


def demux_and_decode_video(
    file_path: Union[str, Path],
    expected_sha256: str = None,
    retain_frame_pixels: bool = True,
    *,
    video_stream_index: Optional[int] = None,
) -> List[FrameDemuxResult]:
    """
    Demux video packets and decode frames.
    Uses PyAV when available, otherwise falls back to FFmpeg/ffprobe + OpenCV.
    """
    if expected_sha256 is not None:
        with verified_snapshot_path(file_path, expected_sha256) as snapshot_path:
            if video_stream_index is None:
                if retain_frame_pixels:
                    return _demux_verified_path(snapshot_path, expected_sha256)
                return _demux_verified_path(snapshot_path, expected_sha256, retain_frame_pixels)
            return _demux_verified_path(
                snapshot_path,
                expected_sha256,
                retain_frame_pixels,
                video_stream_index=video_stream_index,
            )
    if video_stream_index is None:
        return _demux_verified_path(Path(file_path), expected_sha256, retain_frame_pixels)
    return _demux_verified_path(
        Path(file_path),
        expected_sha256,
        retain_frame_pixels,
        video_stream_index=video_stream_index,
    )


def _demux_verified_path(
    file_path: Union[str, Path],
    expected_sha256: str = None,
    retain_frame_pixels: bool = True,
    *,
    video_stream_index: Optional[int] = None,
):
    """Demux a path already snapshotted by the public evidence entry point."""
    # H5 allowlist: the generic decoder also accepts pre-storage fixture paths;
    # evidence callers supply a digest and reach this only through a snapshot.
    p = Path(file_path).resolve()
    if expected_sha256 is not None:
        EvidenceReader().verify_path(p, expected_sha256)

    if PYAV_AVAILABLE:
        try:
            return _demux_with_pyav(
                p,
                expected_sha256=expected_sha256,
                retain_frame_pixels=retain_frame_pixels,
                video_stream_index=video_stream_index,
            )
        except (av.error.FFmpegError, OSError, ValueError) as exc:
            logger.warning("PyAV demux failed for %s; trying ffprobe/OpenCV fallback: %s", p, exc)

    return _demux_with_ffmpeg_cv(
        p,
        expected_sha256=expected_sha256,
        retain_frame_pixels=retain_frame_pixels,
        video_stream_index=video_stream_index,
    )


def decode_with_tier(
    tier: str,
    file_path: Union[str, Path],
    expected_sha256: str = None,
) -> List[FrameDemuxResult]:
    """Dispatch supported direct decoding and fail clearly for unbuilt tiers."""
    tier_value = getattr(tier, "value", tier)
    normalized_tier = str(tier_value).strip().upper().replace("TIER ", "")
    if normalized_tier == "A":
        return demux_and_decode_video(file_path, expected_sha256=expected_sha256)
    unimplemented = {
        "B": "raw elementary-stream demux with reconstructed timestamps",
        "C": "vendor conversion in a no-network container with a read-only evidence mount",
        "D": "degraded screen-capture ingest and its required output flag",
    }
    if normalized_tier in unimplemented:
        raise NotImplementedError(
            f"Decode tier {normalized_tier} is not implemented: {unimplemented[normalized_tier]}."
        )
    raise ValueError(f"Unknown decode tier {tier!r}; supported tier labels are A, B, C, and D.")


def _extract_decoded_frame_packet_mappings(
    file_path: Path,
    *,
    video_stream_index: Optional[int] = None,
) -> Optional[List[Dict[str, Optional[int]]]]:
    """Return display-order decoded frame packet `(pkt_pos, pkt_size)` bindings from ffprobe."""
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", _stream_selector(video_stream_index),
        "-show_frames",
        "-show_entries", "frame=pkt_pos,pkt_size,pkt_dts,pts",
        "-of", "json",
        str(file_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
        frames = json.loads(result.stdout).get("frames", [])
    except Exception as exc:
        logger.debug("ffprobe frame-packet mapping unavailable for %s: %s", file_path, exc)
        return None
    if not frames:
        return None

    def _opt_int(val: Any) -> Optional[int]:
        if val in (None, "N/A", ""):
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    return [
        {
            "pkt_pos": _opt_int(frame.get("pkt_pos")),
            "pkt_size": _opt_int(frame.get("pkt_size")),
            "pkt_dts": _opt_int(frame.get("pkt_dts")),
            "pts": _opt_int(frame.get("pts")),
        }
        for frame in frames
    ]


def _index_source_packets(raw_packet_info: List[Dict[str, Any]]):
    """Index container/elementary packet metadata by PTS, file offset, and `(offset, size)`."""
    from collections import defaultdict, deque

    packets_by_pts = defaultdict(deque)
    packets_by_position = defaultdict(deque)
    packets_by_pos_size = defaultdict(deque)
    duplicate_positions: set[int] = set()
    seen_positions: set[int] = set()
    for packet_info in raw_packet_info:
        try:
            packet_offset = int(packet_info["pos"])
            packet_size = int(packet_info["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if packet_offset < 0 or packet_size <= 0:
            continue
        flags = str(packet_info.get("flags", ""))
        raw_pts = packet_info.get("pts")
        raw_dts = packet_info.get("dts")
        packet_pts = int(raw_pts) if raw_pts not in (None, "N/A") else None
        packet_dts = int(raw_dts) if raw_dts not in (None, "N/A") else None
        item = {
            "pts": packet_pts,
            "dts": packet_dts,
            "offset": packet_offset,
            "size": packet_size,
            "flags": flags,
        }
        if "D" in flags:
            continue
        if packet_offset in seen_positions:
            duplicate_positions.add(packet_offset)
        seen_positions.add(packet_offset)
        packets_by_position[packet_offset].append(item)
        packets_by_pos_size[(packet_offset, packet_size)].append(item)
        if packet_pts is not None:
            packets_by_pts[packet_pts].append(item)
    return packets_by_pts, packets_by_position, packets_by_pos_size, duplicate_positions


def _bind_packet_by_pos_size(
    decoded_frame_packets: Optional[List[Dict[str, Optional[int]]]],
    frame_idx: int,
    packets_by_pos_size,
    packets_by_position,
    used_packet_positions: set,
    duplicate_positions: Optional[set] = None,
) -> Optional[Dict[str, Any]]:
    """Bind a display-order decoded frame to a unique unconsumed source packet."""
    if decoded_frame_packets is None or frame_idx >= len(decoded_frame_packets):
        return None
    mapping = decoded_frame_packets[frame_idx]
    pkt_pos = mapping.get("pkt_pos")
    pkt_size = mapping.get("pkt_size")
    if pkt_pos is None or pkt_pos < 0:
        return None
    if duplicate_positions and pkt_pos in duplicate_positions:
        return None
    if pkt_size is not None:
        if pkt_size <= 0:
            return None
        candidates = packets_by_pos_size.get((pkt_pos, pkt_size))
        if candidates:
            while candidates and candidates[0]["offset"] in used_packet_positions:
                candidates.popleft()
            if candidates:
                matched = candidates.popleft()
                used_packet_positions.add(matched["offset"])
                return matched
        return None
    candidates = packets_by_position.get(pkt_pos)
    if candidates:
        while candidates and candidates[0]["offset"] in used_packet_positions:
            candidates.popleft()
        if candidates:
            matched = candidates.popleft()
            used_packet_positions.add(matched["offset"])
            return matched
    return None


def _demux_with_pyav(
    file_path: Path,
    expected_sha256: str = None,
    retain_frame_pixels: bool = True,
    *,
    video_stream_index: Optional[int] = None,
) -> List[FrameDemuxResult]:
    """Demux and decode frames directly via PyAV C-bindings."""
    import av
    if expected_sha256 is not None:
        EvidenceReader().verify_path(file_path, expected_sha256)
    container = av.open(str(file_path))
    try:
        if video_stream_index is not None:
            matching_streams = [
                s for s in container.streams.video if int(s.index) == int(video_stream_index)
            ]
            if not matching_streams:
                raise ValueError(f"Requested video stream index {video_stream_index} not found in {file_path}")
            video_stream = matching_streams[0]
            raw_packet_info = extract_packet_info(file_path, video_stream_index=video_stream_index)
        else:
            video_stream = container.streams.video[0]
            raw_packet_info = extract_packet_info(file_path)
        results: List[FrameDemuxResult] = []
        packets_by_pts, packets_by_position, packets_by_pos_size, duplicate_positions = _index_source_packets(raw_packet_info)

        frame_idx = 0
        used_packet_positions = set()
        decoded_frame_packets: Optional[List[Dict[str, Optional[int]]]] = None
        decoded_frame_packets_checked = False
        raw_format_names = set(str(getattr(container.format, "name", "")).split(","))
        raw_elementary = bool(raw_format_names.intersection({"h264", "hevc"}))
        no_b_frames = int(getattr(video_stream.codec_context, "has_b_frames", 0) or 0) == 0
        with EvidenceReader().open_binary(file_path, expected_sha256) as raw_video:
            for packet in container.demux(video_stream):
                for frame in packet.decode():
                    pts = int(frame.pts) if frame.pts is not None else None
                    source_packet = None
                    if not raw_elementary and pts is not None:
                        pts_candidates = packets_by_pts.get(pts)
                        if pts_candidates and len(pts_candidates) == 1:
                            candidate = pts_candidates[0]
                            if (
                                candidate["offset"] not in used_packet_positions
                                and candidate["offset"] not in duplicate_positions
                            ):
                                source_packet = pts_candidates.popleft()
                                used_packet_positions.add(source_packet["offset"])

                    packet_pos = int(packet.pos) if packet.pos is not None and int(packet.pos) >= 0 else None
                    if source_packet is None and no_b_frames and not raw_elementary and packet_pos is not None:
                        if packet_pos not in duplicate_positions:
                            candidates = packets_by_position.get(packet_pos)
                            if candidates and len(candidates) == 1 and candidates[0]["offset"] not in used_packet_positions:
                                source_packet = candidates.popleft()
                                used_packet_positions.add(source_packet["offset"])

                    if source_packet is None:
                        if not decoded_frame_packets_checked:
                            decoded_frame_packets = _extract_decoded_frame_packet_mappings(
                                file_path, video_stream_index=video_stream_index
                            )
                            decoded_frame_packets_checked = True
                        source_packet = _bind_packet_by_pos_size(
                            decoded_frame_packets,
                            frame_idx,
                            packets_by_pos_size,
                            packets_by_position,
                            used_packet_positions,
                            duplicate_positions=duplicate_positions,
                        )

                    if source_packet is None and expected_sha256 is not None:
                        raise ValueError(
                            f"Decoded frame {frame_idx} has no unambiguous original packet PTS or position mapping"
                        )
                    if source_packet is None and raw_packet_info and decoded_frame_packets is not None:
                        raise ValueError(
                            f"Decoded frame {frame_idx} has conflicting or duplicate packet binding"
                        )
                    pts_kind = "container"
                    source_pts_missing = False
                    if source_packet is None:
                        packet_offset = None
                        packet_size = len(bytes(packet))
                        dts = int(packet.dts) if packet.dts is not None else (pts if pts is not None else frame_idx * 40000)
                        pkt_bytes = bytes(packet)
                        pts = pts if pts is not None else frame_idx * 40000
                    else:
                        packet_offset = source_packet["offset"]
                        packet_size = source_packet["size"]
                        source_pts_missing = source_packet["pts"] is None
                        if source_pts_missing:
                            pts = None
                        else:
                            pts = source_packet["pts"]
                        dts = source_packet["dts"] if source_packet["dts"] is not None else pts
                        raw_video.seek(packet_offset)
                        pkt_bytes = raw_video.read(packet_size)
                        if len(pkt_bytes) != packet_size:
                            raise ValueError(f"Could not read complete raw packet for decoded frame {frame_idx}")
                    if raw_elementary or source_pts_missing or pts is None:
                        pts = frame_idx
                        dts = frame_idx
                        pts_kind = "synthetic_frame_ordinal"
                    pkt_hash = hashlib.sha256(pkt_bytes).hexdigest()
                    native_hash, native_pix_fmt, bit_depth = _compute_native_plane_hash(frame)
                    img_bgr = frame.to_ndarray(format="bgr24")
                    contiguous = np.ascontiguousarray(img_bgr)
                    decoded_hash = hashlib.sha256(contiguous.tobytes()).hexdigest()

                    results.append(
                        FrameDemuxResult(
                            frame_index=frame_idx,
                            pts=pts,
                            dts=dts,
                            packet_size=packet_size,
                            packet_offset=packet_offset,
                            packet_hash=pkt_hash,
                            decoded_hash=decoded_hash,
                            frame_ndarray=img_bgr if retain_frame_pixels else None,
                            pts_kind=pts_kind,
                            native_decoded_hash=native_hash,
                            native_pix_fmt=native_pix_fmt,
                            bit_depth=bit_depth,
                        )
                    )
                    frame_idx += 1
        if (
            expected_sha256 is not None
            and decoded_frame_packets is not None
            and len(results) != len(decoded_frame_packets)
        ):
            raise ValueError(
                f"Decoded frame count mismatch against frame packet mappings ({len(results)} != {len(decoded_frame_packets)})"
            )
        return results
    finally:
        container.close()


def _demux_with_ffmpeg_cv(
    file_path: Path,
    expected_sha256: str = None,
    retain_frame_pixels: bool = True,
    *,
    video_stream_index: Optional[int] = None,
) -> List[FrameDemuxResult]:
    """Demux with ffprobe and decode via a managed FFmpeg process.

    Keeping damaged-stream diagnostics inside a child process with stderr sent
    to DEVNULL avoids native FFmpeg writes to pytest's short-lived Windows fd
    capture handles. The child and its stdout pipe are always closed/reaped.
    """
    if expected_sha256 is not None:
        EvidenceReader().verify_path(file_path, expected_sha256)

    if video_stream_index is not None:
        packets = extract_packet_info(file_path, video_stream_index=video_stream_index)
        stream_info = probe_video_stream(file_path, video_stream_index=video_stream_index)
    else:
        packets = extract_packet_info(file_path)
        stream_info = probe_video_stream(file_path)
    _, packets_by_position, packets_by_pos_size, duplicate_positions = _index_source_packets(packets)
    format_names = set(str(
        stream_info.get("raw_metadata", {}).get("format", {}).get("format_name", "")
    ).split(","))
    is_raw_elementary = bool(format_names.intersection({"h264", "hevc"}))
    video_streams = [
        s for s in stream_info.get("raw_metadata", {}).get("streams", [])
        if s.get("codec_type") == "video"
    ]
    selected_stream = (
        next((s for s in video_streams if int(s.get("index", -1)) == int(video_stream_index)), {})
        if video_stream_index is not None
        else (video_streams[0] if video_streams else {})
    )
    has_b_frames = int(selected_stream.get("has_b_frames", 0) or 0) > 0
    decoded_frame_packets: Optional[List[Dict[str, Optional[int]]]] = None
    if packets and (has_b_frames or is_raw_elementary):
        decoded_frame_packets = _extract_decoded_frame_packet_mappings(
            file_path, video_stream_index=video_stream_index
        )
    used_packet_positions: set = set()
    width = int(stream_info["width"])
    height = int(stream_info["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid decoded frame size {width}x{height} for {file_path}")
    frame_size = width * height * 3
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(file_path),
        "-map", f"0:{_stream_selector(video_stream_index)}" if video_stream_index is not None else "0:v:0",
        "-fps_mode", "passthrough",
        "-an", "-sn", "-dn",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    results: List[FrameDemuxResult] = []
    frame_idx = 0
    try:
        if process.stdout is None:
            raise OSError("FFmpeg decoder stdout pipe was not created")
        with EvidenceReader().open_binary(file_path, expected_sha256) as f_raw:
            while True:
                raw_frame = bytearray()
                while len(raw_frame) < frame_size:
                    chunk = process.stdout.read(frame_size - len(raw_frame))
                    if not chunk:
                        break
                    raw_frame.extend(chunk)
                if not raw_frame:
                    break
                if len(raw_frame) != frame_size:
                    raise OSError(
                        f"FFmpeg returned a partial frame at index {frame_idx}: "
                        f"{len(raw_frame)} bytes, expected {frame_size}"
                    )
                frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3)).copy()

                # Keep missing timestamps missing as time. The ordinal fallback
                # is an ordering index only and must never masquerade as seconds.
                pts = None
                dts = None
                pts_kind = "container"
                pkt_size = 0
                packet_offset = None
                packet_bytes = b""

                matched_pkt: Optional[Dict[str, Any]] = None
                if decoded_frame_packets is not None:
                    matched_pkt = _bind_packet_by_pos_size(
                        decoded_frame_packets,
                        frame_idx,
                        packets_by_pos_size,
                        packets_by_position,
                        used_packet_positions,
                        duplicate_positions=duplicate_positions,
                    )
                    if matched_pkt is None and expected_sha256 is not None:
                        raise ValueError(
                            f"Decoded frame {frame_idx} has no unambiguous original packet position mapping"
                        )
                elif frame_idx < len(packets):
                    raw_pkt = packets[frame_idx]
                    raw_pts = raw_pkt.get("pts")
                    raw_dts = raw_pkt.get("dts")
                    raw_pos = raw_pkt.get("pos")
                    raw_size = int(raw_pkt.get("size", 0) or 0)
                    raw_pos_int = int(raw_pos) if raw_pos not in (None, "N/A") else None
                    if raw_pos_int is not None and (
                        raw_pos_int < 0
                        or raw_size <= 0
                        or raw_pos_int in used_packet_positions
                        or raw_pos_int in duplicate_positions
                    ):
                        if expected_sha256 is not None:
                            raise ValueError(
                                f"Decoded frame {frame_idx} has conflicting or duplicate source packet metadata"
                            )
                        matched_pkt = None
                    else:
                        if raw_pos_int is not None:
                            used_packet_positions.add(raw_pos_int)
                        matched_pkt = {
                            "pts": int(raw_pts) if raw_pts not in (None, "N/A") else None,
                            "dts": int(raw_dts) if raw_dts not in (None, "N/A") else None,
                            "offset": raw_pos_int,
                            "size": raw_size,
                        }

                if matched_pkt is not None:
                    pts = matched_pkt.get("pts")
                    dts = matched_pkt.get("dts")
                    pkt_size = int(matched_pkt.get("size", 0))
                    pkt_pos = matched_pkt.get("offset")
                    if pkt_pos is not None:
                        try:
                            pos = int(pkt_pos)
                            packet_offset = pos
                            f_raw.seek(pos)
                            packet_bytes = f_raw.read(pkt_size)
                            if len(packet_bytes) != pkt_size and expected_sha256 is not None:
                                raise ValueError(
                                    f"Could not read complete raw packet at frame {frame_idx} ({len(packet_bytes)} != {pkt_size})"
                                )
                        except (OSError, TypeError, ValueError) as exc:
                            logger.warning("Could not read raw packet at offset %r in %s: %s", pkt_pos, file_path, exc)
                            if expected_sha256 is not None:
                                raise ValueError(
                                    f"Cannot verify raw packet bytes at frame {frame_idx} for evidence file {file_path}"
                                ) from exc
                            packet_bytes = b""

                if not packet_bytes:
                    if expected_sha256 is not None:
                        raise ValueError(
                            f"Raw packet bytes are unavailable at frame {frame_idx} for evidence file {file_path}"
                        )
                    logger.warning("Packet bytes unavailable at frame %s; using non-evidence fallback digest", frame_idx)
                    packet_bytes = f"PACKET-{frame_idx}-{pts}".encode("utf-8")

                if is_raw_elementary:
                    if matched_pkt is None:
                        raise ValueError("Raw elementary stream decoded frame has no source packet mapping")
                    pts_kind = "synthetic_frame_ordinal"
                    pts = frame_idx
                    dts = frame_idx
                elif pts is None:
                    pts = frame_idx
                    dts = frame_idx
                    pts_kind = "synthetic_frame_ordinal"

                packet_hash = hashlib.sha256(packet_bytes).hexdigest()

                # Decoded pixel buffer hash
                contiguous = np.ascontiguousarray(frame)
                decoded_hash = hashlib.sha256(contiguous.tobytes()).hexdigest()

                results.append(
                    FrameDemuxResult(
                        frame_index=frame_idx,
                        pts=pts,
                        dts=dts,
                        packet_size=len(packet_bytes),
                        packet_offset=packet_offset,
                        packet_hash=packet_hash,
                        decoded_hash=decoded_hash,
                        frame_ndarray=frame if retain_frame_pixels else None,
                        pts_kind=pts_kind,
                    )
                )
                frame_idx += 1
        return_code = process.wait(timeout=120)
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
        if (
            expected_sha256 is not None
            and decoded_frame_packets is not None
            and len(results) != len(decoded_frame_packets)
        ):
            raise ValueError(
                f"Decoded frame count mismatch against frame packet mappings ({len(results)} != {len(decoded_frame_packets)})"
            )
        if is_raw_elementary and len(results) != len(packets):
            raise ValueError(
                f"Raw elementary-stream packet/frame count mismatch ({len(packets)} packets, {len(results)} frames); no evidence result is complete"
            )
    finally:
        if process.stdout is not None:
            process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()
    return results
