"""
M1: Video Format & Stream Probing.
Uses magic bytes, python-magic/libmagic, and ffprobe/MediaInfo to inspect container and codec parameters.
"""

from collections import Counter
import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, verified_snapshot_path

try:
    import magic
    MAGIC_AVAILABLE = True
except ImportError:
    MAGIC_AVAILABLE = False

logger = logging.getLogger(__name__)


def detect_magic_signature(file_path: Union[str, Path], expected_sha256: str = None) -> str:
    """
    Detect container/file MIME type.
    Uses libmagic when available, with fallback to binary signature parsing.
    """
    # H5 allowlist: generic candidates are allowed; intake supplies the stored digest.
    p = Path(file_path)
    if MAGIC_AVAILABLE:
        try:
            if expected_sha256 is not None:
                with verified_snapshot_path(p, expected_sha256) as snapshot_path:
                    return magic.from_file(str(snapshot_path), mime=True)
            return magic.from_file(str(p), mime=True)
        except (OSError, magic.MagicException) as exc:
            logger.warning("libmagic probe failed for %s; using signature bytes: %s", p, exc)

    # Standard fallback on first 16 bytes
    head = EvidenceReader().read_prefix(p, 16, expected_sha256)
    if b"ftyp" in head:
        return "video/mp4"
    elif head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/x-matroska"
    elif head.startswith(b"RIFF") and b"AVI " in head:
        return "video/x-msvideo"
    elif head.startswith(b"\x00\x00\x00\x01") or head.startswith(b"\x00\x00\x01"):
        return "video/raw-h264-h265"
    return "application/octet-stream"


def _reconcile_edit_list_discard_packets(
    file_path: str,
    stream_index: int,
    declared_nb_frames: int,
    read_nb_frames: int,
) -> Tuple[int, bool]:
    """Verify edit-list discard ('D') packets strictly match excluded decoded frames."""
    try:
        pkt_probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                str(stream_index),
                "-show_packets",
                "-show_entries",
                "packet=stream_index,flags,pos,size,pts,dts",
                "-of",
                "json",
                file_path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        packet_rows = json.loads(pkt_probe.stdout).get("packets", [])
    except Exception:
        return 0, False

    if not packet_rows:
        return 0, False
    for pkt in packet_rows:
        pkt_stream = pkt.get("stream_index")
        if pkt_stream is not None and int(pkt_stream) != stream_index:
            return 0, False

    discard_packets = [pkt for pkt in packet_rows if "D" in str(pkt.get("flags", ""))]
    kept_packets = [pkt for pkt in packet_rows if "D" not in str(pkt.get("flags", ""))]
    discard_count = len(discard_packets)

    if (
        discard_count <= 0
        or len(packet_rows) != declared_nb_frames
        or len(kept_packets) != read_nb_frames
    ):
        return discard_count, False

    try:
        frm_probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                str(stream_index),
                "-show_frames",
                "-show_entries",
                "frame=stream_index,pkt_pos,pkt_size",
                "-of",
                "json",
                file_path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        frame_rows = json.loads(frm_probe.stdout).get("frames", [])
    except Exception:
        return discard_count, False

    if len(frame_rows) != read_nb_frames:
        return discard_count, False

    def _pkt_key(row: Dict[str, Any], pos_key: str, size_key: str) -> Optional[Tuple[int, int]]:
        raw_pos = row.get(pos_key)
        raw_size = row.get(size_key)
        if raw_pos in (None, "N/A", "") or raw_size in (None, "N/A", ""):
            return None
        try:
            pos_val = int(raw_pos)
            size_val = int(raw_size)
        except (TypeError, ValueError):
            return None
        if pos_val < 0 or size_val <= 0:
            return None
        return (pos_val, size_val)

    discard_keys = []
    for pkt in discard_packets:
        key = _pkt_key(pkt, "pos", "size")
        if key is None:
            return discard_count, False
        discard_keys.append(key)

    kept_keys = []
    for pkt in kept_packets:
        key = _pkt_key(pkt, "pos", "size")
        if key is None:
            return discard_count, False
        kept_keys.append(key)

    decoded_keys = []
    for frm in frame_rows:
        frm_stream = frm.get("stream_index")
        if frm_stream is not None and int(frm_stream) != stream_index:
            return discard_count, False
        key = _pkt_key(frm, "pkt_pos", "pkt_size")
        if key is None:
            return discard_count, False
        decoded_keys.append(key)

    if not set(discard_keys).isdisjoint(decoded_keys):
        return discard_count, False
    if Counter(kept_keys) != Counter(decoded_keys):
        return discard_count, False

    return discard_count, True


def probe_video_stream(
    file_path: Union[str, Path],
    expected_sha256: str = None,
    *,
    video_stream_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run ffprobe (and optional MediaInfo) to extract stream, codec, and timing details.
    """
    # H5 allowlist: ffprobe accepts a path, gated by EvidenceReader for stored inputs.
    if expected_sha256 is not None:
        with verified_snapshot_path(file_path, expected_sha256) as snapshot_path:
            return probe_video_stream(snapshot_path, video_stream_index=video_stream_index)
    p = str(Path(file_path).resolve())
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-count_frames",
        "-show_format",
        "-show_streams",
        p
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=120)
    data = json.loads(res.stdout)

    video_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError(f"No video stream found in file: {file_path}")
    if video_stream_index is not None:
        matched = [s for s in video_streams if int(s.get("index", -1)) == int(video_stream_index)]
        if not matched:
            raise ValueError(f"Requested video stream index {video_stream_index} not found in {file_path}")
        video_stream = matched[0]
    else:
        video_stream = video_streams[0]

    # Distinguish container nominal rate from the average rate observed by
    # FFprobe. The nominal r_frame_rate is not necessarily the capture cadence.
    r_frame_rate = video_stream.get("r_frame_rate", "25/1")
    try:
        if "/" in r_frame_rate:
            num, den = map(float, r_frame_rate.split("/"))
            nominal_fps = num / den if den != 0 else 25.0
        else:
            nominal_fps = float(r_frame_rate)
    except (TypeError, ValueError, ZeroDivisionError):
        nominal_fps = 25.0

    avg_frame_rate = video_stream.get("avg_frame_rate", "0/0")
    try:
        avg_num, avg_den = map(float, avg_frame_rate.split("/"))
        average_fps = avg_num / avg_den if avg_den else None
    except (TypeError, ValueError, ZeroDivisionError):
        average_fps = None
    # Preserve the existing fps field as the best observed average when
    # available, while exposing the nominal value separately for audit.
    fps = average_fps if average_fps and average_fps > 0 else nominal_fps

    duration = float(video_stream.get("duration") or data.get("format", {}).get("duration", 0.0))
    # Prefer container-declared nb_frames to catch frame drops or corrupt packets.
    # On streaming RTSP MP4 captures (such as the Axis sample), container nb_frames
    # can be stale or inaccurate from live session closing; use counted frames there.
    format_tags = data.get("format", {}).get("tags", {})
    is_streamed_capture = (
        format_tags.get("comment") == "rtsp-server"
        or format_tags.get("title") == "Session streamed with GStreamer"
    )
    raw_nb_frames = video_stream.get("nb_frames")
    raw_nb_read_frames = video_stream.get("nb_read_frames")
    declared_nb_frames = int(raw_nb_frames) if str(raw_nb_frames).isdigit() else None
    read_nb_frames = int(raw_nb_read_frames) if str(raw_nb_read_frames).isdigit() else None
    edit_list_discard_packets = 0
    if is_streamed_capture and raw_nb_read_frames not in (None, "N/A", "0", 0):
        frame_count_value = raw_nb_read_frames
        frame_count_source = "nb_read_frames_streamed_capture"
    elif (
        declared_nb_frames is not None
        and read_nb_frames is not None
        and declared_nb_frames > read_nb_frames > 0
    ):
        stream_index = int(video_stream.get("index", 0))
        edit_list_discard_packets, reconcile_ok = _reconcile_edit_list_discard_packets(
            p, stream_index, declared_nb_frames, read_nb_frames
        )
        if reconcile_ok:
            frame_count_value = read_nb_frames
            frame_count_source = "nb_read_frames_edit_list_adjusted"
        else:
            frame_count_value = raw_nb_frames
            frame_count_source = "nb_frames"
    else:
        has_declared = raw_nb_frames not in (None, "N/A", "")
        frame_count_value = raw_nb_frames if has_declared else raw_nb_read_frames
        frame_count_source = "nb_frames" if has_declared else "nb_read_frames"
    nb_frames = int(frame_count_value) if frame_count_value not in (None, "N/A") else 0

    return {
        "codec_name": video_stream.get("codec_name", "unknown"),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": fps,
        "nominal_fps": nominal_fps,
        "average_fps": average_fps,
        "frame_rate_source": "avg_frame_rate" if average_fps and average_fps > 0 else "r_frame_rate_nominal",
        "total_frames": nb_frames,
        "frame_count_source": frame_count_source,
        "declared_nb_frames": declared_nb_frames,
        "edit_list_discard_packet_count": edit_list_discard_packets,
        "selected_stream_index": int(video_stream.get("index", 0)),
        "video_stream_count": len(video_streams),
        "duration_seconds": duration,
        "scan_type": "interlaced" if video_stream.get("field_order") in ["tt", "bb", "tb", "bt"] else "progressive",
        "color_space": video_stream.get("color_space", "bt709"),
        "bitrate": int(video_stream.get("bit_rate") or data.get("format", {}).get("bit_rate", 0)),
        "raw_metadata": data
    }
