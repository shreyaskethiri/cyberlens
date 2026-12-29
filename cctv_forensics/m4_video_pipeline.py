"""Windows-only, bounded-memory MP4 evidence-to-M4 video pipeline.

The source is verified before processing. The source and signed manifest are
never edited. Frame timing is either observed container PTS or explicitly
derived from the frame rate; neither is represented as a camera clock.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
from fractions import Fraction
from itertools import chain, groupby, islice
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import sys
from typing import Callable

import av
import cv2
import numpy as np
import psutil

from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.format_probe import probe_video_stream
from cctv_forensics.m3_engine.operations.d0_clahe_gamma import CLAHEGammaOperation
from cctv_forensics.m4_geometry.models import compute_backward_mapping_grid
from cctv_forensics.m4_geometry.resampler import single_resample_warp
from cctv_forensics.m4_geometry.schemas import CameraLensModel, RollingShutterParams
from cctv_forensics.m2_integrity.evidence_reader import verified_snapshot_path
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.shared.crypto import load_private_key_pem
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.verifier.standalone_verifier import verify_bundle, verify_ed25519_sig
from m4_standalone.geometry import Homography
from m4_standalone.p4_data import image_sha
from m4_standalone.p4_pipeline import actual_estimate, prepare_source_features
from m4_standalone.p4_reliability import (
    ReliabilityPolicy, decide, measure, prepare_reference_diagnostics,
)
from m4_standalone.renderer import render_reference
from m4_standalone.interlace import separate_fields


class ProcessingCancelled(RuntimeError):
    """The operator cancelled a derived job; retained staging is not published."""


def _calibration_config(lens: dict | None, rolling: dict | None):
    """Accept only explicit, finite camera parameters; never use model defaults."""
    lens_model = None
    rolling_model = None
    if lens is not None:
        fields = {"fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2", "provenance"}
        if type(lens) is not dict or set(lens) != fields:
            raise ValueError("Lens correction requires explicit intrinsics, coefficients and provenance")
        if (any(type(lens[key]) not in (int, float) or not math.isfinite(lens[key])
                for key in fields - {"provenance"})
                or lens["fx"] <= 0 or lens["fy"] <= 0
                or type(lens["provenance"]) is not str or not lens["provenance"].strip()):
            raise ValueError("Lens calibration values must be finite and have positive focal lengths")
        lens_model = CameraLensModel.model_validate(lens)
    if rolling is not None:
        fields = {"readout_time_s", "scan_direction", "velocity_xy", "provenance"}
        if type(rolling) is not dict or set(rolling) != fields:
            raise ValueError("Rolling-shutter correction requires explicit readout, motion, direction and provenance")
        velocity = rolling["velocity_xy"]
        if (type(rolling["readout_time_s"]) not in (int, float)
                or not math.isfinite(rolling["readout_time_s"])
                or rolling["readout_time_s"] <= 0
                or rolling["scan_direction"] not in {"top_to_bottom", "bottom_to_top"}
                or type(velocity) not in (list, tuple) or len(velocity) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in velocity)
                or type(rolling["provenance"]) is not str or not rolling["provenance"].strip()):
            raise ValueError("Rolling-shutter parameters must be finite and explicit")
        rolling_model = RollingShutterParams.model_validate({
            key: rolling[key] for key in fields - {"provenance"}
        })
    return lens_model, rolling_model
from m4_standalone.subject_lock import lock_subject_translation
from m4_standalone.temporal import (
    analysis_mask, detect_events, infer_translation_compensated_masks,
)

_TIME_BASE = Fraction(1, 1_000_000)
_POLICY = ReliabilityPolicy(.75, .5, .25, .85)


def _analysis_layout(width: int, height: int) -> tuple[int, int, np.ndarray]:
    """Bound estimation only; output pixels remain at the verified source size."""
    scale = min(1.0, 1280 / max(width, height), 720 / min(width, height))
    analysis_width = max(8, round(width * scale))
    analysis_height = max(8, round(height * scale))
    sx, sy = analysis_width / width, analysis_height / height
    native_to_analysis = np.array([
        [sx, 0., (sx - 1.) / 2.],
        [0., sy, (sy - 1.) / 2.],
        [0., 0., 1.],
    ], dtype=np.float64)
    return analysis_width, analysis_height, native_to_analysis


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _common_valid_crop(mask: np.ndarray) -> dict:
    """Largest fully valid axis-aligned rectangle, with deterministic ties.

    The intersection mask is source coverage, never synthesized pixels. A
    rectangle is optional because projective warps can leave no shared area.
    """
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.size:
        raise ValueError("Common-valid mask must be a nonempty boolean image")
    height, width = mask.shape
    heights = np.zeros(width, dtype=np.int32)
    best = (0, 0, 0, 0)  # x, y, width, height
    best_area = 0
    for y, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(width + 1):
            current = int(heights[x]) if x < width else 0
            start = x
            while stack and stack[-1][1] > current:
                left, column_height = stack.pop()
                area = column_height * (x - left)
                candidate = (left, y + 1 - column_height, x - left, column_height)
                if area > best_area or (area == best_area and candidate[:2] < best[:2]):
                    best_area, best = area, candidate
                start = left
            if current and (not stack or stack[-1][1] < current):
                stack.append((start, current))
    return {
        "rectangle_xywh": list(best) if best_area else None,
        "retained_fraction": best_area / mask.size,
        "lost_fraction": 1 - best_area / mask.size,
        "common_valid_fraction": int(mask.sum()) / mask.size,
        "policy": "LARGEST_FULLY_VALID_RECTANGLE_NO_ZOOM",
    }


def _probe_interpolated_view(path: Path, expected_count: int,
                             width: int, height: int) -> dict:
    with av.open(str(path)) as media:
        streams = media.streams.video
        if (len(streams) != 1 or streams[0].codec_context.name != "h264"
                or streams[0].width != width or streams[0].height != height):
            raise ValueError("Interpolated viewing MP4 has unexpected video format")
        count = sum(1 for _ in media.decode(video=0))
    if count != expected_count:
        raise ValueError("Interpolated viewing MP4 frame count differs from field sequence")
    return {"frame_count": count, "codec": "h264", "width": width, "height": height}


def _bundle_bytes(bundle: dict) -> bytes:
    # Preserve Python's exact integers in the archived JSON. The M1/M2
    # signature verifier applies its own established canonicalization.
    return json.dumps(bundle, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _timeline(frames, video_stream: dict) -> tuple[list[float], str, float]:
    try:
        time_base = Fraction(video_stream["time_base"])
        rate = Fraction(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
        if time_base <= 0 or rate <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("MP4 has no usable time base and nominal frame rate") from exc
    observed = [float(frame.pts * time_base) for frame in frames]
    if (all(frame.pts_kind == "container" for frame in frames)
            and all(math.isfinite(v) for v in observed)
            and all(b > a for a, b in zip(observed, observed[1:]))):
        intervals = np.diff(observed)
        return observed, "observed_container_pts_not_device_time", float(np.median(intervals))
    # A missing or nonmonotonic PTS cannot be silently called recorded time.
    # Preserve original signed PTS in the per-frame ledger; use a separate
    # playback clock explicitly classified as assumed.
    step = float(1 / rate)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("MP4 has no usable assumed playback cadence")
    return [index * step for index in range(len(frames))], "derived_assumed_nominal_frame_rate", step


def _source_depths(video_stream: dict, records, *, allow_downconversion: bool = False) -> tuple[list[int], list[int]]:
    native_depths = sorted({record.bit_depth for record in records
                            if record.bit_depth is not None})
    try:
        format_depths = sorted({component.bits for component in
                                av.VideoFormat(video_stream.get("pix_fmt")).components})
    except (ValueError, TypeError) as exc:
        raise ValueError("Source pixel format cannot be validated") from exc
    if (len(format_depths) != 1 or format_depths[0] < 8 or format_depths[0] > 16 or
            any(depth != format_depths[0] for depth in native_depths)):
        raise ValueError("Source pixel component depths are inconsistent or unsupported")
    if format_depths != [8] and not allow_downconversion:
        raise ValueError("Source exceeds gray8 processing depth; explicit downconversion opt-in required")
    return format_depths, native_depths


def _field_timeline(timeline: list[float], nominal_interval: float) -> list[float]:
    """Derive two display instants per woven frame; never call them recorded time."""
    output = []
    for index, first in enumerate(timeline):
        span = (timeline[index + 1] - first if index + 1 < len(timeline)
                else nominal_interval)
        if not math.isfinite(span) or span <= 0:
            raise ValueError("Interlaced field timing cannot be derived safely")
        output.extend((first, first + span / 2))
    return output


def _processing_frames(decoded, field_order: str | None):
    if field_order is None:
        yield from decoded
        return
    declared = "top_first" if field_order == "tt" else "bottom_first"
    for frame in decoded:
        pair = separate_fields(frame, declared_order=declared)
        yield pair.first
        yield pair.second


def _decoded_bgr_frames(path: Path, records, width: int, height: int,
                        *, use_pyav: bool = False):
    if use_pyav:
        # M1 hashes PyAV's bgr24 conversion. FFmpeg's raw bgr24 conversion can
        # round 10-bit samples differently, so replay the exact M1 decoder API.
        with av.open(str(path)) as source:
            decoded = source.decode(video=0)
            for index, expected in enumerate(records):
                frame = next(decoded, None)
                if frame is None:
                    raise ValueError(f"PyAV returned too few frames at index {index}")
                bgr = np.ascontiguousarray(frame.to_ndarray(format="bgr24"))
                if bgr.shape != (height, width, 3) or hashlib.sha256(bgr.tobytes()).hexdigest() != expected.decoded_hash:
                    raise ValueError(f"Decoded frame {index} differs from the verified M1 pixels")
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if next(decoded, None) is not None:
                raise ValueError("PyAV decoded more frames than the signed M1 record")
        return
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
        "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = width * height * 3
    try:
        if process.stdout is None:
            raise OSError("FFmpeg decode pipe is unavailable")
        for index, expected in enumerate(records):
            pixels = bytearray()
            while len(pixels) < size:
                part = process.stdout.read(size - len(pixels))
                if not part:
                    break
                pixels.extend(part)
            if len(pixels) != size:
                raise ValueError(f"FFmpeg returned an incomplete decoded frame at index {index}")
            if hashlib.sha256(pixels).hexdigest() != expected.decoded_hash:
                raise ValueError(f"Decoded frame {index} differs from the verified M1 pixels")
            yield cv2.cvtColor(np.frombuffer(pixels, np.uint8).reshape(height, width, 3),
                               cv2.COLOR_BGR2GRAY)
        if process.stdout.read(1):
            raise ValueError("FFmpeg decoded more frames than the signed M1 record")
        process.stdout.close()
        if process.wait(timeout=120) != 0:
            raise ValueError("FFmpeg could not complete source decoding")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def _open_encoder(path: Path, codec: str, width: int, height: int, rate: Fraction):
    output = av.open(str(path), "w")
    stream = output.add_stream(codec, rate=rate)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "gray" if codec == "ffv1" else "yuv420p"
    stream.time_base = _TIME_BASE
    stream.codec_context.time_base = _TIME_BASE
    stream.codec_context.thread_count = 1
    if codec in {"libx264", "libx265"}:
        stream.options = {"crf": "18", "preset": "medium"}
        if codec == "libx265":
            stream.options["x265-params"] = "frame-threads=1:pools=none"
    return output, stream


def _encode_frame(output, stream, image: np.ndarray, pts_us: int):
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="gray")
    frame.pts = pts_us
    frame.time_base = _TIME_BASE
    for packet in stream.encode(frame):
        output.mux(packet)


def _finish_encoder(output, stream):
    for packet in stream.encode(None):
        output.mux(packet)
    output.close()


def _probe_export(path: Path, expected_count: int, expected_pts_us: list[int] | None = None) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,nb_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ]
    probe = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        raise ValueError("Derived video cannot be probed")
    data = json.loads(probe.stdout)
    timestamps = [float(f["best_effort_timestamp_time"]) for f in data.get("frames", [])]
    if len(timestamps) != expected_count or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Derived video frame count or order differs from the ledger")
    if expected_pts_us is not None and any(
        abs(observed - expected / 1_000_000) > .002
        for observed, expected in zip(timestamps, expected_pts_us)
    ):
        raise ValueError("Derived video presentation timing differs from the ledger")
    return {"codec": data["streams"][0]["codec_name"], "frame_count": len(timestamps),
            "first_pts_seconds": timestamps[0], "last_pts_seconds": timestamps[-1]}


def _verify_lossless(path: Path, expected_hashes: list[str], width: int, height: int):
    with av.open(str(path)) as source:
        decoded = source.decode(video=0)
        for index, expected in enumerate(expected_hashes):
            frame = next(decoded, None)
            if frame is None:
                raise ValueError("Lossless derivative has too few frames")
            gray = frame.to_ndarray(format="gray")
            if gray.shape != (height, width) or image_sha(gray) != expected:
                raise ValueError(f"Lossless derivative differs at frame {index}")
        if next(decoded, None) is not None:
            raise ValueError("Lossless derivative has extra frames")


def run_verified_mp4_enhancement(
    bundle: dict,
    source_path: str | Path,
    output_dir: str | Path,
    *,
    trusted_fingerprint: str,
    allow_non_independent_timestamp: bool = False,
    playback_codec: str = "h264",
    osd_roi: tuple[int, int, int, int] | None = None,
    osd_roi_source: str | None = None,
    subject_roi: tuple[int, int, int, int] | None = None,
    lens_calibration: dict | None = None,
    rolling_shutter_calibration: dict | None = None,
    interlace_mode: str = "auto",
    interpolated_view_filter: str | None = None,
    infer_foreground: bool = False,
    photometric_params: dict | None = None,
    allow_high_bit_depth_downconversion: bool = False,
    signer=None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> Path:
    """Process a complete MP4 into lossless FFV1 and playable H.264/H.265.

    An interrupted run retains a staging directory for diagnosis. The final
    directory is published only after all outputs and checks succeed.
    """
    if os.name != "nt":
        raise OSError("This processing path is supported on Windows only")
    start_time = time.perf_counter()
    stage_times: dict[str, float] = {}

    def check_cancel() -> None:
        if cancel_requested is not None and cancel_requested():
            raise ProcessingCancelled("Operator cancelled the derived job")

    def progress(stage: str, processed: int = 0, total: int = 0) -> None:
        check_cancel()
        if progress_callback is not None:
            progress_callback(stage, processed, total)

    progress("VERIFY_SOURCE")
    if playback_codec not in {"h264", "h265"}:
        raise ValueError("Playback codec must be h264 or h265")
    if interlace_mode not in {"auto", "reject"}:
        raise ValueError("Interlace mode must be auto or reject")
    if interpolated_view_filter not in {None, "yadif", "bwdif"}:
        raise ValueError("Interpolated view must be yadif, bwdif or disabled")
    if not isinstance(trusted_fingerprint, str) or len(trusted_fingerprint) != 64:
        raise ValueError("Explicit trusted signer fingerprint is required")
    if signer is None:
        raise ValueError("Derived-artifact signer is required")
    if type(infer_foreground) is not bool or type(allow_non_independent_timestamp) is not bool:
        raise ValueError("Invalid processing policy")
    if type(allow_high_bit_depth_downconversion) is not bool:
        raise ValueError("High-bit-depth conversion policy must be explicit")
    lens_model, rolling_model = _calibration_config(
        lens_calibration, rolling_shutter_calibration)
    photometric = None
    if photometric_params is not None:
        if not isinstance(photometric_params, dict):
            raise ValueError("M3 photometric parameters must be an object")
        photometric = CLAHEGammaOperation()
        photometric.validate_params(photometric_params)
    if (osd_roi is None) != (osd_roi_source is None):
        raise ValueError("OSD ROI and its provenance must be supplied together")
    if osd_roi_source is not None and (not isinstance(osd_roi_source, str) or not osd_roi_source.strip()):
        raise ValueError("OSD ROI provenance is invalid")
    if subject_roi is not None and (
        type(subject_roi) not in (tuple, list) or len(subject_roi) != 4
        or any(type(value) is not int for value in subject_roi)
    ):
        raise ValueError("Subject ROI must contain four integer values")
    source = Path(source_path)
    destination = Path(output_dir)
    if destination.exists() or not destination.parent.is_dir():
        raise FileExistsError("Final output must be absent and its parent must exist")
    verification = verify_bundle(bundle, raw_video_path=str(source),
                                 trusted_fingerprint=trusted_fingerprint)
    verdict = verification.get("verdict")
    if (verdict != "PASS" and not (
            allow_non_independent_timestamp and verdict == "TIMESTAMP_NOT_INDEPENDENT")) or verification.get("all_failures"):
        raise ValueError(f"M2 bundle verification did not authorize processing: {verdict}")
    stage_times["source_verification"] = round(time.perf_counter() - start_time, 3)
    progress("PROBE_AND_DEMUX")
    manifest = bundle["manifest"]
    signer_fp = hashlib.sha256(signer.public_key_pem.strip().encode()).hexdigest()
    if signer_fp != trusted_fingerprint.lower():
        raise ValueError("Derived-artifact signer differs from trusted evidence signer")

    staging = Path(tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=destination.parent))
    try:
        bundle_bytes = _bundle_bytes(bundle)
        with (staging / "source_bundle.json").open("xb") as stream:
            stream.write(bundle_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        expected_hash = manifest["file_sha256"]
        with verified_snapshot_path(
            source, expected_hash, manifest["file_sha3_256"],
            (manifest.get("verified_snapshot") or {}).get("size_bytes"),
        ) as snapshot:
            assessment = classify_evidence_format(snapshot, expected_sha256=expected_hash)
            probe = probe_video_stream(snapshot, expected_sha256=expected_hash)
            streams = probe["raw_metadata"]["streams"]
            videos = [item for item in streams if item.get("codec_type") == "video"]
            if (assessment["format_id"] != "ISO_BMFF" or probe["codec_name"] not in {"h264", "hevc"}
                    or len(videos) != 1
                    or "mp4" not in probe["raw_metadata"]["format"].get("format_name", "").split(",")):
                raise ValueError("Only single-video-stream MP4 H.264/H.265 is supported")
            field_order = videos[0].get("field_order")
            if probe["scan_type"] == "progressive":
                field_order = None
            elif interlace_mode == "reject":
                raise ValueError("Interlaced MP4 refused by operator policy")
            elif field_order not in {"tt", "bb"}:
                raise ValueError("Interlaced MP4 has ambiguous field order")
            if interpolated_view_filter is not None and field_order is None:
                raise ValueError("Interpolated field view requires declared TFF/BFF input")
            records = demux_and_decode_video(snapshot, expected_sha256=expected_hash,
                                             retain_frame_pixels=False)
            source_format_depths, native_depths = _source_depths(
                videos[0], records,
                allow_downconversion=allow_high_bit_depth_downconversion,
            )
            native_formats = sorted({record.native_pix_fmt for record in records
                                     if record.native_pix_fmt})
            signed = bundle["frames"]
            if len(records) != len(signed) or not records:
                raise ValueError("Decoded frame count differs from signed M1 records")
            ranges = manifest["packet_ranges"]
            for index, (record, row, packet) in enumerate(zip(records, signed, ranges)):
                if (record.frame_index != index or record.decoded_hash != row["decoded_hash"]
                        or record.packet_hash != row["packet_hash"] or record.pts != row["pts"]
                        or record.pts_kind != packet["pts_kind"]):
                    raise ValueError(f"Decoded frame {index} differs from signed M1 provenance")
            stage_times["probe_and_demux"] = round(
                time.perf_counter() - start_time - sum(stage_times.values()), 3)
            source_timeline, time_kind, nominal_interval = _timeline(records, videos[0])
            declared_count = videos[0].get("nb_frames")
            try:
                declared_count = int(declared_count) if declared_count not in (None, "N/A") else None
            except (TypeError, ValueError):
                declared_count = None
            width, height = int(probe["width"]), int(probe["height"])
            if min(width, height) < 8:
                raise ValueError("Source dimensions are invalid")
            source_height = height
            if field_order is not None:
                if height % 4:
                    raise ValueError("Interlaced source height must support even-height field export")
                height //= 2
                timeline = _field_timeline(source_timeline, nominal_interval)
                nominal_interval /= 2
                time_kind = "derived_field_times_from_" + time_kind
                if osd_roi is not None:
                    x, y, w, h = osd_roi
                    osd_roi = (x, y // 2, w, (y + h + 1) // 2 - y // 2)
                if subject_roi is not None:
                    x, y, w, h = subject_roi
                    if y % 2 or h % 2 or h < 32:
                        raise ValueError("Interlaced subject ROI needs even y/height and at least 32 source rows")
                    subject_roi = (x, y // 2, w, h // 2)
            else:
                timeline = source_timeline
            if subject_roi is not None:
                sx, sy, sw, sh = subject_roi
                if (sx < 0 or sy < 0 or sw < 16 or sh < 16
                        or sx + sw > width or sy + sh > height):
                    raise ValueError("Subject ROI is outside the video or too small")
            if osd_roi is not None and osd_roi[2] * osd_roi[3] > width * height / 5:
                raise ValueError("OSD ROI exceeds the approved prototype background limit")
            analysis_width, analysis_height, native_to_analysis = _analysis_layout(width, height)
            analysis_osd_roi = osd_roi
            if osd_roi is not None and (analysis_width, analysis_height) != (width, height):
                x, y, w, h = osd_roi
                sx, sy = analysis_width / width, analysis_height / height
                x0, y0 = math.floor(x * sx), math.floor(y * sy)
                analysis_osd_roi = (x0, y0, math.ceil((x + w) * sx) - x0,
                                    math.ceil((y + h) * sy) - y0)
            rate = Fraction(videos[0].get("avg_frame_rate") or videos[0].get("r_frame_rate"))
            if field_order is not None:
                rate *= 2
            output_count = len(timeline)
            progress("PROCESS_FRAMES", 0, output_count)
            frame_processing_start = time.perf_counter()
            playback_name = "playback_h264.mp4" if playback_codec == "h264" else "playback_h265.mp4"
            # PyAV's Windows libx265 teardown can terminate Python after a
            # successful encode. Isolate HEVC encoding in FFmpeg after the
            # independently verified lossless derivative is complete.
            playback = playback_stream = None
            if playback_codec == "h264":
                playback, playback_stream = _open_encoder(
                    staging / playback_name, "libx264", width, height, rate,
                )
            lossless, lossless_stream = _open_encoder(staging / "processing_lossless_ffv1.mkv",
                                                      "ffv1", width, height, rate)
            scene_id = 0
            reference = None
            prepared = None
            prepared_reliability = None
            prior = None
            recent = deque(maxlen=2)
            source_mask = analysis_mask((analysis_height, analysis_width), analysis_osd_roi)
            ledger_hashes = []
            ledger_pts = []
            scene_ids = []
            common_valid_mask = np.ones((height, width), dtype=bool)
            frame_count = 0
            frame_stage_seconds = {key: 0.0 for key in (
                "event_detection", "foreground_mask", "registration_and_reliability",
                "geometry_render", "m3_photometric", "video_encoding", "ledger_and_mask",
            )}
            with ((staging / "frames.jsonl").open("x", encoding="utf-8") as ledger,
                  (staging / "valid_masks.bin").open("xb") as masks):
                for index, gray in enumerate(_processing_frames(_decoded_bgr_frames(
                    snapshot, records, width, source_height,
                    use_pyav=source_format_depths != [8] or field_order is not None,
                ), field_order)):
                    analysis_gray = (gray if (analysis_width, analysis_height) == (width, height)
                                     else cv2.resize(gray, (analysis_width, analysis_height),
                                                     interpolation=cv2.INTER_AREA))
                    source_index = index // 2 if field_order is not None else index
                    record = records[source_index]
                    pts = timeline[index]
                    tick = time.perf_counter()
                    events = () if prior is None or (field_order is not None and index % 2) else detect_events(
                        [prior, analysis_gray], [timeline[index - 1], pts],
                        nominal_interval=nominal_interval, osd_roi=analysis_osd_roi,
                    )
                    frame_stage_seconds["event_detection"] += time.perf_counter() - tick
                    event_kinds = [event.kind for event in events]
                    if any(kind in {"scene_cut", "scene_cut_candidate"} for kind in event_kinds):
                        scene_id += 1
                        reference = None
                        prepared = None
                        prepared_reliability = None
                    decision = {"decision": "REFERENCE", "reason_codes": []}
                    diagnostic = None
                    estimated = None
                    transform = None
                    action = "WARPED_ONCE"
                    valid_mask = np.ones((height, width), dtype=bool)
                    output = gray
                    if reference is None:
                        reference = analysis_gray
                    elif "duplicate" in event_kinds:
                        decision = {"decision": "UNRELIABLE", "reason_codes": ["EXACT_DECODED_DUPLICATE"]}
                        action = "NO_WARP_EXCLUDE_FUSION"
                    else:
                        destination_mask = source_mask
                        mask_failure = None
                        if infer_foreground:
                            tick = time.perf_counter()
                            if len(recent) < 2:
                                mask_failure = "INSUFFICIENT_FRAMES_FOR_MASK_INFERENCE"
                            else:
                                try:
                                    moving, _shifts = infer_translation_compensated_masks(
                                        [recent[0], recent[1], analysis_gray], osd_roi=analysis_osd_roi,
                                    )
                                    destination_mask = analysis_mask(
                                        (analysis_height, analysis_width), analysis_osd_roi, moving[-1])
                                except ValueError:
                                    mask_failure = "MASK_INFERENCE_FAILED"
                            frame_stage_seconds["foreground_mask"] += time.perf_counter() - tick
                        if mask_failure:
                            decision = {"decision": "UNRELIABLE", "reason_codes": [mask_failure]}
                            action = "NO_WARP_EXCLUDE_FUSION"
                        else:
                            tick = time.perf_counter()
                            render_elapsed = 0.0
                            try:
                                if prepared is None:
                                    prepared = prepare_source_features(reference, source_mask)
                                estimate, matches = actual_estimate(
                                    {"source": reference, "destination": analysis_gray, "seed": index},
                                    source_mask=source_mask, destination_mask=destination_mask,
                                    prepared_source=prepared,
                                )
                                estimated = (None if estimate.homography is None else (
                                    np.linalg.inv(native_to_analysis)
                                    @ estimate.homography.matrix
                                    @ native_to_analysis).tolist())
                                if estimate.homography is not None and prepared_reliability is None:
                                    prepared_reliability = prepare_reference_diagnostics(reference)
                                diagnostic = measure(estimate, matches, reference, analysis_gray,
                                                     source_space="source", destination_space="destination",
                                                     prepared_source=prepared_reliability)
                                decision = decide(diagnostic, _POLICY)
                                if decision["decision"] != "RELIABLE" or estimate.homography is None:
                                    action = "NO_WARP_EXCLUDE_FUSION"
                                else:
                                    native_forward = (np.linalg.inv(native_to_analysis)
                                                      @ estimate.homography.matrix
                                                      @ native_to_analysis)
                                    transform = Homography(np.linalg.inv(native_forward),
                                                           "current", "reference")
                                    if lens_model is None and rolling_model is None:
                                        render_start = time.perf_counter()
                                        rendered = render_reference(gray, transform, (height, width))
                                        render_elapsed = time.perf_counter() - render_start
                                        output, valid_mask = rendered.image, rendered.valid_mask
                            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                                decision = {"decision": "UNRELIABLE",
                                            "reason_codes": ["PROCESSING_FAILED:" + type(exc).__name__]}
                                action = "NO_WARP_EXCLUDE_FUSION"
                            frame_stage_seconds["registration_and_reliability"] += (
                                time.perf_counter() - tick - render_elapsed)
                            frame_stage_seconds["geometry_render"] += render_elapsed
                    tick = time.perf_counter()
                    if (lens_model is not None or rolling_model is not None) and action != "NO_WARP_EXCLUDE_FUSION":
                        matrix = transform.matrix if transform is not None else np.eye(3)
                        map_x, map_y = compute_backward_mapping_grid(
                            width, height, matrix, lens_model, rolling_model)
                        if not (np.isfinite(map_x).all() and np.isfinite(map_y).all()):
                            raise ValueError("Calibrated geometry produced non-finite coordinates")
                        output, mask_u8 = single_resample_warp(gray, map_x, map_y)
                        valid_mask = mask_u8.astype(bool)
                        if not valid_mask.any():
                            raise ValueError("Calibrated geometry has no source coverage")
                    frame_stage_seconds["geometry_render"] += time.perf_counter() - tick
                    pts_us = round((pts - timeline[0]) * 1_000_000)
                    if index and pts_us <= previous_pts_us:
                        raise ValueError("Output presentation timestamps are not strictly increasing")
                    m4_pixel_hash = image_sha(output)
                    tick = time.perf_counter()
                    if photometric is not None:
                        bgr = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
                        enhanced = photometric.execute([bgr], photometric_params)[0]
                        output = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
                    frame_stage_seconds["m3_photometric"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    if playback is not None:
                        _encode_frame(playback, playback_stream, output, pts_us)
                    _encode_frame(lossless, lossless_stream, output, pts_us)
                    frame_stage_seconds["video_encoding"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    row = {
                        "index": index, "scene_id": scene_id,
                        "source_frame_index": source_index,
                        "source_field_parity": (None if field_order is None else
                                                ("top" if (index % 2 == 0) == (field_order == "tt") else "bottom")),
                        "source_field_sha256_gray": image_sha(gray),
                        "analysis_frame_sha256_gray": image_sha(analysis_gray),
                        "source_frame_sha256_bgr": record.decoded_hash,
                        "source_packet_sha256": record.packet_hash,
                        "source_packet_offset": record.packet_offset,
                        "source_pts_ticks": record.pts, "source_pts_kind": record.pts_kind,
                        "output_pts_us": pts_us, "output_pixel_sha256_gray": image_sha(output),
                        "m4_pixel_sha256_gray_before_m3": m4_pixel_hash,
                        "valid_mask_sha256": image_sha(valid_mask),
                        "events": event_kinds, "decision": decision, "action": action,
                        "estimated_reference_to_current": estimated,
                        "current_to_reference": None if transform is None else transform.matrix.tolist(),
                        "registration_diagnostics": diagnostic,
                    }
                    common_valid_mask &= valid_mask
                    packed_mask = np.packbits(valid_mask.reshape(-1)).tobytes()
                    masks.write(packed_mask)
                    encoded = canonical_json_dumps(row).encode("utf-8")
                    ledger.write(encoded.decode("utf-8") + "\n")
                    frame_stage_seconds["ledger_and_mask"] += time.perf_counter() - tick
                    ledger_hashes.append(row["output_pixel_sha256_gray"])
                    ledger_pts.append(pts_us)
                    scene_ids.append(scene_id)
                    prior = analysis_gray
                    recent.append(analysis_gray)
                    previous_pts_us = pts_us
                    frame_count += 1
                    progress("PROCESS_FRAMES", frame_count, output_count)
                if frame_count != output_count:
                    raise ValueError("Processed field/frame count differs from verified source")
                ledger.flush()
                os.fsync(ledger.fileno())
                masks.flush()
                os.fsync(masks.fileno())
            stage_times["frame_processing"] = round(time.perf_counter() - frame_processing_start, 3)
            stage_times["frame_processing_breakdown"] = {
                key: round(value, 3) for key, value in frame_stage_seconds.items()
            }
            progress("VERIFY_DERIVATIVES", frame_count, output_count)
            derivative_verification_start = time.perf_counter()
            if playback is not None:
                _finish_encoder(playback, playback_stream)
            _finish_encoder(lossless, lossless_stream)
            if playback_codec == "h265":
                encoded = subprocess.run([
                    "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
                    "-i", str(staging / "processing_lossless_ffv1.mkv"),
                    "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-fps_mode", "passthrough", "-c:v", "libx265",
                    "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-x265-params", "log-level=error:frame-threads=1:pools=none",
                    "-video_track_timescale", "1000000",
                    str(staging / playback_name),
                ], capture_output=True, timeout=max(120, frame_count * 10))
                if encoded.returncode != 0:
                    raise ValueError("FFmpeg H.265 playback encoding failed")
            playback_probe = _probe_export(staging / playback_name, frame_count, ledger_pts)
            lossless_probe = _probe_export(staging / "processing_lossless_ffv1.mkv", frame_count, ledger_pts)
            _verify_lossless(staging / "processing_lossless_ffv1.mkv", ledger_hashes, width, height)
            subject_report = None
            if subject_roi is not None:
                sx, sy, sw, sh = subject_roi
                subject_path = staging / "subject_locked_ffv1.mkv"
                subject_video, subject_stream = _open_encoder(
                    subject_path, "ffv1", sw, sh, rate,
                )
                accepted_hashes: list[str] = []
                accepted_pts: list[int] = []
                rejected_count = 0
                gray_frames = iter(_processing_frames(_decoded_bgr_frames(
                    snapshot, records, width, source_height,
                    use_pyav=source_format_depths != [8] or field_order is not None,
                ), field_order))
                global_index = 0
                with (staging / "subject_frames.jsonl").open("x", encoding="utf-8") as subject_ledger:
                    for segment_id, group in groupby(scene_ids):
                        segment_length = sum(1 for _ in group)
                        reference_gray = next(gray_frames)
                        segment_frames = chain((reference_gray,),
                                               islice(gray_frames, segment_length - 1))
                        for locked in lock_subject_translation(
                            reference_gray, segment_frames, subject_roi,
                        ):
                            crop_hash = None
                            if locked.crop is not None:
                                _encode_frame(subject_video, subject_stream,
                                              locked.crop, ledger_pts[global_index])
                                crop_hash = image_sha(locked.crop)
                                accepted_hashes.append(crop_hash)
                                accepted_pts.append(ledger_pts[global_index])
                            else:
                                rejected_count += 1
                            subject_row = {
                                "index": global_index, "scene_id": segment_id,
                                "source_frame_sha256_bgr": records[
                                    global_index // 2 if field_order is not None else global_index
                                ].decoded_hash,
                                "status": locked.status, "reason": locked.reason,
                                "correlation": locked.correlation,
                                "alternative_gap": locked.alternative_gap,
                                "reference_to_current": (
                                    locked.reference_to_current.matrix.tolist()
                                    if locked.reference_to_current else None
                                ),
                                "current_to_crop": (
                                    locked.current_to_crop.matrix.tolist()
                                    if locked.current_to_crop else None
                                ),
                                "crop_sha256": crop_hash,
                                "output_pts_us": ledger_pts[global_index] if crop_hash else None,
                            }
                            subject_ledger.write(canonical_json_dumps(subject_row) + "\n")
                            global_index += 1
                    subject_ledger.flush()
                    os.fsync(subject_ledger.fileno())
                if global_index != frame_count or next(gray_frames, None) is not None:
                    raise ValueError("Subject-lock pass frame count differs from signed M1 records")
                _finish_encoder(subject_video, subject_stream)
                subject_probe = _probe_export(subject_path, len(accepted_hashes), accepted_pts)
                _verify_lossless(subject_path, accepted_hashes, sw, sh)
                subject_report = {
                    "status": "OPTIONAL_DEVELOPMENT_TRANSLATION_ONLY",
                    "roi": list(subject_roi),
                    "method": "LOCAL_NCC_ECC_SINGLE_SAMPLE_FAIL_CLOSED",
                    "file": subject_path.name,
                    "sha256": _sha256_file(subject_path),
                    "ledger_file": "subject_frames.jsonl",
                    "ledger_sha256": _sha256_file(staging / "subject_frames.jsonl"),
                    "accepted_count": len(accepted_hashes),
                    "rejected_count": rejected_count,
                    **subject_probe,
                }
            interpolated_view = None
            if interpolated_view_filter is not None:
                view_name = f"view_{interpolated_view_filter}_interpolated.mp4"
                parity = "tff" if field_order == "tt" else "bff"
                converted = subprocess.run([
                    "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error",
                    "-i", str(snapshot), "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-vf", f"{interpolated_view_filter}=mode=send_field:parity={parity}:deint=all",
                    "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "18",
                    "-preset", "medium", "-pix_fmt", "yuv420p", "-n",
                    str(staging / view_name),
                ], capture_output=True, timeout=max(120, frame_count * 10))
                if converted.returncode != 0:
                    raise ValueError("Interpolated viewing MP4 generation failed")
                interpolated_view = {
                    "file": view_name, "sha256": _sha256_file(staging / view_name),
                    "classification": "VIEW_ONLY_INTERPOLATED_LINES_NOT_ORIGINAL_EVIDENCE",
                    "method": interpolated_view_filter.upper(), "declared_parity": parity,
                    **_probe_interpolated_view(staging / view_name, frame_count,
                                              width, source_height),
                }
            stage_times["derivative_encoding_and_verification"] = round(
                time.perf_counter() - derivative_verification_start, 3)
            progress("SIGN_AND_PUBLISH", frame_count, output_count)
            ffmpeg_version = subprocess.run(
                ["ffmpeg", "-version"], capture_output=True, text=True, timeout=10,
            )
            if ffmpeg_version.returncode != 0:
                raise ValueError("FFmpeg version could not be recorded")
            report = {
                "schema": ("PS09-M1-M4-MP4-WINDOWS-v2" if field_order is not None
                           else "PS09-M1-M4-MP4-WINDOWS-v1"),
                "classification": "DERIVED_ENHANCEMENT_NOT_ORIGINAL_EVIDENCE",
                "source_file_sha256": expected_hash,
                "source_manifest_sha256": hashlib.sha256(canonical_json_dumps(manifest).encode()).hexdigest(),
                "source_bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
                "source_evidence_id": manifest["evidence_id"],
                "source_codec": probe["codec_name"],
                "source_native_pixel_format": videos[0].get("pix_fmt"),
                "source_bit_depth": videos[0].get("bits_per_raw_sample"),
                "decoded_source_native_pixel_formats": native_formats,
                "decoded_source_native_bit_depths": native_depths,
                "source_format_component_bit_depths": source_format_depths,
                "decoded_native_plane_verification": (
                    "VERIFIED" if native_depths else "UNAVAILABLE_DECODER_FALLBACK"
                ),
                "m1_working_copy_video_preservation": (
                    (manifest.get("verified_snapshot") or {})
                    .get("derived_working_copy", {})
                    .get("video_preservation")
                ),
                "processing_pixel_format": "gray8",
                "registration_analysis": {
                    "width": analysis_width, "height": analysis_height,
                    "native_to_analysis_pixel_center": native_to_analysis.tolist(),
                    "status": ("FULL_RESOLUTION" if (analysis_width, analysis_height) == (width, height)
                               else "EXPLICIT_ESTIMATION_PROXY_OUTPUT_NATIVE_RESOLUTION"),
                    "interpolation": "OPENCV_INTER_AREA" if analysis_width != width else "NONE",
                },
                "source_downconverted_for_enhancement": source_format_depths != [8],
                "playback_pixel_format": "yuv420p_8bit",
                "pixel_format_policy": "SOURCE_PRESERVED_SEPARATELY; DERIVED_ENHANCEMENT_CONVERTED_TO_GRAY8",
                "width": width,
                "height": height,
                "source_height": source_height,
                "interlace": {
                    "mode": "FIELD_SEPARATION" if field_order is not None else "PROGRESSIVE_UNCHANGED",
                    "source_field_order": field_order,
                    "chronology_status": ("DECLARED_NOT_INDEPENDENTLY_VERIFIED"
                                          if field_order is not None else "NOT_APPLICABLE"),
                    "source_frame_count": len(records),
                    "output_field_count": frame_count if field_order is not None else 0,
                    "pixel_policy": ("EXACT_DECODED_ROW_COPY_BEFORE_OPTIONAL_GEOMETRY"
                                     if field_order is not None else "NOT_APPLICABLE"),
                    "interpolated_view": interpolated_view,
                },
                "source_video_frame_count": len(records),
                "source_declared_container_frame_count": declared_count,
                "source_frame_count_observation": (
                    "DECLARED_DIFFERS_FROM_DECODED" if declared_count is not None
                    and declared_count != len(records) else "MATCH_OR_NOT_DECLARED"
                ),
                "timestamp_verdict": verdict,
                "timestamp_trust_status": verification.get("timestamp_trust_status", "UNVERIFIED"),
                "playback_timing_provenance": time_kind,
                "audio_policy": "SOURCE_AUDIO_UNCHANGED_NOT_INCLUDED_IN_DERIVED_VIDEO",
                "m4_policy": "SIFT_PRIMARY_RELIABILITY_FAIL_CLOSED_SCENE_REFERENCE",
                "calibrated_geometry": {
                    "lens": None if lens_model is None else lens_calibration,
                    "rolling_shutter": rolling_shutter_calibration,
                    "sampling": "OPENCV_LINEAR_SINGLE_REMAP" if lens_model or rolling_model else "REFERENCE_RENDERER",
                    "status": "APPLIED_TO_ACCEPTED_FRAMES_ONLY" if lens_model or rolling_model else "DISABLED",
                },
                "m4_reliability_policy": asdict(_POLICY),
                "software_versions": {
                    "python": sys.version.split()[0], "numpy": np.__version__,
                    "opencv": cv2.__version__, "pyav": av.__version__,
                    "ffmpeg": ffmpeg_version.stdout.splitlines()[0],
                },
                "encoding_settings": {
                    "playback": "CRF 18, preset medium, yuv420p, one thread",
                    "lossless": "FFV1 gray8 in Matroska",
                    "presentation_time_base": "1/1000000",
                },
                "m3_operation": None if photometric is None else {
                    "name": photometric.name, "version": photometric.version,
                    "params": photometric_params,
                    "conversion": "M4_GRAY_TO_BGR_THEN_M3_CLAHE_GAMMA_THEN_GRAY",
                },
                "foreground_mask_inference": infer_foreground,
                "osd_roi": osd_roi,
                "osd_roi_source": osd_roi_source,
                "subject_lock": subject_report,
                "common_valid_crop": _common_valid_crop(common_valid_mask),
                "frame_count": frame_count,
                "processing_elapsed_seconds": round(time.perf_counter() - start_time, 3),
                "stage_elapsed_seconds": stage_times,
                "process_peak_working_set_bytes": psutil.Process().memory_info().peak_wset,
                "frames_jsonl_sha256": _sha256_file(staging / "frames.jsonl"),
                "valid_masks": {
                    "file": "valid_masks.bin", "encoding": "PACKBITS_BIG_ENDIAN_ROW_MAJOR",
                    "bytes_per_frame": (width * height + 7) // 8,
                    "sha256": _sha256_file(staging / "valid_masks.bin"),
                },
                "playback": {"file": playback_name,
                             "sha256": _sha256_file(staging / playback_name), **playback_probe},
                "lossless": {"file": "processing_lossless_ffv1.mkv",
                             "sha256": _sha256_file(staging / "processing_lossless_ffv1.mkv"), **lossless_probe},
            }
            report["provenance_signer_fingerprint_sha256"] = trusted_fingerprint.lower()
            report["provenance_signature_hex"] = signer.sign_manifest(
                canonical_json_dumps(report).encode("utf-8")
            )
            with (staging / "provenance.json").open("x", encoding="utf-8") as stream:
                json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
        if destination.exists():
            raise FileExistsError("Final output appeared before publication")
        check_cancel()
        staging.rename(destination)
        return destination
    except Exception as exc:
        (staging / "FAILED.json").write_text(json.dumps({
            "status": "CANCELLED" if isinstance(exc, ProcessingCancelled) else "FAILED",
            "reason_type": type(exc).__name__,
        }), encoding="utf-8")
        raise


def verify_derived_package(
    path: str | Path, *, trusted_public_key_pem: str | None = None,
    source_bundle: dict | None = None, source_path: str | Path | None = None,
    trusted_fingerprint: str | None = None,
) -> dict:
    """Check signed derivatives, and optionally reverify the source bundle."""
    root = Path(path)
    report = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if report.get("schema") not in {"PS09-M1-M4-MP4-WINDOWS-v1",
                                    "PS09-M1-M4-MP4-WINDOWS-v2"}:
        raise ValueError("Unsupported derived-package schema")
    for entry in (report["playback"], report["lossless"]):
        name = entry["file"]
        if name not in {"playback_h264.mp4", "playback_h265.mp4", "processing_lossless_ffv1.mkv"}:
            raise ValueError("Unsafe derived artifact name")
        if _sha256_file(root / name) != entry["sha256"]:
            raise ValueError("Derived video hash mismatch")
    if _sha256_file(root / "frames.jsonl") != report["frames_jsonl_sha256"]:
        raise ValueError("Derived frame ledger hash mismatch")
    masks_report = report.get("valid_masks")
    if masks_report is not None:
        expected_mask_size = (report["width"] * report["height"] + 7) // 8
        if (masks_report.get("file") != "valid_masks.bin"
                or masks_report.get("encoding") != "PACKBITS_BIG_ENDIAN_ROW_MAJOR"
                or masks_report.get("bytes_per_frame") != expected_mask_size):
            raise ValueError("Derived validity-mask format is invalid")
        mask_path = root / "valid_masks.bin"
        if (mask_path.stat().st_size != expected_mask_size * report["frame_count"]
                or _sha256_file(mask_path) != masks_report["sha256"]):
            raise ValueError("Derived validity-mask artifact mismatch")
    if _sha256_file(root / "source_bundle.json") != report["source_bundle_sha256"]:
        raise ValueError("Saved source bundle hash mismatch")
    saved_bundle = json.loads((root / "source_bundle.json").read_text(encoding="utf-8"))
    if hashlib.sha256(_bundle_bytes(saved_bundle)).hexdigest() != report["source_bundle_sha256"]:
        raise ValueError("Saved source bundle is not canonical or valid")
    rows = [json.loads(line) for line in (root / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if len(rows) != report["frame_count"] or any(row["index"] != i for i, row in enumerate(rows)):
        raise ValueError("Derived frame ledger count or order mismatch")
    if masks_report is not None:
        common_valid = (np.ones((report["height"], report["width"]), dtype=bool)
                        if report.get("common_valid_crop") is not None else None)
        with (root / "valid_masks.bin").open("rb") as masks:
            for row in rows:
                packed = masks.read(expected_mask_size)
                reconstructed = np.unpackbits(
                    np.frombuffer(packed, dtype=np.uint8),
                    count=report["width"] * report["height"],
                ).reshape(report["height"], report["width"]).astype(bool)
                if image_sha(reconstructed) != row["valid_mask_sha256"]:
                    raise ValueError("Derived validity mask differs from signed frame ledger")
                if common_valid is not None:
                    common_valid &= reconstructed
        if common_valid is not None and report["common_valid_crop"] != _common_valid_crop(common_valid):
            raise ValueError("Derived common-valid crop differs from signed masks")
    interlace = report.get("interlace")
    if report["schema"] == "PS09-M1-M4-MP4-WINDOWS-v2":
        if (not isinstance(interlace, dict) or interlace.get("mode") != "FIELD_SEPARATION"
                or interlace.get("source_field_order") not in {"tt", "bb"}
                or report["frame_count"] != 2 * len(saved_bundle["frames"])
                or interlace.get("output_field_count") != report["frame_count"]
                or interlace.get("source_frame_count") != len(saved_bundle["frames"])
                or report["source_height"] != 2 * report["height"]):
            raise ValueError("Derived field provenance is structurally inconsistent")
    if interlace is not None:
        view = interlace.get("interpolated_view")
        if view is not None:
            if (report["schema"] != "PS09-M1-M4-MP4-WINDOWS-v2"
                    or view.get("file") not in {"view_yadif_interpolated.mp4",
                                                "view_bwdif_interpolated.mp4"}
                    or view.get("classification") != "VIEW_ONLY_INTERPOLATED_LINES_NOT_ORIGINAL_EVIDENCE"
                    or view.get("method") not in {"YADIF", "BWDIF"}
                    or view.get("declared_parity") != ("tff" if interlace["source_field_order"] == "tt" else "bff")
                    or _sha256_file(root / view["file"]) != view.get("sha256")):
                raise ValueError("Interpolated viewing artifact differs from provenance")
            observed_view = _probe_interpolated_view(root / view["file"],
                                                    report["frame_count"],
                                                    report["width"], report["source_height"])
            if any(view[key] != value for key, value in observed_view.items()):
                raise ValueError("Interpolated viewing artifact metadata differs")
        for index, row in enumerate(rows):
            source_index = index // 2 if report["schema"].endswith("v2") else index
            source_row = saved_bundle["frames"][source_index]
            expected_parity = None if report["schema"].endswith("v1") else (
                "top" if (index % 2 == 0) == (interlace["source_field_order"] == "tt")
                else "bottom")
            if (row.get("source_frame_index") != source_index
                    or row.get("source_field_parity") != expected_parity
                    or row.get("source_frame_sha256_bgr") != source_row["decoded_hash"]
                    or row.get("source_packet_sha256") != source_row["packet_hash"]):
                raise ValueError("Derived frame-to-source provenance differs from signed bundle")
    for entry in (report["playback"], report["lossless"]):
        observed = _probe_export(root / entry["file"], report["frame_count"],
                                 [row["output_pts_us"] for row in rows])
        if observed != {key: entry[key] for key in observed}:
            raise ValueError("Derived video metadata differs from provenance")
    _verify_lossless(root / report["lossless"]["file"],
                     [row["output_pixel_sha256_gray"] for row in rows],
                     report["width"], report["height"])
    subject = report.get("subject_lock")
    if subject is not None:
        if (subject["file"] != "subject_locked_ffv1.mkv"
                or subject["ledger_file"] != "subject_frames.jsonl"):
            raise ValueError("Unsafe subject-lock artifact name")
        if _sha256_file(root / subject["file"]) != subject["sha256"]:
            raise ValueError("Subject-lock video hash mismatch")
        if _sha256_file(root / subject["ledger_file"]) != subject["ledger_sha256"]:
            raise ValueError("Subject-lock ledger hash mismatch")
        subject_rows = [json.loads(line) for line in (root / subject["ledger_file"])
                        .read_text(encoding="utf-8").splitlines()]
        if (len(subject_rows) != report["frame_count"]
                or any(row["index"] != index or
                       row["source_frame_sha256_bgr"] != saved_bundle["frames"][
                           index // 2 if report["schema"].endswith("v2") else index
                       ]["decoded_hash"]
                       for index, row in enumerate(subject_rows))):
            raise ValueError("Subject-lock ledger differs from source frames")
        accepted = [row for row in subject_rows if row["crop_sha256"] is not None]
        if (len(accepted) != subject["accepted_count"]
                or len(subject_rows) - len(accepted) != subject["rejected_count"]
                or any(row["status"] not in {"REFERENCE", "LOCKED", "REACQUIRED"} for row in accepted)
                or any(row["status"] != "UNRELIABLE" for row in subject_rows
                       if row["crop_sha256"] is None)):
            raise ValueError("Subject-lock acceptance counts or states differ")
        observed_subject = _probe_export(
            root / subject["file"], len(accepted),
            [row["output_pts_us"] for row in accepted],
        )
        if observed_subject != {key: subject[key] for key in observed_subject}:
            raise ValueError("Subject-lock video metadata differs from provenance")
        _verify_lossless(root / subject["file"],
                         [row["crop_sha256"] for row in accepted],
                         subject["roi"][2], subject["roi"][3])
    if "provenance_signature_hex" in report:
        if not trusted_public_key_pem:
            raise ValueError("Trusted public key is required for signed provenance")
        fingerprint = hashlib.sha256(trusted_public_key_pem.strip().encode()).hexdigest()
        if fingerprint != report.get("provenance_signer_fingerprint_sha256"):
            raise ValueError("Derived provenance signer is not trusted")
        signature = report.pop("provenance_signature_hex")
        if not verify_ed25519_sig(trusted_public_key_pem, signature,
                                  canonical_json_dumps(report).encode("utf-8")):
            raise ValueError("Derived provenance signature invalid")
    else:
        raise ValueError("Derived provenance is unsigned")
    status = "DERIVED_ONLY_VERIFIED"
    if source_path is not None or source_bundle is not None:
        if source_path is None or not trusted_fingerprint:
            raise ValueError("Full source verification requires path and trusted fingerprint")
        if source_bundle is None:
            source_bundle = saved_bundle
        if hashlib.sha256(_bundle_bytes(source_bundle)).hexdigest() != report["source_bundle_sha256"]:
            raise ValueError("Source bundle differs from derived provenance")
        if hashlib.sha256(canonical_json_dumps(source_bundle["manifest"]).encode()).hexdigest() != report["source_manifest_sha256"]:
            raise ValueError("Source manifest differs from derived provenance")
        if source_bundle["manifest"]["file_sha256"] != report["source_file_sha256"]:
            raise ValueError("Source file digest differs from derived provenance")
        verification = verify_bundle(source_bundle, raw_video_path=str(source_path),
                                     trusted_fingerprint=trusted_fingerprint)
        if verification.get("verdict") != report["timestamp_verdict"] or verification.get("all_failures"):
            raise ValueError("Source evidence no longer verifies against derived provenance")
        status = ("VERIFIED_SOURCE_AND_DERIVED" if verification["verdict"] == "PASS"
                  else "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT")
    return {"status": status, "frame_count": report["frame_count"],
            "source_file_sha256": report["source_file_sha256"],
            "timestamp_trust_status": report["timestamp_trust_status"]}


def main(argv: list[str] | None = None) -> int:
    class UsageParser(argparse.ArgumentParser):
        def error(self, message):
            self.print_usage(sys.stderr)
            raise SystemExit(64)

    parser = UsageParser(description="Verified Windows MP4 H.264/H.265 enhancement")
    parser.add_argument("--bundle", required=True, help="Signed M1/M2 bundle JSON")
    parser.add_argument("--video", required=True, help="Original local MP4 evidence")
    parser.add_argument("--output-dir", required=True, help="New derived-artifact directory")
    parser.add_argument("--trusted-fingerprint", required=True, help="Externally trusted source signer SHA-256")
    parser.add_argument("--signing-key", required=True, help="Existing Ed25519 private key PEM for derived provenance")
    parser.add_argument("--playback-codec", choices=("h264", "h265"), default="h264")
    parser.add_argument("--interlace-mode", choices=("auto", "reject"), default="auto",
                        help="Separate declared TFF/BFF fields automatically or refuse interlaced input")
    parser.add_argument("--interpolated-view-filter", choices=("yadif", "bwdif"),
                        help="Optional viewing-only full-height interpolation of declared fields")
    parser.add_argument("--clahe-gamma", action="store_true",
                        help="Apply the existing M3 CLAHE/gamma operation after geometric restoration")
    parser.add_argument("--allow-non-independent-timestamp", action="store_true")
    parser.add_argument("--allow-high-bit-depth-downconversion", action="store_true",
                        help="Explicitly permit a signed 9–16-bit source to become a gray8 derivative")
    parser.add_argument("--subject-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Optional manual subject ROI for a sparse, lossless locked-crop sequence")
    args = parser.parse_args(argv)
    try:
        from cctv_forensics.verifier.standalone_verifier import MAX_BUNDLE_JSON_BYTES
        with Path(args.bundle).open("rb") as stream:
            raw = stream.read(MAX_BUNDLE_JSON_BYTES + 1)
        if len(raw) > MAX_BUNDLE_JSON_BYTES:
            raise ValueError("Bundle exceeds verifier size limit")
        bundle = json.loads(raw)
        key = load_private_key_pem(Path(args.signing_key).read_bytes())
        signer = ForensicSigner(private_key=key)
        output = run_verified_mp4_enhancement(
            bundle, args.video, args.output_dir,
            trusted_fingerprint=args.trusted_fingerprint,
            allow_non_independent_timestamp=args.allow_non_independent_timestamp,
            playback_codec=args.playback_codec, signer=signer,
            photometric_params={} if args.clahe_gamma else None,
            allow_high_bit_depth_downconversion=args.allow_high_bit_depth_downconversion,
            subject_roi=tuple(args.subject_roi) if args.subject_roi else None,
            interlace_mode=args.interlace_mode,
            interpolated_view_filter=args.interpolated_view_filter,
        )
        report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"M4_EXPORT=IO_ERROR; ERROR_TYPE={type(exc).__name__}", file=sys.stderr)
        return 64
    except (ValueError, KeyError, TypeError) as exc:
        print(f"M4_EXPORT=FAIL; ERROR_TYPE={type(exc).__name__}", file=sys.stderr)
        return 20
    print(f"M4_EXPORT={report['timestamp_verdict']}; FRAMES={report['frame_count']}; OUTPUT={output}")
    return 0 if report["timestamp_verdict"] == "PASS" else 10


if __name__ == "__main__":
    raise SystemExit(main())
