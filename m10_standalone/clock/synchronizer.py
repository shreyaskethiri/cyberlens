"""Camera clock synchronization, drift estimation, M1-safe video metadata probing,
and PTS-accurate global-time frame alignment.

Time conversion convention:
    corrected_time = recorded_time + offset + drift
where:
    offset = clock.offset_seconds
    drift  = (recorded_time - reference_epoch) * (clock.drift_rate_ppm / 1_000_000.0)
When reference_epoch is None, anchor/recording start is used as reference_epoch (0 drift at t0).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from m10_standalone.core.types import (
    ClockOffsetConfig,
    RecordingRecord,
    SyncAnchorRecord,
)


IST_TZ = timezone(timedelta(hours=5, minutes=30))


def epoch_to_iso(epoch_s: Optional[float]) -> Optional[str]:
    if epoch_s is None or not math.isfinite(epoch_s):
        return None
    dt = datetime.fromtimestamp(float(epoch_s), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def epoch_to_ist_iso(epoch_s: Optional[float]) -> Optional[str]:
    if epoch_s is None or not math.isfinite(epoch_s):
        return None
    dt = datetime.fromtimestamp(float(epoch_s), tz=IST_TZ)
    return dt.isoformat(timespec="milliseconds")


def format_utc_and_ist(epoch_s: Optional[float]) -> Dict[str, Optional[str]]:
    return {
        "utc_iso": epoch_to_iso(epoch_s),
        "ist_iso": epoch_to_ist_iso(epoch_s),
    }


def iso_to_epoch(iso_str: Optional[str]) -> Optional[float]:
    if not iso_str:
        return None
    text = iso_str.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def format_hms_ms(seconds_val: Optional[float]) -> str:
    if seconds_val is None or not math.isfinite(seconds_val):
        return "--:--:--.---"
    sign = "-" if seconds_val < 0 else ""
    abs_s = abs(float(seconds_val))
    hrs = int(abs_s // 3600)
    rem = abs_s - hrs * 3600
    mins = int(rem // 60)
    secs = rem - mins * 60
    return f"{sign}{hrs:02d}:{mins:02d}:{secs:06.3f}"


def compute_drift_seconds(recorded_time_s: float, clock: ClockOffsetConfig) -> float:
    if abs(clock.drift_rate_ppm) < 1e-9:
        return 0.0
    ref_epoch = clock.drift_reference_epoch_s if clock.drift_reference_epoch_s is not None else recorded_time_s
    return float((recorded_time_s - ref_epoch) * (clock.drift_rate_ppm / 1_000_000.0))


def corrected_time_seconds(recorded_time_s: float, clock: ClockOffsetConfig) -> Optional[float]:
    """Apply `corrected_time = recorded_time + offset + drift` cleanly."""
    if clock.mode == "unknown":
        return None
    drift_s = compute_drift_seconds(recorded_time_s, clock)
    return float(recorded_time_s + clock.offset_seconds + drift_s)


def local_time_from_corrected(corrected_time_s: float, clock: ClockOffsetConfig) -> Optional[float]:
    """Exact inverse of corrected_time = recorded_time + offset + drift."""
    if clock.mode == "unknown":
        return None
    rate = 1.0 + (clock.drift_rate_ppm / 1_000_000.0)
    if abs(rate) < 1e-9:
        return None
    ref_epoch = clock.drift_reference_epoch_s
    if ref_epoch is None or abs(clock.drift_rate_ppm) < 1e-9:
        return float(corrected_time_s - clock.offset_seconds)
    # corrected = recorded + offset + (recorded - ref)*(rate - 1)
    #           = recorded * rate + offset - ref*(rate - 1)
    return float((corrected_time_s - clock.offset_seconds + ref_epoch * (rate - 1.0)) / rate)


def fit_clock_offset_and_drift(
    anchors: List[SyncAnchorRecord],
    existing_clock: Optional[ClockOffsetConfig] = None,
) -> Tuple[ClockOffsetConfig, List[SyncAnchorRecord], Dict[str, Any]]:
    """Estimate offset and linear drift from sync anchors using ordinary least squares."""
    if not anchors:
        cfg = existing_clock.model_copy(deep=True) if existing_clock else ClockOffsetConfig(mode="unknown")
        return cfg, [], {"anchor_count": 0, "rms_residual_ms": None, "method": "none"}

    sorted_anchors = sorted(anchors, key=lambda a: a.recorded_time_s)
    if len(sorted_anchors) == 1:
        a0 = sorted_anchors[0]
        offset_s = float(a0.reference_time_s - a0.recorded_time_s)
        cfg = ClockOffsetConfig(
            mode="anchor_fitted",
            offset_seconds=offset_s,
            drift_rate_ppm=0.0,
            drift_reference_epoch_s=float(a0.recorded_time_s),
            uncertainty_seconds=max(0.25, existing_clock.uncertainty_seconds if existing_clock else 0.5),
            source="single_sync_anchor",
            notes=f"Aligned from single anchor at frame {a0.frame_index}",
        )
        updated = [a0.model_copy(update={"residual_error_ms": 0.0})]
        return cfg, updated, {"anchor_count": 1, "rms_residual_ms": 0.0, "method": "single_anchor"}

    rec = np.array([a.recorded_time_s for a in sorted_anchors], dtype=np.float64)
    ref = np.array([a.reference_time_s for a in sorted_anchors], dtype=np.float64)
    rec0 = float(rec[0])
    dx = rec - rec0
    dy = ref - rec0

    span_s = float(np.max(dx) - np.min(dx))
    if span_s < 1e-3:
        mean_offset = float(np.mean(ref - rec))
        cfg = ClockOffsetConfig(
            mode="anchor_fitted",
            offset_seconds=mean_offset,
            drift_rate_ppm=0.0,
            drift_reference_epoch_s=rec0,
            uncertainty_seconds=0.5,
            source="coincident_anchors",
            notes="Multiple anchors share near-identical recorded timestamps; fitted constant offset only.",
        )
        updated = []
        residuals_ms: List[float] = []
        for a in sorted_anchors:
            pred = corrected_time_seconds(a.recorded_time_s, cfg)
            err_ms = float((a.reference_time_s - pred) * 1000.0) if pred is not None else 0.0
            residuals_ms.append(err_ms)
            updated.append(a.model_copy(update={"residual_error_ms": round(err_ms, 3)}))
        rms = float(math.sqrt(np.mean(np.square(residuals_ms))))
        return cfg, updated, {"anchor_count": len(sorted_anchors), "rms_residual_ms": round(rms, 3), "method": "mean_offset"}

    # Linear regression dy = slope * dx + intercept
    A = np.vstack([dx, np.ones_like(dx)]).T
    slope, intercept = np.linalg.lstsq(A, dy, rcond=None)[0]
    drift_ppm = float((slope - 1.0) * 1_000_000.0)

    # Guard against wild unphysical clock drift estimates if noisy short span
    if abs(drift_ppm) > 50_000.0 and span_s < 10.0:
        mean_offset = float(np.mean(ref - rec))
        drift_ppm = 0.0
        intercept = mean_offset
        method = "offset_clamped_short_span"
    else:
        method = "ols_offset_plus_linear_drift"

    residuals_ms = []
    cfg = ClockOffsetConfig(
        mode="anchor_fitted",
        offset_seconds=float(intercept),
        drift_rate_ppm=round(drift_ppm, 3),
        drift_reference_epoch_s=rec0,
        uncertainty_seconds=0.2,
        source="multi_anchor_ols",
        notes=f"OLS drift fit across {len(sorted_anchors)} anchors spanning {span_s:.2f}s",
    )
    updated_anchors: List[SyncAnchorRecord] = []
    for a in sorted_anchors:
        pred = corrected_time_seconds(a.recorded_time_s, cfg)
        err_ms = float((a.reference_time_s - pred) * 1000.0) if pred is not None else 0.0
        residuals_ms.append(err_ms)
        updated_anchors.append(a.model_copy(update={"residual_error_ms": round(err_ms, 3)}))

    rms_ms = float(math.sqrt(np.mean(np.square(residuals_ms)))) if residuals_ms else 0.0
    max_abs_ms = float(max(abs(r) for r in residuals_ms)) if residuals_ms else 0.0
    offsets_arr = ref - rec
    step_jumps_s = np.abs(np.diff(offsets_arr)) if len(offsets_arr) >= 2 else np.array([0.0])
    discontinuity_detected = bool(max_abs_ms > 2000.0 or float(np.max(step_jumps_s)) > 5.0)
    conflicting_ids = [
        a.anchor_id for a in updated_anchors if a.residual_error_ms is not None and abs(a.residual_error_ms) > 2000.0
    ]

    if discontinuity_detected and len(sorted_anchors) >= 3:
        # Robust median offset fallback prevents corrupted step-jump anchors from hallucinating wild drift slopes
        med_offset = float(np.median(offsets_arr))
        mad_s = float(np.median(np.abs(offsets_arr - med_offset)))
        cfg = ClockOffsetConfig(
            mode="anchor_fitted",
            offset_seconds=round(med_offset, 4),
            drift_rate_ppm=0.0,
            drift_reference_epoch_s=rec0,
            uncertainty_seconds=round(max(2.0, mad_s * 2.5 + 0.5), 4),
            source="robust_median_discontinuity_fallback",
            notes=(
                f"Sync discontinuity detected across {len(sorted_anchors)} anchors "
                f"(max OLS residual {max_abs_ms:.0f} ms, step jump {float(np.max(step_jumps_s)):.2f}s); "
                "using robust median offset with widened uncertainty."
            ),
        )
        updated_anchors = []
        residuals_ms = []
        for a in sorted_anchors:
            pred = corrected_time_seconds(a.recorded_time_s, cfg)
            err_ms = float((a.reference_time_s - pred) * 1000.0) if pred is not None else 0.0
            residuals_ms.append(err_ms)
            updated_anchors.append(a.model_copy(update={"residual_error_ms": round(err_ms, 3)}))
        rms_ms = float(math.sqrt(np.mean(np.square(residuals_ms)))) if residuals_ms else 0.0
        method = "robust_median_discontinuity_fallback"
        conflicting_ids = [
            a.anchor_id for a in updated_anchors if a.residual_error_ms is not None and abs(a.residual_error_ms) > 2000.0
        ]
    else:
        uncertainty_s = max(0.2, rms_ms / 1000.0 * 2.0 + (0.5 if len(sorted_anchors) < 3 else 0.15) + (max_abs_ms / 1000.0 if discontinuity_detected else 0.0))
        cfg = cfg.model_copy(update={"uncertainty_seconds": round(uncertainty_s, 4)})

    return cfg, updated_anchors, {
        "anchor_count": len(sorted_anchors),
        "span_seconds": round(span_s, 3),
        "rms_residual_ms": round(rms_ms, 3),
        "max_abs_residual_ms": round(max_abs_ms, 3),
        "discontinuity_detected": discontinuity_detected,
        "conflicting_anchor_ids": conflicting_ids,
        "method": method,
    }


def compute_clock_solution_from_anchors(
    anchors: List[SyncAnchorRecord],
    existing_clock: Optional[ClockOffsetConfig] = None,
) -> Tuple[ClockOffsetConfig, List[SyncAnchorRecord], Dict[str, Any]]:
    return fit_clock_offset_and_drift(anchors, existing_clock=existing_clock)


def _resolve_ffprobe() -> Optional[str]:
    env_probe = os.environ.get("FFPROBE_PATH")
    if env_probe and Path(env_probe).is_file():
        return env_probe
    found = shutil.which("ffprobe")
    if found:
        return found
    for cand in [
        Path(r"C:\ffmpeg\bin\ffprobe.exe"),
        Path(r"D:\ffmpeg\bin\ffprobe.exe"),
    ]:
        if cand.is_file():
            return str(cand)
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_video_metadata_and_pts(
    video_path: str | Path,
    known_sha256: Optional[str] = None,
    known_recording_start_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only M1-compatible container + PTS probing without altering the source recording."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Recording not found: {p}")

    stat = p.stat()
    file_sha = known_sha256 or _sha256_file(p)

    # 1. OpenCV structural check (works everywhere on Windows)
    cap = cv2.VideoCapture(str(p))
    width = 0
    height = 0
    fps_cv = 0.0
    frame_count_cv = 0
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps_cv = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count_cv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    container = p.suffix.lstrip(".").lower() or "unknown"
    video_codec: Optional[str] = None
    duration_s: Optional[float] = (frame_count_cv / fps_cv) if (fps_cv > 0 and frame_count_cv > 0) else None
    fps_final = fps_cv if fps_cv > 0 else 25.0
    pts_timestamps_s: List[float] = []
    timestamp_source = "uniform_fps_fallback"
    container_tags: Dict[str, Any] = {}

    ffprobe = _resolve_ffprobe()
    if ffprobe:
        try:
            meta_cmd = [
                ffprobe,
                "-v", "error",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                "-select_streams", "v:0",
                str(p),
            ]
            res = subprocess.run(meta_cmd, capture_output=True, text=True, timeout=15)
            if res.returncode == 0 and res.stdout.strip():
                meta = json.loads(res.stdout)
                fmt = meta.get("format", {}) or {}
                container = str(fmt.get("format_name") or container)
                container_tags = dict(fmt.get("tags") or {})
                if fmt.get("duration"):
                    try:
                        duration_s = float(fmt["duration"])
                    except Exception:
                        pass
                streams = meta.get("streams") or []
                if streams:
                    vs = streams[0]
                    video_codec = vs.get("codec_name")
                    width = int(vs.get("width") or width)
                    height = int(vs.get("height") or height)
                    rate_str = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or ""
                    if "/" in rate_str:
                        n_str, d_str = rate_str.split("/", 1)
                        n_v, d_v = float(n_str), float(d_str)
                        if d_v > 0 and n_v > 0:
                            fps_final = round(n_v / d_v, 4)
                    if vs.get("nb_frames") and str(vs["nb_frames"]).isdigit():
                        frame_count_cv = max(frame_count_cv, int(vs["nb_frames"]))

                # Extract per-packet PTS for accurate VFR/B-frame timestamp alignment (bounded <30k packets)
                pkt_cmd = [
                    ffprobe,
                    "-v", "error",
                    "-select_streams", "v:0",
                    "-show_entries", "packet=pts_time",
                    "-of", "csv=p=0",
                    str(p),
                ]
                pkt_res = subprocess.run(pkt_cmd, capture_output=True, text=True, timeout=25)
                if pkt_res.returncode == 0 and pkt_res.stdout.strip():
                    raw_pts: List[float] = []
                    for line in pkt_res.stdout.splitlines():
                        line = line.strip()
                        if not line or line == "N/A":
                            continue
                        try:
                            raw_pts.append(float(line))
                        except ValueError:
                            continue
                    if raw_pts:
                        # Packets may appear in decode order with B-frames -> sort monotonically for presentation time
                        sorted_pts = sorted(raw_pts)
                        base_pts = sorted_pts[0]
                        pts_timestamps_s = [round(max(0.0, t - base_pts), 6) for t in sorted_pts]
                        timestamp_source = "container_pts"
                        if len(pts_timestamps_s) > frame_count_cv:
                            frame_count_cv = len(pts_timestamps_s)
        except Exception:
            pass

    if not pts_timestamps_s and frame_count_cv > 0 and fps_final > 0:
        pts_timestamps_s = [round(i / fps_final, 6) for i in range(frame_count_cv)]

    if duration_s is None and pts_timestamps_s:
        duration_s = round(pts_timestamps_s[-1] + (1.0 / max(fps_final, 1.0)), 4)

    # Creation time check: prefer explicit caller value, else container creation_time tag
    rec_start_iso = known_recording_start_iso
    rec_start_epoch: Optional[float] = iso_to_epoch(rec_start_iso) if rec_start_iso else None
    timing_uncertainty = 0.05 if timestamp_source == "container_pts" else 0.5
    if rec_start_epoch is None:
        tag_ct = container_tags.get("creation_time")
        if isinstance(tag_ct, str) and tag_ct.strip():
            try:
                rec_start_epoch = iso_to_epoch(tag_ct.strip())
                rec_start_iso = epoch_to_iso(rec_start_epoch)
                if timestamp_source == "uniform_fps_fallback":
                    timestamp_source = "container_creation_time_and_fps"
                timing_uncertainty = 0.5
            except Exception:
                rec_start_epoch = None
    if rec_start_epoch is None:
        timestamp_source = "relative_only_no_wall_clock"
        timing_uncertainty = 5.0

    return {
        "file_path": str(p.resolve()),
        "source_sha256": file_sha,
        "file_size_bytes": stat.st_size,
        "container": container,
        "video_codec": video_codec,
        "width": width,
        "height": height,
        "fps": round(fps_final, 4),
        "duration_seconds": round(float(duration_s), 4) if duration_s is not None else None,
        "frame_count": frame_count_cv,
        "pts_timestamps_s": pts_timestamps_s,
        "recording_start_iso": rec_start_iso,
        "recording_start_epoch_s": rec_start_epoch,
        "timestamp_source": timestamp_source,
        "timing_uncertainty_seconds": timing_uncertainty,
    }


def recording_local_time_for_frame(recording: RecordingRecord, frame_index: int) -> float:
    """Relative seconds from recording frame 0, preferring container PTS over uniform frame/fps."""
    if recording.pts_timestamps_s and 0 <= frame_index < len(recording.pts_timestamps_s):
        return float(recording.pts_timestamps_s[frame_index])
    fps = max(float(recording.fps or 25.0), 0.1)
    return float(max(0, frame_index) / fps)


def track_global_window(
    recording: RecordingRecord,
    clock: ClockOffsetConfig,
    start_frame: int,
    end_frame: int,
) -> Dict[str, Any]:
    """Convert a track's local frame bounds into global reference timestamps with uncertainty."""
    rel_start = recording_local_time_for_frame(recording, start_frame)
    rel_end = recording_local_time_for_frame(recording, max(start_frame, end_frame))
    if clock.mode == "unknown" or recording.recording_start_epoch_s is None:
        return {
            "timing_known": False,
            "local_start_s": round(rel_start, 4),
            "local_end_s": round(rel_end, 4),
            "global_start_s": None,
            "global_end_s": None,
            "global_start_iso": None,
            "global_end_iso": None,
            "uncertainty_seconds": None,
        }

    raw_start = float(recording.recording_start_epoch_s + rel_start)
    raw_end = float(recording.recording_start_epoch_s + rel_end)
    corr_start = corrected_time_seconds(raw_start, clock)
    corr_end = corrected_time_seconds(raw_end, clock)
    unc = float(max(recording.timing_uncertainty_seconds, 0.05) + clock.uncertainty_seconds)
    return {
        "timing_known": corr_start is not None and corr_end is not None,
        "local_start_s": round(raw_start, 4),
        "local_end_s": round(raw_end, 4),
        "global_start_s": round(corr_start, 4) if corr_start is not None else None,
        "global_end_s": round(corr_end, 4) if corr_end is not None else None,
        "global_start_iso": epoch_to_iso(corr_start),
        "global_end_iso": epoch_to_iso(corr_end),
        "global_start_ist": epoch_to_ist_iso(corr_start),
        "global_end_ist": epoch_to_ist_iso(corr_end),
        "uncertainty_seconds": round(unc, 4),
    }


def resolve_frame_at_global_time(
    recording: RecordingRecord,
    clock: ClockOffsetConfig,
    global_time_epoch_s: float,
) -> Dict[str, Any]:
    """Map a global reference time onto the closest recording frame (or explicit NO_RECORDING_AT_TIME)."""
    if clock.mode == "unknown":
        return {
            "status": "TIMING_UNKNOWN",
            "recording_id": recording.recording_id,
            "camera_id": recording.camera_id,
            "global_time_epoch_s": global_time_epoch_s,
            "global_time_iso": epoch_to_iso(global_time_epoch_s),
            "frame_index": None,
            "local_rel_seconds": None,
            "reason": "Camera clock synchronization is marked 'unknown'; cannot align to global timeline.",
        }

    if recording.recording_start_epoch_s is None:
        return {
            "status": "TIMING_UNKNOWN",
            "recording_id": recording.recording_id,
            "camera_id": recording.camera_id,
            "global_time_epoch_s": global_time_epoch_s,
            "global_time_iso": epoch_to_iso(global_time_epoch_s),
            "frame_index": None,
            "local_rel_seconds": None,
            "reason": "Recording start timestamp is missing; set recording start time or add sync anchor.",
        }

    local_target_epoch = local_time_from_corrected(global_time_epoch_s, clock)
    if local_target_epoch is None:
        return {
            "status": "TIMING_UNKNOWN",
            "recording_id": recording.recording_id,
            "camera_id": recording.camera_id,
            "global_time_epoch_s": global_time_epoch_s,
            "frame_index": None,
            "reason": "Clock inverse mapping failed.",
        }

    rel_s = float(local_target_epoch - recording.recording_start_epoch_s)
    duration = float(recording.duration_seconds or 0.0)
    if duration <= 0.0 and recording.frame_count and recording.fps > 0:
        duration = float(recording.frame_count / recording.fps)

    # Tolerate 1 frame boundary epsilon at clip start/end, otherwise mark gap
    eps = 1.0 / max(float(recording.fps or 25.0), 1.0)
    if rel_s < -eps or (duration > 0.0 and rel_s > duration + eps):
        return {
            "status": "NO_RECORDING_AT_TIME",
            "recording_id": recording.recording_id,
            "camera_id": recording.camera_id,
            "global_time_epoch_s": global_time_epoch_s,
            "global_time_iso": epoch_to_iso(global_time_epoch_s),
            "frame_index": None,
            "local_rel_seconds": round(rel_s, 4),
            "reason": (
                f"Target time is outside recording coverage "
                f"(relative offset {rel_s:.3f}s vs [0.000s, {duration:.3f}s])."
            ),
        }

    rel_clamped = max(0.0, min(rel_s, max(0.0, duration)))
    pts_list = recording.pts_timestamps_s
    if pts_list:
        idx = bisect.bisect_left(pts_list, rel_clamped)
        if idx >= len(pts_list):
            frame_idx = len(pts_list) - 1
        elif idx == 0:
            frame_idx = 0
        else:
            prev_diff = abs(pts_list[idx - 1] - rel_clamped)
            curr_diff = abs(pts_list[idx] - rel_clamped)
            frame_idx = (idx - 1) if prev_diff <= curr_diff else idx
        matched_pts_s = float(pts_list[frame_idx])
    else:
        fps = max(float(recording.fps or 25.0), 0.1)
        max_idx = max(0, (recording.frame_count or 1) - 1)
        frame_idx = min(max_idx, max(0, int(round(rel_clamped * fps))))
        matched_pts_s = float(frame_idx / fps)

    timing_basis = "container_pts" if pts_list and "pts" in recording.timestamp_source else "uniform_fps_fallback"
    drift_ms = compute_drift_seconds(local_target_epoch, clock) * 1000.0
    return {
        "status": "OK",
        "recording_id": recording.recording_id,
        "camera_id": recording.camera_id,
        "global_time_epoch_s": round(global_time_epoch_s, 4),
        "global_time_iso": epoch_to_iso(global_time_epoch_s),
        "frame_index": int(frame_idx),
        "local_rel_seconds": round(matched_pts_s, 4),
        "target_rel_seconds": round(rel_s, 4),
        "alignment_residual_ms": round(abs(matched_pts_s - rel_clamped) * 1000.0, 2),
        "applied_offset_seconds": round(clock.offset_seconds, 4),
        "applied_drift_ms": round(drift_ms, 2),
        "timing_uncertainty_seconds": round(recording.timing_uncertainty_seconds + clock.uncertainty_seconds, 4),
        "timing_basis": timing_basis,
    }
