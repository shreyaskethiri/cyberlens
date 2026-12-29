"""Clock synchronization, drift modeling, and multi-camera PTS alignment for M10."""

from .synchronizer import (
    compute_clock_solution_from_anchors,
    corrected_time_seconds,
    epoch_to_iso,
    fit_clock_offset_and_drift,
    format_hms_ms,
    iso_to_epoch,
    local_time_from_corrected,
    probe_video_metadata_and_pts,
    recording_local_time_for_frame,
    resolve_frame_at_global_time,
    track_global_window,
)

__all__ = [
    "compute_clock_solution_from_anchors",
    "corrected_time_seconds",
    "epoch_to_iso",
    "fit_clock_offset_and_drift",
    "format_hms_ms",
    "iso_to_epoch",
    "local_time_from_corrected",
    "probe_video_metadata_and_pts",
    "recording_local_time_for_frame",
    "resolve_frame_at_global_time",
    "track_global_window",
]
