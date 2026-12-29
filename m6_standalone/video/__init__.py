"""Video IO & bounded-memory M6 processing package."""

from m6_standalone.video.io import (
    StreamingVideoWriter,
    VideoMetadata,
    decode_frame_window,
    decode_single_frame,
    ensure_browser_h264_proxy,
    iter_video_frames,
    probe_video,
    sample_video_frames,
)
from m6_standalone.video.processor import process_video_with_recipe

__all__ = [
    "StreamingVideoWriter",
    "VideoMetadata",
    "decode_frame_window",
    "decode_single_frame",
    "ensure_browser_h264_proxy",
    "iter_video_frames",
    "probe_video",
    "process_video_with_recipe",
    "sample_video_frames",
]
