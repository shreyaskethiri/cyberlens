"""M9 Video Streaming & Processor Package."""

from m9_standalone.video.io import (
    AnnotatedVideoWriter,
    VideoMetadata,
    decode_single_frame,
    ensure_browser_h264_proxy,
    iter_decoded_frames,
    probe_video,
)
from m9_standalone.video.processor import (
    process_single_frame_region,
    process_video_face_pipeline,
)

__all__ = [
    "AnnotatedVideoWriter",
    "VideoMetadata",
    "decode_single_frame",
    "ensure_browser_h264_proxy",
    "iter_decoded_frames",
    "probe_video",
    "process_single_frame_region",
    "process_video_face_pipeline",
]
