"""Frame/video quality analysis, forensic metrics, and explainable recommendations."""

from m5_standalone.metrics.analyzer import (
    analyze_frame,
    analyze_video_sample,
    generate_recommendations,
)
from m5_standalone.metrics.quality import compare_before_after, compute_histograms

__all__ = [
    "analyze_frame",
    "analyze_video_sample",
    "compare_before_after",
    "compute_histograms",
    "generate_recommendations",
]
