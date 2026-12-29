"""Automatic detail degradation analyzer, forward consistency check & quality comparison."""

from m6_standalone.metrics.analyzer import (
    analyze_frame_degradation,
    analyze_video_degradation,
    compare_before_after_m6,
)
from m6_standalone.metrics.consistency import evaluate_restoration_consistency

__all__ = [
    "analyze_frame_degradation",
    "analyze_video_degradation",
    "compare_before_after_m6",
    "evaluate_restoration_consistency",
]
