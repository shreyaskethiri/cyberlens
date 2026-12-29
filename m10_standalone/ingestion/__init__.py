"""Vehicle ingestion, quality selection, color normalization, and M8 plate attachment."""

from .color_norm import assess_color_reliability, conservative_color_normalize
from .plate_adapter import attach_m8_plates_to_tracks, compare_plate_evidence
from .track_adapter import (
    VEHICLE_CLASSES,
    PERSON_CLASSES,
    PROFILE_MAX_OBSERVATIONS,
    ingest_m7_tracks_for_recording,
    quality_from_bgr_crop,
)

__all__ = [
    "PERSON_CLASSES",
    "PROFILE_MAX_OBSERVATIONS",
    "VEHICLE_CLASSES",
    "assess_color_reliability",
    "attach_m8_plates_to_tracks",
    "compare_plate_evidence",
    "conservative_color_normalize",
    "ingest_m7_tracks_for_recording",
    "quality_from_bgr_crop",
]
