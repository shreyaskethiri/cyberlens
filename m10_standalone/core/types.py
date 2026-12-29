"""Typed Data Contracts for M10 Multi-Camera Vehicle Re-Identification & Correlation (Schema ps09.m10.v1)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


M10Profile = Literal["fast", "balanced", "maximum_recovery"]

TemporalStatus = Literal[
    "TEMPORALLY_COMPATIBLE",
    "TEMPORALLY_INCOMPATIBLE",
    "TIMING_UNCERTAIN",
    "CONNECTIVITY_UNKNOWN",
    "INSUFFICIENT_INFORMATION",
]

ReviewDecision = Literal[
    "UNREVIEWED",
    "UNDER_REVIEW",
    "ASSOCIATION_ACCEPTED",
    "ASSOCIATION_REJECTED",
    "UNRESOLVED",
    "CONFLICTING_EVIDENCE",
]


class M10CaseRecord(BaseModel):
    schema_version: str = "ps09.m10.v1"
    case_id: str
    name: str
    description: str = ""
    reference_mode: str = "utc"
    active_profile: M10Profile = "balanced"
    active_model_id: str = "osnet_ain_x1_0_vehicle_reid"
    created_at_utc: str = ""
    updated_at_utc: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ClockOffsetConfig(BaseModel):
    """Linear clock alignment: corrected_time = recorded_time + offset_seconds + drift."""
    mode: Literal["manual_offset", "anchor_fitted", "reference_clock", "unknown"] = "manual_offset"
    offset_seconds: float = 0.0
    drift_rate_ppm: float = 0.0
    drift_reference_epoch_s: Optional[float] = None
    uncertainty_seconds: float = 1.0
    source: str = "manual"
    notes: str = ""


class SyncAnchorRecord(BaseModel):
    anchor_id: str
    case_id: str
    camera_id: str
    recording_id: str
    frame_index: int = 0
    recorded_time_s: float
    reference_time_s: float
    note: str = ""
    residual_error_ms: Optional[float] = None
    created_at_utc: str = ""


class CameraRecord(BaseModel):
    schema_version: str = "ps09.m10.v1"
    camera_id: str
    case_id: str
    name: str
    location_label: str = ""
    zone: str = ""
    notes: str = ""
    fps_nominal: Optional[float] = None
    resolution: Optional[str] = None
    clock_config: ClockOffsetConfig = Field(default_factory=ClockOffsetConfig)
    recording_ids: List[str] = Field(default_factory=list)
    created_at_utc: str = ""


class RecordingRecord(BaseModel):
    schema_version: str = "ps09.m10.v1"
    recording_id: str
    case_id: str
    camera_id: str
    file_path: str
    source_sha256: str
    file_size_bytes: int = 0
    container: str = "unknown"
    video_codec: Optional[str] = None
    width: int = 0
    height: int = 0
    fps: float = 25.0
    duration_seconds: Optional[float] = None
    frame_count: int = 0
    recording_start_iso: Optional[str] = None
    recording_start_epoch_s: Optional[float] = None
    timestamp_source: str = "uniform_fps_fallback"
    timing_uncertainty_seconds: float = 0.5
    pts_timestamps_s: List[float] = Field(default_factory=list)
    source_artifact_tier: str = "evidentiary"
    workbench_evidence_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CameraTopologyEdge(BaseModel):
    edge_id: str
    case_id: str
    from_camera_id: str
    to_camera_id: str
    min_travel_seconds: float = 1.0
    max_travel_seconds: float = 120.0
    expected_travel_seconds: Optional[float] = None
    bidirectional: bool = True
    notes: str = ""


class VehicleQualityReport(BaseModel):
    width_px: int = 0
    height_px: int = 0
    area_px: int = 0
    laplacian_sharpness: float = 0.0
    motion_blur_score: float = 0.0
    underexposed_fraction: float = 0.0
    overexposed_fraction: float = 0.0
    detection_score: float = 0.0
    occlusion_iou_max: float = 0.0
    color_reliability: float = 0.0
    composite_quality_score: float = 0.0
    quality_grade: Literal["GOOD", "USABLE_DEGRADED", "POOR_REJECTED"] = "USABLE_DEGRADED"
    warnings: List[str] = Field(default_factory=list)


class PlateEvidenceRef(BaseModel):
    plate_observation_id: Optional[str] = None
    status: str = "NO_PLATE"
    top_text: Optional[str] = None
    partial_pattern: Optional[str] = None
    calibrated_confidence: Optional[float] = None
    source_artifact_sha256: Optional[str] = None


class VehicleObservationSample(BaseModel):
    observation_id: str
    frame_index: int
    pts_us: Optional[int] = None
    local_time_s: float = 0.0
    global_time_s: Optional[float] = None
    global_time_iso: Optional[str] = None
    bbox_xyxy: List[float]
    raw_crop_path: str
    norm_crop_path: Optional[str] = None
    thumb_b64: Optional[str] = None
    quality: VehicleQualityReport
    selected_for_reid: bool = True


class LocalVehicleTrackRecord(BaseModel):
    schema_version: str = "ps09.m10.v1"
    global_track_uid: str
    case_id: str
    camera_id: str
    camera_name: str = ""
    recording_id: str
    local_track_id: int
    class_name: str = "car"
    start_frame: int = 0
    end_frame: int = 0
    observed_count: int = 0
    mean_detection_score: float = 0.5
    local_start_s: float = 0.0
    local_end_s: float = 0.0
    global_start_s: Optional[float] = None
    global_end_s: Optional[float] = None
    global_start_iso: Optional[str] = None
    global_end_iso: Optional[str] = None
    global_start_ist: Optional[str] = None
    global_end_ist: Optional[str] = None
    timing_known: bool = False
    timing_uncertainty_seconds: Optional[float] = None
    source_artifact_tier: str = "evidentiary"
    source_classification: str = "neural_analysis"
    representative_crop_path: Optional[str] = None
    representative_norm_crop_path: Optional[str] = None
    representative_thumb_b64: Optional[str] = None
    observations: List[VehicleObservationSample] = Field(default_factory=list)
    plate: Optional[PlateEvidenceRef] = None
    warnings: List[str] = Field(default_factory=list)


class VehicleFeatureVectorRecord(BaseModel):
    embedding_id: str
    case_id: str
    global_track_uid: str
    model_id: str
    model_version: str = "1.0.0"
    model_sha256: str
    variant: Literal["raw", "color_norm"] = "raw"
    dim: int = 512
    vector: List[float]


class TemporalCompatibilityResult(BaseModel):
    status: TemporalStatus
    delta_seconds: Optional[float] = None
    expected_min_seconds: Optional[float] = None
    expected_max_seconds: Optional[float] = None
    uncertainty_margin_seconds: Optional[float] = None
    edge_id: Optional[str] = None
    explanation: str = ""


class ScoreBreakdown(BaseModel):
    raw_appearance_similarity: float
    normalized_appearance_similarity: Optional[float] = None
    effective_appearance_score: float
    temporal_adjustment: float = 0.0
    plate_adjustment: Optional[float] = None
    plate_match_status: str = "INSUFFICIENT_PLATE_EVIDENCE"
    quality_factor: float = 1.0
    final_rank_score: float = 0.0
    reasons: List[str] = Field(default_factory=list)


class InvestigatorReviewRecord(BaseModel):
    review_id: str
    case_id: str
    candidate_id: str
    reviewer_id: str = "investigator"
    previous_status: ReviewDecision
    status: ReviewDecision
    note: str = ""
    evidence_checked: List[str] = Field(default_factory=list)
    reviewed_at_utc: str = ""


class CandidateAssociation(BaseModel):
    schema_version: str = "ps09.m10.v1"
    candidate_id: str
    case_id: str
    query_global_track_uid: str
    target_global_track_uid: str
    query_camera_id: str
    query_camera_name: str = ""
    target_camera_id: str
    target_camera_name: str = ""
    query_local_track_id: int
    target_local_track_id: int
    rank: int = 1
    profile: M10Profile = "balanced"
    model_id: str
    model_version: str = "1.0.0"
    config_fingerprint: str = ""
    temporal: TemporalCompatibilityResult
    score: ScoreBreakdown
    source_classification: str = "neural_analysis"
    warnings: List[str] = Field(default_factory=list)
    review_status: ReviewDecision = "UNREVIEWED"
    review_history: List[InvestigatorReviewRecord] = Field(default_factory=list)


class TimelineEventRecord(BaseModel):
    event_id: str
    case_id: str
    event_type: Literal["vehicle_track", "sync_anchor", "person_bookmark"]
    camera_id: str
    camera_name: str = ""
    recording_id: Optional[str] = None
    global_track_uid: Optional[str] = None
    global_start_s: Optional[float] = None
    global_end_s: Optional[float] = None
    global_start_iso: Optional[str] = None
    global_end_iso: Optional[str] = None
    global_start_ist: Optional[str] = None
    global_end_ist: Optional[str] = None
    timing_known: bool = True
    timing_uncertainty_seconds: Optional[float] = None
    label: str
    review_status: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class RouteStepNode(BaseModel):
    camera_id: str
    camera_name: str
    global_track_uid: Optional[str] = None
    global_start_iso: Optional[str] = None
    global_end_iso: Optional[str] = None
    global_start_ist: Optional[str] = None
    global_start_s: Optional[float] = None
    candidate_score: Optional[float] = None
    review_status: Optional[str] = None
    is_gap_unknown: bool = False
    transit_gap_seconds: Optional[float] = None


class RouteHypothesis(BaseModel):
    hypothesis_id: str
    case_id: str
    title: str
    status: str
    confidence_note: str = ""
    steps: List[RouteStepNode] = Field(default_factory=list)


class M10PersonBookmark(BaseModel):
    bookmark_id: str
    case_id: str
    camera_id: str
    recording_id: str
    frame_index: int
    local_track_id: Optional[int] = None
    global_time_s: Optional[float] = None
    global_time_iso: Optional[str] = None
    bbox_xyxy: Optional[List[float]] = None
    note: str = ""
    created_by: str = "investigator"
    created_at_utc: str = ""
    biometric_reid_prohibited: bool = True
