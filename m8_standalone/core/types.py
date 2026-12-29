"""Authoritative Typed Data Contracts for Standalone M8 ALPR."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class M8AnalysisConfig(BaseModel):
    recipe_id: str = "quick_indian_alpr"
    name: str = "Custom M8 ALPR Pipeline"
    detector_id: str = "yolov9_t384_plate"  # yolov9_t384_plate | yolov9_s608_plate | plate_rtdetr | manual_only
    detector_runtime: str = "onnxruntime"  # onnxruntime | openvino
    device: str = "cpu"  # cpu | gpu
    detector_conf: float = Field(default=0.25, ge=0.05, le=0.95)
    detector_nms_iou: float = Field(default=0.45, ge=0.1, le=0.95)
    ocr_engine: str = "ppocr_v4_rec"  # ppocr_v4_rec | parseq_tiny | parseq_base | tesseract_classic
    use_dual_ocr: bool = True
    secondary_ocr_engine: str = "parseq_tiny"
    include_tesseract_baseline: bool = True
    enable_rectification: bool = True
    use_tight_ocr_route: bool = True
    rectification_interpolation: str = "bicubic"  # bilinear | bicubic | lanczos4
    force_layout: str = "auto"  # auto | single_line | double_line
    restoration_mode: str = "compare_all"  # none | conventional | ai_lead | compare_all
    enable_multiframe_fusion: bool = True
    top_k_frames: int = Field(default=6, ge=1, le=20)
    use_m7_vehicle_proposals: bool = True
    enable_grammar: bool = True
    allowed_formats: List[str] = Field(
        default_factory=lambda: ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"]
    )
    unknown_char_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    unknown_margin_threshold: float = Field(default=0.15, ge=0.01, le=0.90)
    temperature_scaling: float = Field(default=1.15, ge=0.5, le=4.0)
    top_n_hypotheses: int = Field(default=5, ge=1, le=10)
    sample_stride: int = Field(default=1, ge=1, le=30)
    source_artifact_tier: str = "evidentiary"  # evidentiary | lead
    manual_bbox_xyxy: Optional[List[float]] = None
    manual_corners_px: Optional[List[List[float]]] = None


class PlateQualityMetrics(BaseModel):
    width_px: int
    height_px: int
    char_height_est_px: float
    laplacian_sharpness: float
    motion_blur_score: float
    glare_fraction: float
    underexposed_fraction: float
    contrast_std: float
    perspective_skew_deg: float
    noise_sigma: float
    usability_verdict: str  # GOOD | USABLE_DEGRADED | UNREADABLE
    composite_rank_score: float
    rejection_reasons: List[str] = Field(default_factory=list)


class PlateDetectionRecord(BaseModel):
    plate_det_id: str
    frame_index: int
    pts_us: Optional[int] = None
    bbox_xyxy: List[float]
    raw_score: float
    detector_id: str
    detector_sha256: str
    proposal_source: str = "plate_detector"  # plate_detector | m7_vehicle_roi | manual_roi
    associated_m7_vehicle_track_id: Optional[str] = None
    m7_vehicle_bbox_xyxy: Optional[List[float]] = None
    m7_vehicle_class: Optional[str] = None
    source_classification: str = "neural_analysis"
    warnings: List[str] = Field(default_factory=list)


class PlateRectificationResult(BaseModel):
    applied: bool
    bypass_reason: Optional[str] = None
    layout_type: str = "single_line"  # single_line | double_line
    corners_px: List[List[float]] = Field(default_factory=list)
    homography_3x3: Optional[List[List[float]]] = None
    interpolation: str = "bicubic"
    output_size_wh: Tuple[int, int] = (256, 64)
    perspective_skew_deg: float = 0.0


class CharProbabilityInfo(BaseModel):
    pos: int
    char: str
    display_char: str  # '?' when uncertain/below threshold
    raw_prob: float
    calibrated_prob: float
    top2_char: str
    top2_prob: float
    margin: float
    is_uncertain: bool
    alternatives: List[Tuple[str, float]] = Field(default_factory=list)


class EngineReadRecord(BaseModel):
    engine_id: str
    model_sha256: Optional[str] = None
    unconstrained_text: str
    native_text_unverified: Optional[str] = None
    pattern_text: str
    raw_score: float
    calibrated_confidence: float
    per_char: List[CharProbabilityInfo] = Field(default_factory=list)
    unknown_positions: List[int] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    available: bool = True
    error: Optional[str] = None


class PlateHypothesis(BaseModel):
    rank: int
    text: str
    pattern_text_with_unknowns: str
    raw_score: float
    calibrated_confidence: float
    grammar_matched: bool
    format_type: str
    per_char: List[CharProbabilityInfo] = Field(default_factory=list)
    unknown_positions: List[int] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class GrammarInfluenceReport(BaseModel):
    enabled: bool
    differs_from_unconstrained: bool
    unconstrained_text: str
    constrained_top_text: str
    changed_positions: List[int] = Field(default_factory=list)
    edits: List[Dict[str, Any]] = Field(default_factory=list)


class OperatorReviewRecord(BaseModel):
    human_confirmed: bool = False
    edited_text: Optional[str] = None
    review_note: Optional[str] = None
    reviewer_id: Optional[str] = None
    timestamp_utc: Optional[str] = None


class M8PlateObservation(BaseModel):
    plate_observation_id: str
    local_plate_track_id: Optional[str] = None
    associated_m7_vehicle_track_id: Optional[str] = None
    status: str  # READ_CONFIDENT_CANDIDATE | READ_PARTIAL | READ_AMBIGUOUS | NON_STANDARD | UNREADABLE | NO_PLATE_DETECTED
    source_artifact_sha256: str
    frame_indices_used: List[int] = Field(default_factory=list)
    timestamps_us: List[Optional[int]] = Field(default_factory=list)
    bounding_boxes: List[List[float]] = Field(default_factory=list)
    rectification: PlateRectificationResult
    quality: PlateQualityMetrics
    crops_b64: Dict[str, Optional[str]] = Field(default_factory=dict)
    candidate_frames: List[Dict[str, Any]] = Field(default_factory=list)
    rejected_frames: List[Dict[str, Any]] = Field(default_factory=list)
    candidates: List[PlateHypothesis] = Field(default_factory=list)
    partial_pattern: str = ""
    unconstrained_read: Dict[str, Any] = Field(default_factory=dict)
    native_script_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    grammar_influence: GrammarInfluenceReport
    engine_comparison: Dict[str, Any] = Field(default_factory=dict)
    route_comparison: Dict[str, Any] = Field(default_factory=dict)
    uncertainty_summary: Dict[str, Any] = Field(default_factory=dict)
    classification: Dict[str, Any] = Field(default_factory=dict)
    operator_review: OperatorReviewRecord = Field(default_factory=OperatorReviewRecord)
    provenance: Dict[str, Any] = Field(default_factory=dict)
