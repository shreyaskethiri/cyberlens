"""Core typed contracts for Standalone M7 — Object Detection, Segmentation, Tracking & Motion."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class OperationalTier(str, Enum):
    EVIDENTIARY = "evidentiary"
    ANALYSIS = "analysis"
    LEAD = "lead"


class DeterminismClass(str, Enum):
    D0 = "D0"  # Deterministic traditional CV/DSP (motion subtraction, flow, tracking math)
    D1 = "D1"  # Pinned neural detection/segmentation model


def escalate_source_classification(source_tier: str, uses_neural_model: bool) -> str:
    if str(source_tier).lower() == "lead":
        return "ai_reconstructed_input_analysis"
    if uses_neural_model:
        return "neural_analysis"
    return "conventional_motion_analysis"


class FrameFormatInfo(BaseModel):
    bit_depth: int = 8
    color_space: str = "BGR"
    channels: int = 3
    width: int = 0
    height: int = 0
    dtype: str = "uint8"
    pixel_format: str = "yuv420p"


class RegionConfig(BaseModel):
    region_id: str
    name: str
    shape: str = "rect"  # rect | polygon
    zone_type: str = "inclusion"  # inclusion | exclusion | analytics
    points: List[List[float]] = Field(default_factory=list)  # [[x,y], ...] for polygon or [[x1,y1],[x2,y2]] for rect
    enabled: bool = True


class CountingLineConfig(BaseModel):
    line_id: str
    name: str
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    direction_label_ab: str = "A->B"
    direction_label_ba: str = "B->A"
    enabled: bool = True


class ObjectQualityMetrics(BaseModel):
    width_px: int
    height_px: int
    area_px: int
    laplacian_sharpness: float
    gradient_energy: float
    underexposed_fraction: float
    overexposed_fraction: float
    rms_contrast: float
    noise_sigma: float
    motion_blur_px: float
    aspect_ratio: float
    occlusion_iou_max: float
    detection_score: float
    bbox_stability: float
    segmentation_completeness: Optional[float] = None
    composite_rank_score: float
    accepted: bool = True
    rejection_reasons: List[str] = Field(default_factory=list)


class DetectionRecord(BaseModel):
    detection_id: str
    frame_index: int
    pts_us: Optional[int] = None
    class_id: int
    class_name: str
    bbox_xyxy: List[float]  # [x1, y1, x2, y2] in original source pixel coordinates
    raw_score: float  # Raw uncalibrated detector score
    score_note: str = "Uncalibrated raw model score (not verified probability)"
    model_id: str
    model_sha256: str
    inference_resolution: Tuple[int, int]
    coordinate_space: str = "original_source_pixels"
    mask_polygon: Optional[List[List[float]]] = None
    mask_area_px: Optional[int] = None
    mask_rle: Optional[Dict[str, Any]] = None
    roi_ids: List[str] = Field(default_factory=list)
    quality: Optional[ObjectQualityMetrics] = None
    source_classification: str = "neural_analysis"  # neural_analysis | ai_reconstructed_input_analysis | enhancement_only
    enhancement_status: str = "original_observed"  # original_observed | confirmed_in_both | enhancement_only | original_only
    human_confirmed: bool = False
    warnings: List[str] = Field(default_factory=list)


class TrackObservation(BaseModel):
    frame_index: int
    pts_us: Optional[int] = None
    bbox_xyxy: List[float]
    predicted_bbox_xyxy: Optional[List[float]] = None
    is_predicted: bool = False
    observed_status: str = "OBSERVED"  # OBSERVED | PREDICTED_ONLY | OCCLUDED_LOST | SCENE_RESET
    detection_id: Optional[str] = None
    raw_score: Optional[float] = None
    velocity_px_per_frame: Tuple[float, float] = (0.0, 0.0)
    speed_px_per_frame: float = 0.0
    quality_score: Optional[float] = None
    quality: Optional[ObjectQualityMetrics] = None


class BestFrameCandidate(BaseModel):
    frame_index: int
    pts_us: Optional[int] = None
    track_id: int
    class_name: str
    bbox_xyxy: List[float]
    raw_score: float
    quality: ObjectQualityMetrics
    crop_path: Optional[str] = None
    crop_sha256: Optional[str] = None
    crop_b64: Optional[str] = None
    accepted: bool = True
    selection_reason: str = ""
    rejected_reasons: List[str] = Field(default_factory=list)


class TrackRecord(BaseModel):
    track_id: int  # Strictly local to this video recording and job
    local_scope_note: str = "Recording-local & job-local identifier only (no cross-camera or biometric identity)"
    class_id: int
    class_name: str
    status: str  # TENTATIVE | CONFIRMED | LOST | TERMINATED
    start_frame: int
    end_frame: int
    duration_frames: int
    observed_count: int
    predicted_count: int
    mean_raw_score: float
    avg_velocity_px_per_frame: Tuple[float, float] = (0.0, 0.0)
    avg_speed_px_per_frame: float = 0.0
    motion_direction_deg: Optional[float] = None
    scene_ids: List[int] = Field(default_factory=list)
    observations: List[TrackObservation] = Field(default_factory=list)
    best_frames: List[BestFrameCandidate] = Field(default_factory=list)
    rejected_candidates: List[BestFrameCandidate] = Field(default_factory=list)
    association_warnings: List[str] = Field(default_factory=list)


class MotionRegionRecord(BaseModel):
    region_obs_id: str
    frame_index: int
    pts_us: Optional[int] = None
    bbox_xyxy: List[float]
    area_px: int
    centroid_xy: Tuple[float, float]
    method: str  # frame_diff | mog2 | knn
    classification: str = "UNCLASSIFIED_MOTION_REGION"
    note: str = "Traditional foreground motion blob; not semantically classified as person or vehicle"


class FlowVectorRecord(BaseModel):
    frame_index: int
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    dx: float
    dy: float
    magnitude_px: float
    source_space: str = "image_pixels_per_frame"


class RegionEventRecord(BaseModel):
    event_id: str
    frame_index: int
    pts_us: Optional[int] = None
    track_id: int
    class_name: str
    event_type: str  # ENTER | EXIT | LINE_CROSS_AB | LINE_CROSS_BA
    target_id: str
    target_name: str
    confidence_note: str = "Inferred from local bounding-box geometry; requires human review"


class M7AnalysisConfig(BaseModel):
    recipe_id: str = "custom_m7"
    name: str = "Custom M7 Detection & Tracking"
    model_id: str = "yolox_nano"
    runtime: str = "onnxruntime"  # pytorch | onnxruntime | openvino
    device: str = "cpu"  # cpu | gpu
    cpu_threads: int = 8
    enable_detection: bool = True
    enable_segmentation: bool = False
    seg_model_id: str = "rtmdet_ins_tiny"
    conf_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    nms_iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    input_size: int = Field(default=640, ge=320, le=1280)
    target_group: str = "vehicles_and_people"  # vehicles | people | vehicles_and_people | all | custom
    custom_classes: List[str] = Field(default_factory=list)
    enable_tiling: bool = False
    tile_size: int = Field(default=640, ge=256, le=1024)
    tile_overlap: int = Field(default=128, ge=0, le=256)
    multi_scale: bool = False
    tracker_type: str = "bytetrack"  # none | bytetrack | botsort
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.12
    track_max_lost: int = 12
    track_iou_thresh: float = 0.28
    relink_enabled: bool = True
    motion_method: str = "none"  # none | frame_diff | mog2 | knn
    motion_sensitivity: float = 0.35
    motion_min_area: int = 250
    flow_method: str = "lucas_kanade"  # none | lucas_kanade | farneback
    sample_stride: int = Field(default=1, ge=1, le=30)
    top_k_best_frames: int = Field(default=10, ge=1, le=30)
    min_best_frame_height_px: int = Field(default=20, ge=4, le=512)
    dedup_iou_threshold: float = 0.92
    regions: List[RegionConfig] = Field(default_factory=list)
    counting_lines: List[CountingLineConfig] = Field(default_factory=list)
    source_artifact_tier: str = "evidentiary"  # evidentiary | lead (from M5/M6)
    calibrated_homography_3x3: Optional[List[List[float]]] = None
    calibrated_units: Optional[str] = None
