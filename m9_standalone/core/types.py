"""Authoritative Data Contracts & Forensic Safeguards for M9 Facial Region Restoration."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class FaceOutputClass(str, Enum):
    ORIGINAL_OBSERVATION = "ORIGINAL_OBSERVATION"
    CONVENTIONAL_DERIVATIVE = "CONVENTIONAL_DERIVATIVE"
    MULTIFRAME_RECONSTRUCTION = "MULTIFRAME_RECONSTRUCTION"
    AI_ASSISTED_LEAD_DERIVATIVE = "AI_ASSISTED_LEAD_DERIVATIVE"


LEAD_WARNING_BANNER = "AI-RECONSTRUCTED — NOT FOR IDENTIFICATION (LEAD TIER ONLY)"

MANDATORY_SAFEGUARD_WARNINGS = [
    "Generated or reconstructed facial details may not exist in the original observation.",
    "Apparent visual clarity does not establish identity accuracy or evidentiary authenticity.",
    "Output must not be used as sole biometric or personal identification evidence.",
    "Unresolved small/blurred characteristics remain unresolved unless directly corroborated.",
]


class M9AnalysisConfig(BaseModel):
    recipe_id: str = "conservative_face_visibility"
    name: str = "Custom M9 Facial Restoration"
    restoration_mode: str = "conservative"  # conservative | ai_lead | compare_all
    detector_id: str = "yunet_2023mar"  # yunet_2023mar | scrfd_500m_bn | manual_only
    detector_runtime: str = "onnxruntime"  # opencv_yn | onnxruntime | openvino
    device: str = "cpu"  # cpu | gpu
    detector_conf: float = Field(default=0.45, ge=0.05, le=0.95)
    detector_nms_iou: float = Field(default=0.40, ge=0.1, le=0.90)
    detector_input_size: int = Field(default=640, ge=320, le=1280)
    enable_roi_filter: bool = False
    roi_box_xyxy: Optional[List[float]] = None
    manual_bbox_xyxy: Optional[List[float]] = None
    manual_landmarks_5pt: Optional[List[List[float]]] = None

    enable_alignment: bool = True
    crop_margin_ratio: float = Field(default=0.25, ge=0.0, le=0.75)
    aligned_size: int = 512
    alignment_interpolation: str = "bicubic"  # bilinear | bicubic | lanczos4
    preserve_aspect_without_landmarks: bool = True

    photometric_ops: List[str] = Field(default_factory=lambda: ["clahe", "nlm_denoise"])
    exposure_gamma: float = Field(default=1.0, ge=0.3, le=3.5)
    clahe_clip_limit: float = Field(default=2.0, ge=0.5, le=6.0)
    denoise_strength: float = Field(default=5.0, ge=0.0, le=20.0)
    preserve_monochrome_ir: bool = True

    detail_ops: List[str] = Field(default_factory=lambda: ["edge_aware_sharpen"])
    sharpen_amount: float = Field(default=0.45, ge=0.0, le=2.0)
    deblur_kernel_size: int = Field(default=5, ge=3, le=15)
    deblur_iterations: int = Field(default=6, ge=1, le=25)
    detail_upscale_factor: float = Field(default=2.0, ge=1.0, le=4.0)

    enable_neural_general: bool = False
    neural_general_op: str = "ai_deblur_opencv_nafnet"  # ai_deblur_restormer_motion | ai_deblur_restormer_defocus | ai_deblur_opencv_nafnet | ai_sr_realesrgan_x2plus

    enable_gfpgan: bool = False
    gfpgan_blend: float = Field(default=0.80, ge=0.0, le=1.0)
    gfpgan_enhance_background: bool = False

    enable_codeformer: bool = False
    codeformer_fidelity_weights: List[float] = Field(default_factory=lambda: [0.5, 0.75, 1.0])
    default_codeformer_fidelity: float = Field(default=0.75, ge=0.0, le=1.0)

    enable_multiframe_fusion: bool = False
    multiframe_method: str = "robust_weighted"  # robust_weighted | median | huber
    top_k_frames: int = Field(default=6, ge=1, le=20)
    enable_temporal_smoothing: bool = False
    temporal_ema_alpha: float = Field(default=0.35, ge=0.05, le=0.95)
    watermark_lead_exports: bool = True
    sample_stride: int = Field(default=1, ge=1, le=30)
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = None
    target_frames: Optional[List[int]] = None
    enable_m7_person_zoom: bool = False
    prefer_m7_person_rois: bool = False
    source_artifact_tier: str = "evidentiary"


class FaceLandmarks5Pt(BaseModel):
    right_eye: List[float]  # [x, y]
    left_eye: List[float]
    nose_tip: List[float]
    mouth_right: List[float]
    mouth_left: List[float]
    reliability_score: float
    accepted: bool
    rejection_reason: Optional[str] = None
    inter_ocular_px: float = 0.0
    roll_deg: float = 0.0
    yaw_symmetry_ratio: float = 1.0


class FaceDetectionRecord(BaseModel):
    face_region_id: str
    frame_index: int
    pts_us: Optional[int] = None
    bbox_xyxy: List[float]
    raw_score: float
    detector_id: str
    detector_sha256: str
    input_resolution: Tuple[int, int]
    coordinate_space: str = "original_source_pixels"
    proposal_source: str = "face_detector"  # face_detector | manual_roi | m7_person_roi
    landmarks: Optional[FaceLandmarks5Pt] = None
    limitations: List[str] = Field(default_factory=list)


class FaceGeometryRecord(BaseModel):
    applied_alignment: bool
    alignment_method: str  # 5pt_similarity | bbox_aspect_crop | bypassed
    bypass_reason: Optional[str] = None
    source_bbox_xyxy: List[float]
    expanded_bbox_xyxy: List[float]
    transform_matrix_2x3: Optional[List[List[float]]] = None
    inverse_matrix_2x3: Optional[List[List[float]]] = None
    interpolation: str = "bicubic"
    original_crop_wh: Tuple[int, int]
    aligned_wh: Tuple[int, int]
    margin_ratio: float
    validity_coverage: float = 1.0


class FaceQualityMetrics(BaseModel):
    face_width_px: int
    face_height_px: int
    inter_ocular_px: float
    laplacian_sharpness: float
    blur_severity: float  # [0..1] higher = blurrier
    exposure_mean: float
    dynamic_range: float
    contrast_std: float
    noise_sigma: float
    compression_blockiness: float
    saturation_mean: float
    highlight_clip_fraction: float
    underexposed_fraction: float
    occlusion_estimate: float
    landmark_reliability: float
    pose_distortion_score: float
    texture_entropy: float
    source_information_score: float
    usability_verdict: str  # SUFFICIENT | DEGRADED_LIMITED | INSUFFICIENT_SOURCE_DETAIL
    insufficient_source_detail: bool = False
    composite_rank_score: float
    rejection_reasons: List[str] = Field(default_factory=list)


class RestorationAlternativeRecord(BaseModel):
    variant_id: str
    display_name: str
    operation_or_model: str
    model_sha256: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    output_wh: Tuple[int, int]
    output_class: FaceOutputClass
    effective_tier: str  # evidentiary | lead
    watermarked: bool = False
    image_b64: Optional[str] = None
    artifact_metrics: Dict[str, Any] = Field(default_factory=dict)
    comparison_vs_original: Dict[str, Any] = Field(default_factory=dict)
    forward_degradation_residual: Optional[Dict[str, Any]] = None
    warnings: List[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    error: Optional[str] = None


class M9FaceObservation(BaseModel):
    observation_id: str
    local_face_track_id: Optional[str] = None
    local_scope_note: str = "Geometric spatial tracking only; NOT biometric identity verification."
    source_artifact_sha256: str = ""
    frame_indices_used: List[int] = Field(default_factory=list)
    timestamps_us: List[Optional[int]] = Field(default_factory=list)
    detection: FaceDetectionRecord
    geometry: FaceGeometryRecord
    quality: FaceQualityMetrics
    candidate_frames: List[Dict[str, Any]] = Field(default_factory=list)
    rejected_frames: List[Dict[str, Any]] = Field(default_factory=list)
    alternatives: Dict[str, RestorationAlternativeRecord] = Field(default_factory=dict)
    multiframe_provenance: Optional[Dict[str, Any]] = None
    temporal_consistency: Optional[Dict[str, Any]] = None
    uncertainty_analysis: Dict[str, Any] = Field(default_factory=dict)
    operator_confirmation: Dict[str, Any] = Field(default_factory=lambda: {"group_confirmed": False, "note": ""})
    provenance: Dict[str, Any] = Field(default_factory=dict)
