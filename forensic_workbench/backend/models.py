"""Pydantic request and response schemas for PS-09 Forensic Workbench."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    session_name: str = Field(..., min_length=1, max_length=120)
    case_label: Optional[str] = Field(default=None, max_length=120)
    notes: Optional[str] = Field(default="", max_length=2000)


class ImportVideoRequest(BaseModel):
    session_id: str
    file_path: str
    provenance_label: Optional[str] = None
    notes: Optional[str] = ""


class GenerateSyntheticVideoRequest(BaseModel):
    session_id: str
    scenario: str = Field(default="shake_grid", pattern="^(shake_grid|interlaced_sweep|clean_static)$")
    num_frames: int = Field(default=24, ge=6, le=90)
    fps: float = Field(default=25.0, ge=1.0, le=60.0)


class FrameAnnotationRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(..., ge=0)
    note: str = Field(..., min_length=1, max_length=1000)
    author: str = Field(default="Lab Analyst", max_length=80)


class M1AnalyzeRequest(BaseModel):
    session_id: str
    evidence_id: str
    run_disposable_intake: bool = False
    max_timeline_frames: int = Field(default=120, ge=5, le=400)


class M2VerifyBundleRequest(BaseModel):
    session_id: Optional[str] = None
    bundle_path: Optional[str] = None
    evidence_id: Optional[str] = None
    raw_video_path: Optional[str] = None
    tsa_ca_file: Optional[str] = None


class M3ExecuteRequest(BaseModel):
    session_id: str
    evidence_id: str
    operation: str
    params: Dict[str, Any] = Field(default_factory=dict)
    tier: str = Field(default="evidentiary")
    start_frame: int = Field(default=0, ge=0)
    max_frames: Optional[int] = Field(default=None, ge=1, le=5000)
    seed: int = Field(default=42, ge=0)


class M3PipelineStep(BaseModel):
    node_id: str
    operation: str
    params: Dict[str, Any] = Field(default_factory=dict)
    inputs: List[str] = Field(default_factory=lambda: ["SOURCE_EVIDENCE"])
    tier: Optional[str] = None


class M3PipelineRequest(BaseModel):
    session_id: str
    evidence_id: str
    tier: str = Field(default="evidentiary")
    nodes: List[M3PipelineStep]
    start_frame: int = Field(default=0, ge=0)
    max_frames: Optional[int] = Field(default=None, ge=1, le=5000)
    seed: int = Field(default=42, ge=0)


class M4P1TransformRequest(BaseModel):
    session_id: Optional[str] = None
    evidence_id: Optional[str] = None
    frame_index: int = Field(default=0, ge=0)
    use_synthetic: bool = True
    synthetic_seed: int = Field(default=20261120, ge=0)
    tx: float = Field(default=12.0, ge=-200.0, le=200.0)
    ty: float = Field(default=-6.0, ge=-200.0, le=200.0)
    angle_deg: float = Field(default=2.5, ge=-45.0, le=45.0)
    scale_x: float = Field(default=1.0, gt=0.2, le=4.0)
    scale_y: float = Field(default=1.0, gt=0.2, le=4.0)
    resize_factor: Optional[float] = Field(default=None, gt=0.25, le=2.0)


class M4P2RegistrationRequest(BaseModel):
    session_id: Optional[str] = None
    evidence_id: Optional[str] = None
    ref_frame_index: int = Field(default=0, ge=0)
    target_frame_index: int = Field(default=1, ge=0)
    use_synthetic: bool = False
    synthetic_seed: int = Field(default=1001, ge=0)
    synthetic_kind: str = Field(default="affine")
    synthetic_noise: float = Field(default=0.0, ge=0.0, le=20.0)
    partial_overlap: bool = False
    detector: str = Field(default="sift", pattern="^(sift|orb)$")
    estimator: str = Field(default="RANSAC", pattern="^(RANSAC|USAC)$")
    ratio_threshold: float = Field(default=0.8, ge=0.3, le=0.99)
    mutual_nearest: bool = False
    reproj_threshold_px: float = Field(default=3.0, gt=0.1, le=20.0)


class M4P4ReliabilityRequest(BaseModel):
    session_id: Optional[str] = None
    evidence_id: Optional[str] = None
    ref_frame_index: int = Field(default=0, ge=0)
    target_frame_index: int = Field(default=1, ge=0)
    use_synthetic: bool = False
    synthetic_seed: int = Field(default=1001, ge=0)
    synthetic_kind: str = Field(default="affine")
    detector: str = Field(default="sift", pattern="^(sift|orb)$")
    force_wrong_estimate: bool = False


class M4P5TemporalRequest(BaseModel):
    session_id: str
    evidence_id: str
    start_frame: int = Field(default=0, ge=0)
    max_frames: int = Field(default=24, ge=3, le=90)
    osd_roi: Optional[List[int]] = None
    duplicate_tolerance: int = Field(default=0, ge=0, le=5)
    cut_mean_difference: float = Field(default=30.0, ge=5.0, le=120.0)
    gap_factor: float = Field(default=1.5, ge=1.1, le=5.0)
    moving_threshold: int = Field(default=50, ge=5, le=200)


class M4P6StabilizeRequest(BaseModel):
    session_id: str
    evidence_id: str
    start_frame: int = Field(default=0, ge=0)
    max_frames: int = Field(default=24, ge=2, le=60)
    reference_index: int = Field(default=0, ge=0)
    detector: str = Field(default="sift", pattern="^(sift|orb)$")


class FullVideoEnhancementRequest(BaseModel):
    session_id: str
    evidence_id: str
    playback_codec: str = Field(default="h264", pattern="^(h264|h265)$")
    clahe_gamma: bool = False
    infer_foreground: bool = False
    allow_high_bit_depth_downconversion: bool = False
    osd_roi: Optional[List[int]] = None
    subject_roi: Optional[List[int]] = None
    lens_calibration: Optional[Dict[str, Any]] = None
    rolling_shutter_calibration: Optional[Dict[str, Any]] = None
    interlace_mode: str = Field(default="auto", pattern="^(auto|reject)$")
    interpolated_view_filter: Optional[str] = Field(default=None, pattern="^(yadif|bwdif)$")


class M4P7InterlaceRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(default=0, ge=0)
    declared_order: str = Field(default="tff", pattern="^(tff|bff|progressive)$")


class PixelDiffRequest(BaseModel):
    image_a_url: str
    image_b_url: str
    amplify: float = Field(default=4.0, ge=1.0, le=16.0)


class ExportSnapshotRequest(BaseModel):
    session_id: str
    evidence_id: str
    source_image_url: str
    label: str = Field(default="analyst_snapshot", max_length=80)
    frame_index: Optional[int] = None


class M5AnalyzeRequest(BaseModel):
    session_id: str
    evidence_id: str
    allow_ai: bool = True


class M5PreviewRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(default=0, ge=0)
    steps: Optional[List[Dict[str, Any]]] = None
    allow_lead: bool = False
    watermark_lead: bool = True


class M5ProcessVideoRequest(BaseModel):
    session_id: str
    evidence_id: str
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    steps: Optional[List[Dict[str, Any]]] = None
    allow_lead: bool = False
    watermark_lead: bool = True


class M6PreviewRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(default=0, ge=0)
    steps: Optional[List[Dict[str, Any]]] = None
    enable_multiframe: bool = False
    allow_lead: bool = False
    watermark_lead: bool = True


class M6ProcessVideoRequest(BaseModel):
    session_id: str
    evidence_id: str
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    steps: Optional[List[Dict[str, Any]]] = None
    allow_lead: bool = False
    watermark_lead: bool = True


class M7AnalyzeRequest(BaseModel):
    session_id: str
    evidence_id: str
    model_id: str = Field(default="yolox_nano")
    tracker_type: str = Field(default="bytetrack")
    motion_method: str = Field(default="none")
    flow_method: str = Field(default="lucas_kanade")
    conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    sample_stride: int = Field(default=1, ge=1, le=30)


class M8AlprRequest(BaseModel):
    session_id: str
    evidence_id: str
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    sample_stride: int = Field(default=1, ge=1, le=30)
    restoration_mode: str = Field(default="compare_all")
    ocr_engine: str = Field(default="ppocr_v4_rec")
    manual_bbox_xyxy: Optional[List[float]] = None


class M9FaceRestoreRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(default=0, ge=0)
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    restoration_mode: str = Field(default="conservative")
    detector_id: str = Field(default="yunet_2023mar")
    enable_gfpgan: bool = False
    gfpgan_blend: float = Field(default=0.80, ge=0.0, le=1.0)
    enable_codeformer: bool = False
    codeformer_fidelity: float = Field(default=0.75, ge=0.0, le=1.0)
    enable_multiframe: bool = True
    manual_bbox_xyxy: Optional[List[float]] = None


class IntegratedWorkflowWorkbenchRequest(BaseModel):
    session_id: str
    evidence_id: str
    workflow: str = Field(default="workflow_a_restoration")
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    sample_stride: int = Field(default=1, ge=1, le=30)
    enable_m4: Optional[bool] = None
    enable_m5: Optional[bool] = None
    enable_m6: Optional[bool] = None
    enable_m7: Optional[bool] = None
    enable_m8: Optional[bool] = None
    enable_m9: Optional[bool] = None
    m4_detector: str = Field(default="sift")
    m5_allow_lead: bool = False
    m6_allow_lead: bool = False
    m6_enable_multiframe: bool = False
    m7_model_id: str = Field(default="yolox_nano")
    m7_conf_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    m8_restoration_mode: str = Field(default="conservative")
    m8_manual_roi_xyxy: Optional[List[float]] = None
    m9_restoration_mode: str = Field(default="conservative")
    m9_enable_gfpgan: bool = False
    m9_enable_codeformer: bool = False
    m9_enable_multiframe: bool = True
    m9_manual_roi_xyxy: Optional[List[float]] = None
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    watermark_lead_outputs: bool = True
    unload_after_stage: bool = False


class UnloadModelsWorkbenchRequest(BaseModel):
    target_module: Optional[str] = None


class SubmitWorkbenchJobRequest(BaseModel):
    session_id: str
    evidence_id: str
    operation: str
    params: Dict[str, Any] = Field(default_factory=dict)
    scope_mode: Optional[str] = None
    input_artifact_id: Optional[str] = None
    selected_track: Optional[str] = None
    force_reprocess: bool = False


class EvaluateConfigRequest(BaseModel):
    session_id: str
    evidence_id: str
    operation: str
    params: Dict[str, Any] = Field(default_factory=dict)
    scope_mode: Optional[str] = None
    input_artifact_id: Optional[str] = None
    selected_track: Optional[str] = None


class GoalSubmitRequest(BaseModel):
    session_id: str
    evidence_id: str
    goal: str = Field(default="unified_analysis")  # "unified_analysis" | "find_plates" | "find_faces" | "find_faces_and_plates"
    objectives: Optional[List[str]] = None
    mode: str = Field(default="automatic")
    manual_steps: Optional[List[Dict[str, Any]]] = None
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    sample_stride: int = Field(default=1, ge=1, le=30)
    roi_xyxy: Optional[List[float]] = None
    settings: Dict[str, Any] = Field(default_factory=dict)
    scope_mode: Optional[str] = None
    input_artifact_id: Optional[str] = None
    force_reprocess: bool = False


class PreprocessPreviewRequest(BaseModel):
    session_id: str
    evidence_id: str
    frame_index: int = Field(default=0, ge=0)
    mode: str = Field(default="automatic")
    steps: Optional[List[Dict[str, Any]]] = None
    allow_lead: bool = False
    watermark_lead: bool = True
    apply_detail_cleanup: bool = False
    input_artifact_id: Optional[str] = None

