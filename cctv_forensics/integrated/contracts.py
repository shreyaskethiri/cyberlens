"""Authoritative Shared Data Contracts for Cross-Module M1-M9 Interoperability."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field

from cctv_forensics.shared.types import DeterminismClass, OperationalTier


class WorkflowId(str, Enum):
    WORKFLOW_A_RESTORATION = "workflow_a_restoration"               # M1->M2->M3->M4->M5->M6->Export
    WORKFLOW_B_OBJECT_INVESTIGATION = "workflow_b_object_investigation"  # M1->M2->M3->M7->Export
    WORKFLOW_C_RESTORED_OBJECTS = "workflow_c_restored_objects"       # M1->M2->M3->M4/M5/M6->M7
    WORKFLOW_D_PLATE_ALPR = "workflow_d_plate_alpr"                   # M1->M2->M3->(M4/M5/M6)->M7->M8
    WORKFLOW_E_FACIAL_RESTORATION = "workflow_e_facial_restoration"   # M1->M2->M3->(M4/M5/M6/M7)->M9
    WORKFLOW_F_MULTIFRAME_RECON = "workflow_f_multiframe_reconstruction"  # M1->M2->M3->M4->M5/M6->M8/M9


def escalate_tier(current: str, candidate: str) -> str:
    """Ensure LEAD provenance never silently reverts to EVIDENTIARY downstream."""
    if str(current).lower() == OperationalTier.LEAD.value or str(candidate).lower() == OperationalTier.LEAD.value:
        return OperationalTier.LEAD.value
    return OperationalTier.EVIDENTIARY.value


def project_bbox_inverse_homography(
    bbox_xyxy: Sequence[float],
    matrix_3x3: Optional[List[List[float]]],
    *,
    scale_factor: float = 1.0,
    frame_wh: Optional[Tuple[int, int]] = None,
) -> List[float]:
    """Map an observation box from restored/scaled coordinates back to original source frame pixels."""
    x1, y1, x2, y2 = [float(v) / max(1e-6, float(scale_factor)) for v in bbox_xyxy]
    if not matrix_3x3 or len(matrix_3x3) != 3:
        out = [x1, y1, x2, y2]
    else:
        H = np.asarray(matrix_3x3, dtype=np.float64)
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float64).T
        mapped = H @ corners
        w = np.where(np.abs(mapped[2]) < 1e-8, 1e-8, mapped[2])
        xs = mapped[0] / w
        ys = mapped[1] / w
        out = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    if frame_wh:
        fw, fh = int(frame_wh[0]), int(frame_wh[1])
        out = [
            max(0.0, min(float(fw), out[0])),
            max(0.0, min(float(fh), out[1])),
            max(0.0, min(float(fw), out[2])),
            max(0.0, min(float(fh), out[3])),
        ]
    return [round(v, 2) for v in out]


class SharedEvidenceRef(BaseModel):
    case_id: str
    evidence_id: str
    source_path: str
    working_copy_path: str
    source_sha256: str
    working_sha256: str
    codec: str
    pix_fmt: str
    bit_depth: int = 8
    color_space: str = "BGR"
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float = 0.0
    timestamps_source: str = "container_pts"
    custody_verdict: str = "UNVERIFIED"
    is_local_simulation: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SharedFrameRef(BaseModel):
    evidence_id: str
    source_frame_index: int
    pts_us: Optional[int] = None
    raw_frame_sha256: str
    width: int
    height: int
    bit_depth: int = 8
    color_space: str = "BGR"


class SharedTransformRef(BaseModel):
    frame_index: int
    source_frame_index: int
    reference_frame_index: int
    scene_id: int = 0
    matrix_3x3: Optional[List[List[float]]] = None
    inverse_matrix_3x3: Optional[List[List[float]]] = None
    dx: float = 0.0
    dy: float = 0.0
    action: str = "IDENTITY"
    eligible_for_fusion: bool = True
    validity_coverage: float = 1.0


class SharedROIRef(BaseModel):
    roi_id: str
    source_frame_index: int
    pts_us: Optional[int] = None
    bbox_xyxy: List[float]
    source_bbox_xyxy: List[float]
    coordinate_space: str = "original_source_pixels"
    proposal_source: str = "operator_manual"
    class_name: Optional[str] = None
    track_id: Optional[str] = None
    confidence: float = 1.0


class SharedDerivedArtifactRef(BaseModel):
    artifact_id: str
    role: str
    module: str
    stage: str
    storage_path: str
    sha256: str
    format_kind: str = "application/octet-stream"
    tier: str = OperationalTier.EVIDENTIARY.value
    determinism_class: str = DeterminismClass.D0.value
    provenance_class: str = "integrated_pipeline"
    parent_sha256: Optional[str] = None
    model_id: Optional[str] = None
    model_sha256: Optional[str] = None
    watermarked: bool = False
    warnings: List[str] = Field(default_factory=list)


class IntegratedWorkflowConfig(BaseModel):
    workflow: WorkflowId = WorkflowId.WORKFLOW_A_RESTORATION
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    sample_stride: int = Field(default=1, ge=1, le=30)

    # Selective stage enables (M4-M6)
    enable_m4: bool = False
    m4_detector: str = "sift"  # sift | orb
    m4_stabilize_static: bool = True

    enable_m5: bool = False
    m5_preset_or_ops: List[Dict[str, Any]] = Field(
        default_factory=lambda: [
            {"operation": "gamma", "params": {"gamma": 1.35}},
            {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}},
        ]
    )
    m5_allow_lead: bool = False

    enable_m6: bool = False
    m6_ops: List[Dict[str, Any]] = Field(
        default_factory=lambda: [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}]
    )
    m6_enable_multiframe: bool = False
    m6_allow_lead: bool = False
    m6_roi_xywh: Optional[Tuple[int, int, int, int]] = None

    # M7 config
    enable_m7: bool = False
    m7_model_id: str = "yolox_nano"
    m7_conf_threshold: float = 0.25
    m7_target_group: str = "vehicles_and_people"
    m7_tracker_type: str = "bytetrack"
    m7_compare_original_vs_restored: bool = True

    # M8 config
    enable_m8: bool = False
    m8_detector_id: Literal["yolov9_t384_plate", "yolov9_s608_plate", "plate_rtdetr", "manual_only"] = "yolov9_t384_plate"
    m8_manual_roi_xyxy: Optional[List[float]] = None
    m8_restoration_mode: str = "conservative"  # conservative | ai_lead | compare_all
    m8_ocr_engine: str = "ppocr_v4_rec"
    m8_enable_multiframe: bool = True

    # M9 config
    enable_m9: bool = False
    m9_manual_roi_xyxy: Optional[List[float]] = None
    m9_restoration_mode: str = "conservative"  # conservative | general_neural | ai_lead | compare_all
    m9_detector_id: str = "yunet_2023mar"
    m9_enable_gfpgan: bool = False
    m9_gfpgan_blend: float = 0.80
    m9_enable_codeformer: bool = False
    m9_codeformer_weights: List[float] = Field(default_factory=lambda: [0.75, 1.0])
    m9_enable_multiframe: bool = True

    # Global controls
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    watermark_lead_outputs: bool = True
    device: str = "cpu"
    runtime: str = "onnxruntime"
    unload_after_stage: bool = False


class IntegratedWorkflowResult(BaseModel):
    run_id: str
    workflow: str
    status: str
    evidence: SharedEvidenceRef
    effective_tier: str
    effective_determinism: str
    biometric_identity_enabled: bool = False
    frames_processed: int = 0
    source_unmodified: bool = True
    stages_executed: List[str] = Field(default_factory=list)
    transforms: List[SharedTransformRef] = Field(default_factory=list)
    m5_summary: Optional[Dict[str, Any]] = None
    m6_summary: Optional[Dict[str, Any]] = None
    m7_summary: Optional[Dict[str, Any]] = None
    m8_results: List[Dict[str, Any]] = Field(default_factory=list)
    m9_results: List[Dict[str, Any]] = Field(default_factory=list)
    artifacts: List[SharedDerivedArtifactRef] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    timings_ms: Dict[str, float] = Field(default_factory=dict)
    peak_rss_mb: float = 0.0
    manifest_path: Optional[str] = None
