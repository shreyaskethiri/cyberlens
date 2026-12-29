"""Typed Standalone & Future Main-Platform Integration Adapter for M9 (Zero Biometrics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import uuid

import numpy as np
from pydantic import BaseModel, Field

from m9_standalone.core.types import M9AnalysisConfig, M9FaceObservation
from m9_standalone.models.registry import EXCLUDED_CAPABILITIES_POLICY, M9_MODEL_REGISTRY
from m9_standalone.video.processor import (
    process_single_frame_region,
    process_video_face_pipeline,
)


class M9RestorationConfig(BaseModel):
    restoration_mode: str = "conservative"  # conservative | general_neural | ai_lead | compare_all
    detector_id: str = "yunet_2023mar"
    detector_runtime: str = "onnxruntime"
    detector_conf: float = 0.45
    enable_alignment: bool = True
    crop_margin_ratio: float = 0.25
    interpolation: str = "bicubic"
    photometric_ops: List[str] = Field(default_factory=lambda: ["clahe", "nlm_denoise"])
    detail_ops: List[str] = Field(default_factory=lambda: ["edge_aware_sharpen"])
    enable_neural_general: bool = False
    neural_general_op: str = "ai_deblur_opencv_nafnet"
    enable_gfpgan: bool = False
    gfpgan_blend: float = 0.80
    enable_codeformer: bool = False
    codeformer_fidelity_weights: List[float] = Field(default_factory=lambda: [0.5, 0.75, 1.0])
    fidelity_weight: float = 0.75
    enable_multiframe_fusion: bool = False
    multiframe_method: str = "robust_weighted"
    enable_temporal_smoothing: bool = False
    enable_m7_person_zoom: bool = False
    prefer_m7_person_rois: bool = False
    watermark_lead_exports: bool = True
    runtime: str = "onnxruntime"
    device: str = "cpu"

    def to_internal(self, *, manual_box_xyxy: Optional[List[float]] = None, source_artifact_tier: str = "evidentiary") -> M9AnalysisConfig:
        weights = sorted(set(list(self.codeformer_fidelity_weights) + [self.fidelity_weight]))
        return M9AnalysisConfig(
            restoration_mode=self.restoration_mode,
            detector_id=self.detector_id,
            detector_runtime=self.detector_runtime,
            detector_conf=self.detector_conf,
            manual_bbox_xyxy=manual_box_xyxy,
            enable_alignment=self.enable_alignment,
            crop_margin_ratio=self.crop_margin_ratio,
            alignment_interpolation=self.interpolation,
            photometric_ops=self.photometric_ops,
            detail_ops=self.detail_ops,
            enable_neural_general=self.enable_neural_general or self.restoration_mode in ("general_neural", "compare_all"),
            neural_general_op=self.neural_general_op,
            enable_gfpgan=self.enable_gfpgan or self.restoration_mode in ("ai_lead", "generative_lead", "lead_neural", "compare_all"),
            gfpgan_blend=self.gfpgan_blend,
            enable_codeformer=self.enable_codeformer or self.restoration_mode in ("ai_lead", "generative_lead", "lead_neural", "compare_all"),
            codeformer_fidelity_weights=weights,
            default_codeformer_fidelity=self.fidelity_weight,
            enable_multiframe_fusion=self.enable_multiframe_fusion,
            multiframe_method=self.multiframe_method,
            enable_temporal_smoothing=self.enable_temporal_smoothing,
            enable_m7_person_zoom=self.enable_m7_person_zoom,
            prefer_m7_person_rois=self.prefer_m7_person_rois,
            watermark_lead_exports=self.watermark_lead_exports,
            device=self.device,
            source_artifact_tier=source_artifact_tier,
        )


class M9FaceInput(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    frame: Optional[np.ndarray] = None
    crop_bgr: Optional[np.ndarray] = None
    burst_frames: Optional[List[np.ndarray]] = None
    frame_index: int = 0
    pts_us: Optional[int] = None
    bit_depth: int = 8
    color_space: Optional[str] = "BGR"
    manual_bbox_xyxy: Optional[List[float]] = None
    roi_xyxy: Optional[List[float]] = None
    m4_transforms: Optional[List[Dict[str, Any]]] = None
    m7_person_track_id: Optional[str] = None
    m7_person_boxes: Optional[List[List[float]]] = None
    source_sha256: str = ""
    source_artifact_tier: str = "evidentiary"


class M9StreamInput(BaseModel):
    source_path: str
    output_dir: str
    start_frame: int = 0
    end_frame: Optional[int] = None
    sample_stride: int = 1
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    manual_bbox_xyxy: Optional[List[float]] = None
    m7_person_boxes_by_frame: Optional[Dict[int, List[List[float]]]] = None
    source_artifact_tier: str = "evidentiary"


class M9FaceResult(BaseModel):
    module: str = "M9_FACIAL_REGION_ENHANCEMENT_AND_RESTORATION"
    mode: str = "STANDALONE_DEVELOPMENT"
    biometric_identity_enabled: bool = False
    job_id: Optional[str] = None
    observations: List[M9FaceObservation] = Field(default_factory=list)
    manifest: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[Dict[str, Any]] = Field(default_factory=list)


class M9StandaloneAdapter:
    """Typed integration facade consumable by M11 Validation, M12 Reporting, and M13 Workbench."""

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "M9_FACIAL_REGION_ENHANCEMENT_AND_RESTORATION",
            "mode": "STANDALONE_DEVELOPMENT",
            "detectors": ["yunet_2023mar", "scrfd_500m_bn", "manual_only"],
            "neural_restorers": ["gfpgan_v1_4", "codeformer_v0_1"],
            "models": list(M9_MODEL_REGISTRY.keys()),
            "biometric_identity_enabled": False,
            "excluded_capabilities": dict(EXCLUDED_CAPABILITIES_POLICY),
            "accepts_upstream": ["M1", "M2", "M3", "M4", "M5", "M6", "M7"],
            "produces_for": ["M11_VALIDATION", "M12_REPORTING", "M13_WORKBENCH"],
        }

    def enhance_face(self, face_input: M9FaceInput, config: Optional[M9RestorationConfig] = None) -> M9FaceResult:
        cfg_pub = config or M9RestorationConfig()
        cfg = cfg_pub.to_internal(
            manual_box_xyxy=face_input.manual_bbox_xyxy,
            source_artifact_tier=face_input.source_artifact_tier,
        )
        if face_input.roi_xyxy is not None:
            cfg = cfg.model_copy(update={"roi_box_xyxy": face_input.roi_xyxy, "enable_roi_filter": True})

        if face_input.frame is not None:
            target = face_input.frame
        elif face_input.crop_bgr is not None:
            target = face_input.crop_bgr
            if cfg.manual_bbox_xyxy is None and cfg.detector_id == "manual_only":
                h, w = target.shape[:2]
                cfg = cfg.model_copy(update={"manual_bbox_xyxy": [0.0, 0.0, float(w), float(h)]})
        else:
            raise ValueError("M9FaceInput requires either 'frame' or 'crop_bgr'.")

        observations, _ = process_single_frame_region(
            target,
            cfg,
            frame_index=face_input.frame_index,
            pts_us=face_input.pts_us,
            source_sha256=face_input.source_sha256,
            m7_person_boxes=face_input.m7_person_boxes,
        )
        return M9FaceResult(observations=observations)

    def unload_models(self, model_id: Optional[str] = None) -> List[str]:
        from m9_standalone.inference.manager import get_inference_manager

        return get_inference_manager().unload(model_id=model_id)

    def restore_stream(
        self,
        stream_input: M9StreamInput,
        config: Optional[M9RestorationConfig] = None,
        *,
        job_id: Optional[str] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> M9FaceResult:
        cfg = (config or M9RestorationConfig()).to_internal(
            manual_box_xyxy=stream_input.manual_bbox_xyxy,
            source_artifact_tier=stream_input.source_artifact_tier,
        )
        cfg = cfg.model_copy(
            update={
                "start_frame": stream_input.start_frame,
                "end_frame": stream_input.end_frame,
                "sample_stride": stream_input.sample_stride,
            }
        )
        jid = job_id or f"m9_adapter_{uuid.uuid4().hex[:8]}"
        res = process_video_face_pipeline(
            job_id=jid,
            input_path=Path(stream_input.source_path),
            output_dir=Path(stream_input.output_dir),
            config=cfg,
            export_formats=stream_input.export_formats,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            m7_person_boxes_by_frame=stream_input.m7_person_boxes_by_frame,
        )
        return M9FaceResult(
            job_id=jid,
            observations=[M9FaceObservation(**o) for o in res["observations"]],
            manifest=res["manifest"],
            artifacts=res["artifacts"],
        )
