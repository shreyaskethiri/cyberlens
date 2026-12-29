"""Typed Standalone & Integration Facade for M8 ALPR (No Biometric / External PII Calls)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence
import uuid

import numpy as np
from pydantic import BaseModel, Field

from m8_standalone.core.types import M8AnalysisConfig, M8PlateObservation, PlateDetectionRecord
from m8_standalone.models.registry import BUILTIN_M8_MODELS
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
from m8_standalone.video.processor import M8AlprVideoRunner, analyze_frame_alpr, evaluate_plate_candidates


class VehicleLookup(Protocol):
    """Pluggable interface strictly disabled by default; requires explicit offline/authorized registry when enabled."""

    def lookup(self, normalized_plate_text: str) -> Optional[Dict[str, Any]]:
        ...


class M8RecognitionConfig(BaseModel):
    detector_id: str = "yolov9_t384_plate"
    detector_runtime: str = "onnxruntime"
    device: str = "cpu"
    detector_conf: float = 0.25
    ocr_engine: Literal["ppocr_v4_rec", "parseq_tiny", "parseq_base", "tesseract_classic"] = "ppocr_v4_rec"
    use_dual_ocr: bool = True
    secondary_ocr_engine: str = "parseq_tiny"
    include_tesseract_baseline: bool = True
    enable_rectification: bool = True
    rectification_interpolation: str = "bicubic"
    force_layout: str = "auto"
    restoration_mode: Literal["none", "conventional", "conservative", "ai_lead", "compare_all"] = "compare_all"
    enable_multiframe_fusion: bool = True
    use_m7_vehicle_proposals: bool = True
    enable_grammar: bool = True
    allowed_formats: List[str] = Field(default_factory=lambda: ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"])
    unknown_char_threshold: float = 0.45
    unknown_margin_threshold: float = 0.15
    temperature_scaling: float = 1.15
    top_n_hypotheses: int = 5
    manual_bbox_xyxy: Optional[List[float]] = None
    manual_corners_px: Optional[List[List[float]]] = None

    def to_internal(self, *, source_artifact_tier: str = "evidentiary") -> M8AnalysisConfig:
        return M8AnalysisConfig(**self.model_dump(), source_artifact_tier=source_artifact_tier)


class M8PlateInput(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    frame: Optional[np.ndarray] = None
    crop_bgr: Optional[np.ndarray] = None
    burst_frames: Optional[List[np.ndarray]] = None
    frame_index: int = 0
    pts_us: Optional[int] = None
    frame_indices: Optional[List[int]] = None
    frame_pts_us: Optional[List[Optional[int]]] = None
    bit_depth: int = 8
    source_sha256: str = ""
    source_artifact_tier: str = "evidentiary"
    m7_vehicle_track_id: Optional[str] = None
    m7_vehicle_bbox_xyxy: Optional[List[float]] = None
    m4_transform: Optional[Dict[str, Any]] = None
    m5_applied: bool = False
    m6_applied: bool = False
    m6_consistency_verdict: Optional[str] = None
    upstream_step_ids: List[str] = Field(default_factory=list)


class M8StreamInput(BaseModel):
    source_path: str
    output_dir: str
    start_frame: int = 0
    end_frame: Optional[int] = None
    sample_stride: int = 1
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    vehicle_boxes_by_frame: Optional[Dict[int, List[Dict[str, Any]]]] = None


class M8PlateResult(BaseModel):
    module: str = "M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION"
    mode: str = "STANDALONE_DEVELOPMENT"
    observations: List[M8PlateObservation] = Field(default_factory=list)
    manifest: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[Dict[str, Any]] = Field(default_factory=list)
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class M8StandaloneAdapter:
    """Authoritative facade for M11/M12/M13 workbench and direct offline ALPR consumption."""

    def __init__(self, *, vehicle_lookup: Optional[VehicleLookup] = None) -> None:
        self._runner = M8AlprVideoRunner()
        self._ocr = M8OcrEngineSuite(self._runner.detector.mgr)
        self._vehicle_lookup = vehicle_lookup

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION",
            "mode": "STANDALONE_DEVELOPMENT",
            "plate_detectors": ["yolov9_t384_plate", "yolov9_s608_plate", "plate_rtdetr", "manual_only"],
            "ocr_engines": ["ppocr_v4_rec", "parseq_tiny", "parseq_base", "tesseract_classic"],
            "models": list(BUILTIN_M8_MODELS.keys()),
            "accepts_upstream": ["M1", "M2", "M3", "M4", "M5", "M6", "M7"],
            "produces_for": ["M11_VALIDATION", "M12_REPORTING", "M13_WORKBENCH"],
            "pii_owner_lookup_enabled": self._vehicle_lookup is not None,
        }

    def recognize_plate_crop(self, plate_input: M8PlateInput, config: Optional[M8RecognitionConfig] = None) -> M8PlateResult:
        cfg = (config or M8RecognitionConfig()).to_internal(source_artifact_tier=plate_input.source_artifact_tier)
        frames = plate_input.burst_frames if plate_input.burst_frames else ([plate_input.crop_bgr] if plate_input.crop_bgr is not None else [])
        if not frames and plate_input.frame is not None:
            return self.recognize_frame(plate_input, config)
        if not frames:
            raise ValueError("M8PlateInput requires `crop_bgr`, `burst_frames`, or `frame`.")

        if plate_input.frame_indices is not None and len(plate_input.frame_indices) != len(frames):
            raise ValueError("frame_indices must align with burst_frames")
        if plate_input.frame_pts_us is not None and len(plate_input.frame_pts_us) != len(frames):
            raise ValueError("frame_pts_us must align with burst_frames")

        items = []
        for idx, cr in enumerate(frames):
            frame_index = plate_input.frame_indices[idx] if plate_input.frame_indices is not None else plate_input.frame_index + idx
            pts_us = plate_input.frame_pts_us[idx] if plate_input.frame_pts_us is not None else plate_input.pts_us
            h, w = cr.shape[:2]
            det = PlateDetectionRecord(
                plate_det_id=f"crop_{frame_index}",
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=[0.0, 0.0, float(w), float(h)],
                raw_score=1.0,
                detector_id="direct_crop",
                detector_sha256="none",
                proposal_source="direct_crop",
                # A detached crop cannot prove spatial association to an M7 box.
                associated_m7_vehicle_track_id=None,
                m7_vehicle_bbox_xyxy=None,
            )
            items.append({"frame_index": frame_index, "pts_us": pts_us, "frame_bgr": cr, "detection": det})

        obs = evaluate_plate_candidates(items, cfg, ocr_suite=self._ocr, source_sha256=plate_input.source_sha256)
        obs.provenance = {
            **obs.provenance,
            "m7_vehicle_track_id_claim_unverified": plate_input.m7_vehicle_track_id,
            "m7_vehicle_bbox_claim_unverified": plate_input.m7_vehicle_bbox_xyxy,
            "m4_transform": plate_input.m4_transform,
            "m5_applied": plate_input.m5_applied,
            "m6_applied": plate_input.m6_applied,
            "m6_consistency_verdict": plate_input.m6_consistency_verdict,
            "upstream_step_ids": list(plate_input.upstream_step_ids),
        }
        return M8PlateResult(observations=[obs])

    def recognize_frame(self, plate_input: M8PlateInput, config: Optional[M8RecognitionConfig] = None) -> M8PlateResult:
        if plate_input.frame is None:
            return self.recognize_plate_crop(plate_input, config)
        cfg = (config or M8RecognitionConfig()).to_internal(source_artifact_tier=plate_input.source_artifact_tier)
        if plate_input.m7_vehicle_track_id is not None and plate_input.m7_vehicle_bbox_xyxy is None:
            raise ValueError("M7 vehicle track ID requires a same-frame vehicle bounding box")
        supplied_m7_boxes = None
        if plate_input.m7_vehicle_bbox_xyxy is not None:
            supplied_m7_boxes = [{
                "track_id": plate_input.m7_vehicle_track_id,
                "class_name": "vehicle",
                "bbox_xyxy": plate_input.m7_vehicle_bbox_xyxy,
            }]
        res = analyze_frame_alpr(
            plate_input.frame,
            cfg,
            frame_index=plate_input.frame_index,
            pts_us=plate_input.pts_us,
            bit_depth=plate_input.bit_depth,
            source_sha256=plate_input.source_sha256,
            detector=self._runner.detector,
            ocr_suite=self._ocr,
            m7_vehicle_boxes=supplied_m7_boxes,
        )
        obs = [M8PlateObservation(**o) for o in res["observations"]]
        for ob in obs:
            ob.provenance = {
                **ob.provenance,
                "m7_vehicle_track_id": ob.associated_m7_vehicle_track_id,
                "m7_vehicle_bbox_xyxy": plate_input.m7_vehicle_bbox_xyxy if ob.associated_m7_vehicle_track_id else None,
                "m4_transform": plate_input.m4_transform,
                "m5_applied": plate_input.m5_applied,
                "m6_applied": plate_input.m6_applied,
                "m6_consistency_verdict": plate_input.m6_consistency_verdict,
                "upstream_step_ids": list(plate_input.upstream_step_ids),
            }
        return M8PlateResult(observations=obs, telemetry=res["telemetry"])

    def process_video_stream(self, stream_input: M8StreamInput, config: Optional[M8RecognitionConfig] = None) -> M8PlateResult:
        cfg = (config or M8RecognitionConfig()).to_internal()
        cfg = cfg.model_copy(update={"sample_stride": stream_input.sample_stride})
        res = self._runner.process_video(
            job_id=f"m8_int_{uuid.uuid4().hex[:10]}",
            source_path=stream_input.source_path,
            output_dir=stream_input.output_dir,
            cfg=cfg,
            start_frame=stream_input.start_frame,
            end_frame=stream_input.end_frame,
            export_formats=stream_input.export_formats,
            vehicle_boxes_by_frame=stream_input.vehicle_boxes_by_frame,
        )
        obs = [M8PlateObservation(**o) for o in res["observations"]]
        return M8PlateResult(observations=obs, manifest=res["manifest"], artifacts=res["artifacts"], telemetry=res["stage_timings_ms"])
