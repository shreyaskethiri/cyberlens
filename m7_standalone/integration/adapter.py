"""Typed Standalone & Future Main-Platform Integration Adapter for M7."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

import numpy as np
from pydantic import BaseModel, Field

from m7_standalone.core.types import (
    CountingLineConfig,
    DetectionRecord,
    FlowVectorRecord,
    M7AnalysisConfig,
    MotionRegionRecord,
    RegionConfig,
    RegionEventRecord,
    TrackRecord,
)
from m7_standalone.detection.comparator import compare_original_vs_enhanced
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.models.registry import BUILTIN_M7_MODELS
from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer
from m7_standalone.video.processor import M7VideoRunner


class M7DetectionConfig(BaseModel):
    model_id: str = "yolox_nano"
    runtime: str = "onnxruntime"
    device: str = "cpu"
    conf_threshold: float = 0.30
    nms_iou_threshold: float = 0.45
    input_size: int = 640
    enable_detection: bool = True
    enable_segmentation: bool = False
    seg_model_id: str = "rtmdet_ins_tiny"
    enable_tiling: bool = False
    tile_size: int = 640
    tile_overlap: int = 128
    multi_scale: bool = False
    target_group: str = "vehicles_and_people"
    custom_classes: List[str] = Field(default_factory=list)
    tracker_type: str = "bytetrack"
    motion_method: str = "none"
    flow_method: str = "lucas_kanade"
    sample_stride: int = 1
    top_k_best_frames: int = 10
    regions: List[RegionConfig] = Field(default_factory=list)
    counting_lines: List[CountingLineConfig] = Field(default_factory=list)

    def to_internal(self, *, source_artifact_tier: str = "evidentiary") -> M7AnalysisConfig:
        return M7AnalysisConfig(
            **self.model_dump(),
            source_artifact_tier=source_artifact_tier,
        )


class M7FrameInput(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    frame: np.ndarray
    frame_index: int = 0
    pts_us: Optional[int] = None
    bit_depth: int = 8
    color_space: Optional[str] = "BGR"
    rois: Optional[List[RegionConfig]] = None
    source_artifact_tier: str = "evidentiary"
    m4_stabilization_transform: Optional[Dict[str, Any]] = None
    source_sha256: Optional[str] = None


class M7StreamInput(BaseModel):
    source_path: str
    output_dir: str
    case_id: Optional[str] = None
    evidence_id: Optional[str] = None
    expected_source_sha256: Optional[str] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    sample_stride: int = 1
    comparison_source_path: Optional[str] = None
    m4_transforms_by_frame: Optional[Dict[int, Dict[str, Any]]] = None
    source_artifact_tier: str = "evidentiary"
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])


class M7AnalysisResult(BaseModel):
    module: str = "M7_OBJECT_DETECTION_AND_TRACKING"
    mode: str = "STANDALONE_DEVELOPMENT"
    job_id: Optional[str] = None
    detections: List[DetectionRecord] = Field(default_factory=list)
    tracks: List[TrackRecord] = Field(default_factory=list)
    motion_regions: List[MotionRegionRecord] = Field(default_factory=list)
    flow_vectors: List[FlowVectorRecord] = Field(default_factory=list)
    events: List[RegionEventRecord] = Field(default_factory=list)
    manifest: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[Dict[str, Any]] = Field(default_factory=list)
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class M7StandaloneAdapter:
    """Clean integration facade consumable by M6, M8 ALPR, M9, M10, M11, M12, and M13."""

    def __init__(self) -> None:
        self._detector = M7ObjectDetector()
        self._runner = M7VideoRunner()

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "M7_OBJECT_DETECTION_AND_TRACKING",
            "mode": "STANDALONE_DEVELOPMENT",
            "models": list(BUILTIN_M7_MODELS.keys()),
            "trackers": ["none", "bytetrack", "botsort"],
            "motion_detectors": ["none", "frame_diff", "mog2", "knn"],
            "optical_flow_methods": ["none", "lucas_kanade", "farneback"],
            "accepts_upstream": ["M1", "M2", "M3", "M4", "M5", "M6"],
            "produces_for": ["M6_DETAIL_RESTORATION", "M8_ALPR", "M9_FACE", "M10_REID", "M11_VALIDATION", "M12_REPORTING"],
        }

    def analyze_frame(self, frame_input: M7FrameInput, config: Optional[M7DetectionConfig] = None) -> M7AnalysisResult:
        cfg_pub = config or M7DetectionConfig()
        cfg = cfg_pub.to_internal(source_artifact_tier=frame_input.source_artifact_tier)
        if frame_input.rois:
            cfg = cfg.model_copy(update={"regions": frame_input.rois})

        dets, det_tel = self._detector.detect_frame(
            frame_input.frame,
            cfg,
            frame_index=frame_input.frame_index,
            pts_us=frame_input.pts_us,
            bit_depth=frame_input.bit_depth,
        )
        motion_regions: List[MotionRegionRecord] = []
        flow_vectors: List[FlowVectorRecord] = []
        if cfg.motion_method != "none" or cfg.flow_method != "none":
            from m7_standalone.core.validation import ensure_bgr_uint8_for_inference

            bgr8, _ = ensure_bgr_uint8_for_inference(frame_input.frame, bit_depth=frame_input.bit_depth)
            mf = MotionAndFlowAnalyzer(motion_method=cfg.motion_method, flow_method=cfg.flow_method)
            mf_res = mf.process_frame(
                bgr8,
                frame_input.frame_index,
                frame_input.pts_us,
                regions=cfg.regions,
                m4_transform=frame_input.m4_stabilization_transform,
            )
            motion_regions = mf_res["motion_regions"]  # type: ignore[assignment]
            flow_vectors = mf_res["flow_vectors"]  # type: ignore[assignment]

        return M7AnalysisResult(
            detections=dets,
            motion_regions=motion_regions,
            flow_vectors=flow_vectors,
            telemetry={"detection": det_tel, "source_sha256": frame_input.source_sha256},
        )

    def compare_frames(
        self,
        original_frame: np.ndarray,
        enhanced_frame: np.ndarray,
        config: Optional[M7DetectionConfig] = None,
        *,
        frame_index: int = 0,
        enhanced_is_lead: bool = True,
    ) -> Dict[str, Any]:
        cfg = (config or M7DetectionConfig()).to_internal(source_artifact_tier="evidentiary")
        return compare_original_vs_enhanced(
            original_frame,
            enhanced_frame,
            cfg,
            detector=self._detector,
            frame_index=frame_index,
            enhanced_is_lead=enhanced_is_lead,
        )

    def process_video_stream(
        self,
        stream_input: M7StreamInput,
        config: Optional[M7DetectionConfig] = None,
    ) -> M7AnalysisResult:
        cfg_pub = (config or M7DetectionConfig()).model_copy(update={"sample_stride": stream_input.sample_stride})
        cfg = cfg_pub.to_internal(source_artifact_tier=stream_input.source_artifact_tier)
        job_id = f"m7_int_{uuid.uuid4().hex[:10]}"
        res = self._runner.process_video(
            job_id=job_id,
            source_path=stream_input.source_path,
            output_dir=stream_input.output_dir,
            cfg=cfg,
            start_frame=stream_input.start_frame,
            end_frame=stream_input.end_frame,
            export_formats=stream_input.export_formats,
            m4_transforms_by_frame=stream_input.m4_transforms_by_frame,
        )
        tracks = [TrackRecord(**t) for t in res.get("tracks", [])]
        events = [RegionEventRecord(**e) for e in res.get("events", {}).get("events", [])]
        all_dets: List[DetectionRecord] = []
        for fsum in res.get("per_frame_summary", {}).values():
            for d in fsum.get("detections", []):
                all_dets.append(DetectionRecord(**d))
        return M7AnalysisResult(
            job_id=job_id,
            detections=all_dets,
            tracks=tracks,
            events=events,
            manifest=res.get("manifest", {}),
            artifacts=res.get("artifacts", []),
            telemetry={"summary": res.get("summary", {}), "stage_timings_ms": res.get("stage_timings_ms", {})},
        )
