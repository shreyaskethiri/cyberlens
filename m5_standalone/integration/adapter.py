"""Future M1-M4 -> M5 -> M6 integration contracts and clean Python adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from m5_standalone.core.types import (
    ClippingReport,
    DeterminismClass,
    FrameContext,
    FrameFormatInfo,
    OperationalTier,
    OperationStepSpec,
    PipelineRecipe,
    ProvenanceClass,
)
from m5_standalone.inference.manager import get_inference_manager
from m5_standalone.models.registry import list_model_specs
from m5_standalone.operations.registry import OPERATION_REGISTRY
from m5_standalone.pipeline.engine import PhotometricPipelineEngine
from m5_standalone.pipeline.temporal_consistency import TemporalConsistencyController


@dataclass
class M5FrameInput:
    frame: np.ndarray
    frame_index: int = 0
    pts_us: Optional[int] = None
    bit_depth: Optional[int] = None
    color_space: Optional[str] = None
    source_sha256: Optional[str] = None
    roi: Optional[tuple[int, int, int, int]] = None
    upstream_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class M5StreamInput:
    source_path: str
    case_id: Optional[str] = None
    evidence_id: Optional[str] = None
    expected_source_sha256: Optional[str] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    output_dir: Optional[str] = None
    export_formats: List[str] = field(default_factory=lambda: ["h264_mp4"])


@dataclass
class M5ExecutionConfig:
    recipe: PipelineRecipe
    runtime: Optional[str] = None
    device: Optional[str] = None
    enable_temporal_consistency: bool = True
    seed: int = 42


@dataclass
class M5OperationProvenance:
    step_id: str
    operation: str
    operation_version: str
    tier: str
    determinism_class: str
    provenance_class: str
    params: Dict[str, Any]
    param_source: str
    warnings: List[str]
    telemetry: Dict[str, Any]
    elapsed_ms: float


@dataclass
class M5RestorationResult:
    output_frame: Optional[np.ndarray]
    output_video_path: Optional[str]
    effective_tier: str
    effective_determinism: str
    effective_provenance: str
    is_ir_input: bool
    watermark_applied: bool
    warnings: List[str]
    step_provenance: List[M5OperationProvenance]
    manifest: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    artifacts: List[Dict[str, Any]] = field(default_factory=list)


class M5StandaloneAdapter:
    """Self-contained facade allowing M1-M4 upstream or M6 downstream to invoke M5 cleanly."""

    def __init__(self) -> None:
        self._engine = PhotometricPipelineEngine()

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "M5_PHOTOMETRIC_RESTORATION",
            "mode": "STANDALONE_DEVELOPMENT",
            "operation_count": len(OPERATION_REGISTRY.list_catalog()),
            "operations": OPERATION_REGISTRY.list_catalog(),
            "ai_models": list_model_specs(),
            "hardware": get_inference_manager().detect_hardware(),
        }

    def enhance_frame(
        self,
        frame_input: M5FrameInput,
        config: M5ExecutionConfig,
        *,
        temporal_window: Optional[Sequence[np.ndarray]] = None,
        temporal_center_index: int = 0,
    ) -> M5RestorationResult:
        recipe = PipelineRecipe(
            recipe_id=config.recipe.recipe_id,
            name=config.recipe.name,
            steps=[
                OperationStepSpec(
                    step_id=s.step_id,
                    operation=s.operation,
                    enabled=s.enabled,
                    params=dict(s.params),
                    param_source=s.param_source,
                    operator_reason=s.operator_reason,
                    roi=s.roi or frame_input.roi,
                    runtime=s.runtime or config.runtime,
                    device=s.device or config.device,
                    seed=s.seed if s.seed is not None else config.seed,
                )
                for s in config.recipe.steps
            ],
            temporal_consistency_enabled=config.enable_temporal_consistency,
            preserve_bit_depth=config.recipe.preserve_bit_depth,
            allow_lead_operations=config.recipe.allow_lead_operations,
            watermark_lead_outputs=config.recipe.watermark_lead_outputs,
            ir_policy=config.recipe.ir_policy,
        )
        fmt = None
        if frame_input.bit_depth is not None or frame_input.color_space is not None:
            from m5_standalone.core.validation import infer_frame_format
            fmt = infer_frame_format(
                frame_input.frame,
                color_space=frame_input.color_space,
                bit_depth=frame_input.bit_depth,
            )

        ctx = FrameContext(
            frame_index=frame_input.frame_index,
            pts=frame_input.pts_us,
            source_sha256=frame_input.source_sha256,
            extra={k: v for k, v in [("preferred_runtime", config.runtime), ("preferred_device", config.device)] if v},
        )
        res = self._engine.execute_frame(
            frame_input.frame,
            recipe,
            fmt=fmt,
            temporal_window=temporal_window,
            temporal_center_index=temporal_center_index,
            ctx=ctx,
        )
        return M5RestorationResult(
            output_frame=res.frame,
            output_video_path=None,
            effective_tier=res.effective_tier.value,
            effective_determinism=res.effective_determinism.value,
            effective_provenance=res.effective_provenance.value,
            is_ir_input=res.is_ir_input,
            watermark_applied=res.watermark_applied,
            warnings=res.warnings,
            step_provenance=[
                M5OperationProvenance(
                    step_id=r.step_id,
                    operation=r.operation,
                    operation_version=r.version,
                    tier=r.tier.value,
                    determinism_class=r.determinism_class.value,
                    provenance_class=r.provenance_class.value,
                    params=r.params,
                    param_source=r.param_source.value,
                    warnings=r.warnings,
                    telemetry=r.telemetry,
                    elapsed_ms=r.runtime_ms,
                )
                for r in res.step_records
            ],
            metrics={"clipping": res.clipping.model_dump(), "elapsed_ms": res.elapsed_ms},
        )

    def enhance_video(
        self,
        stream_input: M5StreamInput,
        config: M5ExecutionConfig,
        *,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> M5RestorationResult:
        from m5_standalone.video.processor import VideoEnhancementRunner
        runner = VideoEnhancementRunner()
        return runner.process_stream_contract(stream_input, config, progress_cb=progress_cb)
