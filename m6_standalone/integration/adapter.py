"""Future M1-M5 -> M6 -> M8/M12 clean integration adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from m6_standalone.core.types import (
    FrameFormatInfo,
    M6Context,
    M6PipelineRecipe,
)
from m6_standalone.models.registry import get_model_catalog
from m6_standalone.operations import OPERATION_REGISTRY
from m6_standalone.pipeline.engine import DetailRestorationPipelineEngine
from m6_standalone.video.processor import process_video_with_recipe


@dataclass
class M6FrameInput:
    frame: np.ndarray
    frame_index: int = 0
    pts_us: Optional[int] = None
    bit_depth: Optional[int] = None
    color_space: Optional[str] = None
    roi: Optional[tuple[int, int, int, int]] = None
    neighbor_frames: Optional[List[np.ndarray]] = None
    center_index: int = 0
    scene_ids: Optional[List[int]] = None
    m4_transforms: Optional[List[Optional[Dict[str, Any]]]] = None
    m4_validity_masks: Optional[List[Optional[np.ndarray]]] = None
    m4_reliability_score: Optional[float] = None
    upstream_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class M6StreamInput:
    source_path: str
    output_dir: str
    case_id: Optional[str] = None
    evidence_id: Optional[str] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    roi: Optional[tuple[int, int, int, int]] = None
    export_formats: List[str] = field(default_factory=lambda: ["h264_mp4"])
    upstream_context: Optional[Dict[int, M6Context]] = None


@dataclass
class M6ExecutionConfig:
    recipe: M6PipelineRecipe
    apply_consistency_gate: bool = True


@dataclass
class M6RestorationResult:
    output_frame: Optional[np.ndarray]
    output_width: int
    output_height: int
    scale_factor: float
    effective_tier: str
    effective_determinism: str
    effective_provenance: str
    watermark_applied: bool
    warnings: List[str]
    step_provenance: List[Dict[str, Any]]
    consistency: Optional[Dict[str, Any]] = None
    contributors: List[Dict[str, Any]] = field(default_factory=list)
    manifest: Optional[Dict[str, Any]] = None
    artifacts: List[Dict[str, Any]] = field(default_factory=list)


class M6StandaloneAdapter:
    """Clean facade allowing M4/M5 upstream and M8/M12 downstream to consume M6 cleanly."""

    def __init__(self) -> None:
        self._engine = DetailRestorationPipelineEngine()

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "M6_DETAIL_RESTORATION",
            "mode": "STANDALONE_DEVELOPMENT",
            "operations_count": len(OPERATION_REGISTRY.list_catalog()),
            "ai_models_count": len(get_model_catalog()),
            "tiers_supported": ["evidentiary", "lead"],
            "determinism_classes": ["D0", "D1", "D2"],
            "accepts_upstream": ["M1", "M2", "M4", "M5"],
            "produces_for": ["M8_REPORTING", "M12_WORKBENCH"],
        }

    def restore_frame(self, inp: M6FrameInput, cfg: M6ExecutionConfig) -> M6RestorationResult:
        fmt = None
        if inp.bit_depth is not None or inp.color_space is not None:
            fmt = FrameFormatInfo(
                bit_depth=inp.bit_depth or 8,
                color_space=(inp.color_space or "BGR"),  # type: ignore[arg-type]
                channels=1 if inp.color_space == "GRAY" else 3,
                width=inp.frame.shape[1],
                height=inp.frame.shape[0],
                dtype="uint16" if (inp.bit_depth or 8) > 8 else "uint8",
            )
        ctx = M6Context(
            frame_index=inp.frame_index,
            pts_us=inp.pts_us,
            m4_reliability_score=inp.m4_reliability_score,
            m4_transforms=inp.m4_transforms,
            m4_validity_masks=inp.m4_validity_masks,
            upstream_metadata=inp.upstream_metadata,
        )
        res = self._engine.run_frame(
            inp.frame,
            cfg.recipe,
            fmt=fmt,
            ctx=ctx,
            neighbor_frames=inp.neighbor_frames,
            center_index=inp.center_index,
            scene_ids=inp.scene_ids,
            roi=inp.roi,
            apply_consistency_gate=cfg.apply_consistency_gate,
        )
        return M6RestorationResult(
            output_frame=res["output_frame"],
            output_width=res["output_width"],
            output_height=res["output_height"],
            scale_factor=res["scale_factor"],
            effective_tier=res["effective_tier"],
            effective_determinism=res["effective_determinism"],
            effective_provenance=res["effective_provenance"],
            watermark_applied=res["watermark_applied"],
            warnings=res["warnings"],
            step_provenance=res["step_records"],
            consistency=res["consistency"],
            contributors=res["contributors"],
        )

    def restore_stream(
        self,
        inp: M6StreamInput,
        cfg: M6ExecutionConfig,
        *,
        job_id: str = "m6_adapter_stream",
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> M6RestorationResult:
        res = process_video_with_recipe(
            job_id=job_id,
            input_path=Path(inp.source_path),
            output_dir=Path(inp.output_dir),
            recipe=cfg.recipe,
            export_formats=inp.export_formats,
            start_frame=inp.start_frame,
            end_frame=inp.end_frame,
            roi=inp.roi,
            case_id=inp.case_id,
            evidence_id=inp.evidence_id,
            upstream_context=inp.upstream_context,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        man = res["manifest"]
        return M6RestorationResult(
            output_frame=None,
            output_width=res["output_width"],
            output_height=res["output_height"],
            scale_factor=res["scale_factor"],
            effective_tier=man["effective_tier"],
            effective_determinism=man["effective_determinism"],
            effective_provenance=man["effective_provenance"],
            watermark_applied=man["watermark_applied"],
            warnings=res["warnings"],
            step_provenance=man["executed_steps"],
            contributors=man["multiframe_contributors"],
            manifest=man,
            artifacts=res["artifacts"],
        )
