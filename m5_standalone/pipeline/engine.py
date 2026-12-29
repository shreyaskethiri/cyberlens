"""Ordered M5 photometric pipeline engine with taint, IR policy, ROI & replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

# Ensure both classical and AI operations are registered in OPERATION_REGISTRY
import m5_standalone.inference.runners  # noqa: F401
from m5_standalone.core.types import (
    ClippingReport,
    DeterminismClass,
    FrameContext,
    FrameFormatInfo,
    OperationalTier,
    OperationStepSpec,
    PipelineRecipe,
    ProvenanceClass,
    StepExecutionRecord,
    escalate_tier,
    max_determinism,
)
from m5_standalone.core.validation import (
    compute_clipping_report,
    infer_frame_format,
    is_ir_monochrome,
)
from m5_standalone.operations.registry import OPERATION_REGISTRY
from m5_standalone.pipeline.temporal_consistency import TemporalConsistencyController


PRESETS_PATH = Path(__file__).resolve().parent.parent / "configs" / "presets.json"


def load_builtin_presets() -> List[Dict[str, Any]]:
    if not PRESETS_PATH.is_file():
        return []
    with open(PRESETS_PATH, "r", encoding="utf-8") as f:
        return list(json.load(f))


@dataclass
class PipelineExecutionResult:
    frame: np.ndarray
    effective_tier: OperationalTier
    effective_determinism: DeterminismClass
    effective_provenance: ProvenanceClass
    step_records: List[StepExecutionRecord]
    clipping: ClippingReport
    warnings: List[str]
    is_ir_input: bool
    watermark_applied: bool
    elapsed_ms: float


def _apply_lead_watermark(frame: np.ndarray, fmt: FrameFormatInfo) -> np.ndarray:
    """Burn non-evidentiary LEAD badge ONLY when explicitly requested by recipe on LEAD outputs."""
    out = frame.copy()
    h, w = out.shape[:2]
    max_v = float((1 << fmt.bit_depth) - 1) if fmt.bit_depth <= 16 and out.dtype != np.float32 else 1.0
    label = "LEAD / AI-ASSISTED - NON-EVIDENTIARY"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.75, w / 1100.0))
    thick = 1 if w < 800 else 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    pad = 8
    x1, y1 = 10, max(10, h - th - 22)
    x2, y2 = min(w - 6, x1 + tw + pad * 2), min(h - 4, y1 + th + pad * 2)
    if out.dtype == np.uint8:
        cv2.rectangle(out, (x1, y1), (x2, y2), (18, 24, 34) if out.ndim == 3 else 24, -1)
        color = (0, 191, 255) if fmt.color_space.upper() == "BGR" and out.ndim == 3 else ((255, 191, 0) if out.ndim == 3 else 235)
        cv2.putText(out, label, (x1 + pad, y2 - pad), font, scale, color, thick, cv2.LINE_AA)
    else:
        bg_val = int(round(0.09 * max_v)) if out.dtype == np.uint16 else 0.09
        fg_val = int(round(0.92 * max_v)) if out.dtype == np.uint16 else 0.92
        cv2.rectangle(out, (x1, y1), (x2, y2), (bg_val, bg_val, bg_val) if out.ndim == 3 else bg_val, -1)
        cv2.putText(out, label, (x1 + pad, y2 - pad), font, scale, (fg_val, fg_val, fg_val) if out.ndim == 3 else fg_val, thick, cv2.LINE_AA)
    return out


class PhotometricPipelineEngine:
    """Executes ordered M5 pipelines deterministically with full forensic accounting."""

    def validate_recipe(self, recipe: PipelineRecipe, fmt: FrameFormatInfo) -> List[str]:
        notes: List[str] = []
        for idx, step in enumerate(recipe.steps):
            if not step.enabled:
                continue
            op = OPERATION_REGISTRY.get(step.operation)
            op.validate_params(step.params)
            if op.default_tier == OperationalTier.LEAD and not recipe.allow_lead_operations:
                raise ValueError(
                    f"Step {idx+1} ('{step.operation}') is a LEAD-tier neural/generative operation, "
                    f"which is blocked when allow_lead_operations=False."
                )
            if fmt.bit_depth not in op.allowed_bit_depths:
                raise ValueError(
                    f"Step '{step.operation}' does not support {fmt.bit_depth}-bit input."
                )
            if op.requires_color and fmt.channels == 1:
                if recipe.ir_policy in ("refuse_all_color", "refuse_color_recovery"):
                    raise ValueError(
                        f"Color operation '{step.operation}' refused on monochrome/1-channel input under strict IR policy."
                    )
                notes.append(f"Step '{step.operation}' skipped: input is 1-channel GRAY monochrome.")
        return notes

    def execute_frame(
        self,
        frame: np.ndarray,
        recipe: PipelineRecipe,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        temporal_window: Optional[Sequence[np.ndarray]] = None,
        temporal_center_index: int = 0,
        scene_ids: Optional[List[int]] = None,
        ctx: Optional[FrameContext] = None,
        controller: Optional[TemporalConsistencyController] = None,
    ) -> PipelineExecutionResult:
        """Execute an ordered recipe on a single frame (or center frame of temporal_window)."""
        t0 = time.perf_counter()
        info = fmt or infer_frame_format(frame)
        if fmt is not None:
            observed = infer_frame_format(frame, color_space=fmt.color_space, bit_depth=fmt.bit_depth, pixel_format=fmt.pixel_format)
            info = fmt.model_copy(update={
                "is_monochrome": fmt.is_monochrome or observed.is_monochrome,
                "is_ir_suspected": fmt.is_ir_suspected or observed.is_ir_suspected,
            })
        init_notes = self.validate_recipe(recipe, info)
        ir_input = is_ir_monochrome(frame, info)

        warnings: List[str] = list(init_notes)
        if ir_input:
            warnings.append("IR_OR_MONOCHROME_SUSPECTED: Near-neutral channels; confirm source before treating as IR.")

        scene_cut = False
        if controller is not None and ctx is not None:
            scene_cut, _, tc_begin = controller.begin_frame(ctx.frame_index, frame, info)
            if scene_cut:
                warnings.append(f"SCENE_CUT_DETECTED at frame {ctx.frame_index} (ema reset).")

        current = frame.copy()
        eff_tier = OperationalTier.EVIDENTIARY
        eff_det = DeterminismClass.D0
        eff_prov = ProvenanceClass.TRADITIONAL_ENHANCEMENT
        records: List[StepExecutionRecord] = []

        for step in recipe.steps:
            if not step.enabled:
                continue
            op = OPERATION_REGISTRY.get(step.operation)
            st0 = time.perf_counter()

            # Enforce IR monochrome refusal/skip policy for color recovery ops
            if ir_input and op.category == "color":
                if recipe.ir_policy in ("refuse_all_color", "refuse_color_recovery"):
                    raise ValueError(
                        f"Color operation '{step.operation}' refused on IR monochrome footage (ir_policy='{recipe.ir_policy}')."
                    )
                wmsg = f"SKIPPED_IR_COLOR_OP: '{step.operation}' bypassed because source is IR monochrome."
                warnings.append(wmsg)
                records.append(
                    StepExecutionRecord(
                        step_id=step.step_id,
                        operation=step.operation,
                        version=op.version,
                        tier=op.default_tier,
                        determinism_class=op.determinism_class,
                        provenance_class=op.provenance_class,
                        params=dict(step.params),
                        param_source=step.param_source,
                        roi=step.roi,
                        input_bit_depth=info.bit_depth,
                        output_bit_depth=info.bit_depth,
                        input_shape=list(current.shape),
                        output_shape=list(current.shape),
                        clipping=ClippingReport(),
                        warnings=[wmsg],
                        telemetry={"skipped": True, "reason": "ir_monochrome"},
                        runtime_ms=0.0,
                    )
                )
                continue

            # Build per-step context with optional runtime/device overrides for AI operations
            step_ctx = FrameContext(
                frame_index=ctx.frame_index if ctx else 0,
                pts=ctx.pts if ctx else None,
                pts_seconds=ctx.pts_seconds if ctx else None,
                source_sha256=ctx.source_sha256 if ctx else None,
                scene_id=ctx.scene_id if ctx else 0,
                is_scene_cut=scene_cut,
                is_ir_mode=ir_input,
                extra={
                    **(ctx.extra if ctx else {}),
                    **({"preferred_runtime": step.runtime} if step.runtime else {}),
                    **({"preferred_device": step.device} if step.device else {}),
                },
            )

            params_to_pass = dict(step.params)
            if op.default_tier == OperationalTier.LEAD:
                if step.runtime and "runtime" not in params_to_pass:
                    params_to_pass["runtime"] = step.runtime
                if step.device and "device" not in params_to_pass:
                    params_to_pass["device"] = step.device

            if op.is_temporal and temporal_window is not None and len(temporal_window) > 1:
                # Replace center frame inside temporal buffer with `current` if earlier steps already processed pixels!
                buf = list(temporal_window)
                buf[temporal_center_index] = current
                out_arr, clip_rep, step_warn, tel = op.apply_window(
                    buf,
                    temporal_center_index,
                    params_to_pass,
                    fmt=info,
                    roi=step.roi,
                    scene_ids=scene_ids,
                    ctx=step_ctx,
                )
            else:
                out_arr, clip_rep, step_warn, tel = op.apply(
                    current,
                    params_to_pass,
                    fmt=info,
                    roi=step.roi,
                    ctx=step_ctx,
                )

            eff_tier = escalate_tier(eff_tier, op.default_tier)
            eff_det = max_determinism(eff_det, op.determinism_class)
            if op.provenance_class == ProvenanceClass.NEURAL_ENHANCEMENT:
                eff_prov = ProvenanceClass.NEURAL_ENHANCEMENT

            step_ms = (time.perf_counter() - st0) * 1000.0
            warnings.extend(step_warn)
            records.append(
                StepExecutionRecord(
                    step_id=step.step_id,
                    operation=step.operation,
                    version=op.version,
                    tier=op.default_tier,
                    determinism_class=op.determinism_class,
                    provenance_class=op.provenance_class,
                    params=op.validate_params(params_to_pass),
                    param_source=step.param_source,
                    roi=step.roi,
                    model_id=tel.get("model_id"),
                    model_weights_sha256=tel.get("weights_sha256"),
                    runtime=tel.get("runtime"),
                    device=tel.get("device"),
                    input_bit_depth=info.bit_depth,
                    output_bit_depth=info.bit_depth,
                    input_shape=list(current.shape),
                    output_shape=list(out_arr.shape),
                    clipping=clip_rep,
                    warnings=list(step_warn),
                    telemetry=tel,
                    runtime_ms=round(step_ms, 2),
                )
            )
            current = out_arr

        if controller is not None and recipe.temporal_consistency_enabled:
            current, tc_warn, _ = controller.stabilize_output(frame, current, info, is_scene_cut=scene_cut)
            warnings.extend(tc_warn)

        watermark_applied = False
        if eff_tier == OperationalTier.LEAD and recipe.watermark_lead_outputs:
            current = _apply_lead_watermark(current, info)
            watermark_applied = True

        overall_clip = compute_clipping_report(frame, current, info.bit_depth)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineExecutionResult(
            frame=current,
            effective_tier=eff_tier,
            effective_determinism=eff_det,
            effective_provenance=eff_prov,
            step_records=records,
            clipping=overall_clip,
            warnings=warnings,
            is_ir_input=ir_input,
            watermark_applied=watermark_applied,
            elapsed_ms=round(total_ms, 2),
        )
