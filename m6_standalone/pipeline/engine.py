"""Core M6 Detail Restoration Pipeline Engine.

Handles:
- Sequential ordered execution across Classical Sharpening, Deconvolution, Compression Cleanup,
  Single-Image SR, Multi-Frame Fusion/MAP-SR, AI Deblur, AI CAR, AI SR, and BasicVSR++
- Tier escalation (`evidentiary` -> `lead`), determinism tagging (D0/D1/D2), provenance classification
- Dynamic scale tracking (`1x -> 2x/3x/4x`), ROI scaling vs 1x canvas stitching
- LEAD non-evidentiary corner badge watermark (when configured)
- Optional forward observation consistency gate (`CONSISTENT` / `INCONSISTENT` / `POSSIBLE_HALLUCINATION`)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m6_standalone.core.types import (
    BlurKernelSpec,
    DeterminismClass,
    FrameFormatInfo,
    M6Context,
    M6PipelineRecipe,
    OperationalTier,
    ProvenanceClass,
    escalate_tier,
    max_determinism,
)
from m6_standalone.core.color import extract_roi, stitch_roi
from m6_standalone.core.validation import infer_frame_format, is_ir_monochrome
from m6_standalone.metrics.consistency import evaluate_restoration_consistency
from m6_standalone.operations import OPERATION_REGISTRY


def apply_lead_watermark(frame: np.ndarray, fmt: FrameFormatInfo) -> np.ndarray:
    """Stamp explicit `LEAD - NON-EVIDENTIARY` banner onto LEAD visual derivatives."""
    out = frame.copy()
    h, w = out.shape[:2]
    if h < 48 or w < 160:
        return out
    is_u16 = out.dtype == np.uint16
    maxv = float(fmt.max_value)
    if is_u16:
        arr8 = np.clip(np.round(out.astype(np.float32) * (255.0 / maxv)), 0, 255).astype(np.uint8)
    else:
        arr8 = out

    label = "LEAD ONLY - NOT PRIMARY EVIDENCE (M6)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.85, w / 900.0))
    thick = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
    pad = 8
    x1, y1 = 10, max(4, h - th - baseline - pad * 2)
    x2, y2 = min(w - 6, x1 + tw + pad * 2), min(h - 4, h - 4)

    overlay = arr8.copy()
    bg_color = (20, 20, 140) if arr8.ndim == 3 else 40
    txt_color = (255, 240, 180) if arr8.ndim == 3 else 255
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv2.addWeighted(overlay, 0.72, arr8, 0.28, 0.0, arr8)
    cv2.putText(arr8, label, (x1 + pad, y2 - pad), font, scale, txt_color, thick, cv2.LINE_AA)

    if is_u16:
        return np.clip(np.round(arr8.astype(np.float32) * (maxv / 255.0)), 0, maxv).astype(np.uint16)
    return arr8


class DetailRestorationPipelineEngine:
    """Ordered pipeline executor with provenance, scale, and consistency tracking."""

    def __init__(self) -> None:
        self.registry = OPERATION_REGISTRY

    def inspect_recipe(self, recipe: M6PipelineRecipe) -> Dict[str, Any]:
        eff_tier = OperationalTier.EVIDENTIARY
        eff_det = DeterminismClass.D0
        eff_prov = ProvenanceClass.TRADITIONAL_RESTORATION
        total_scale = 1.0
        has_temporal = False
        enabled_steps = [s for s in recipe.steps if s.enabled]

        for s in enabled_steps:
            op = self.registry.get(s.operation)
            eff_tier = escalate_tier(eff_tier, op.default_tier)
            eff_det = max_determinism(eff_det, op.determinism_class)
            if op.provenance_class == ProvenanceClass.GENERATIVE_SR_LEAD:
                eff_prov = ProvenanceClass.GENERATIVE_SR_LEAD
            elif op.provenance_class == ProvenanceClass.NEURAL_RESTORATION and eff_prov != ProvenanceClass.GENERATIVE_SR_LEAD:
                eff_prov = ProvenanceClass.NEURAL_RESTORATION
            elif op.provenance_class == ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION and eff_prov == ProvenanceClass.TRADITIONAL_RESTORATION:
                eff_prov = ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION
            if op.is_temporal:
                has_temporal = True
            if op.is_super_resolution:
                sc = float(s.params.get("target_scale") or s.params.get("scale_factor") or 2.0)
                if op.name == "ai_sr_realesrgan_x2plus" and "target_scale" not in s.params:
                    sc = 2.0
                elif op.name.startswith("ai_sr_") and "x4" in op.name and "target_scale" not in s.params:
                    sc = 4.0
                elif op.name == "ai_vsr_basicvsr_plusplus" and "target_scale" not in s.params:
                    sc = 2.0
                total_scale *= sc

        return {
            "enabled_steps": len(enabled_steps),
            "effective_tier": eff_tier.value,
            "effective_determinism": eff_det.value,
            "effective_provenance": eff_prov.value,
            "expected_scale_factor": round(total_scale, 3),
            "requires_temporal_window": has_temporal,
        }

    def run_frame(
        self,
        frame: np.ndarray,
        recipe: M6PipelineRecipe,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        ctx: Optional[M6Context] = None,
        neighbor_frames: Optional[List[np.ndarray]] = None,
        center_index: int = 0,
        scene_ids: Optional[List[int]] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        blur_kernel_hint: Optional[BlurKernelSpec] = None,
        apply_consistency_gate: bool = True,
        apply_watermark_if_lead: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Execute M6 recipe on single frame (or window when temporal ops present)."""
        t_start = time.perf_counter()
        info = fmt or infer_frame_format(frame)
        ir_mono = is_ir_monochrome(frame, info)
        run_ctx = (ctx.model_copy(update={"is_ir_monochrome": ir_mono}) if ctx is not None else M6Context(is_ir_monochrome=ir_mono))

        # Validate ordered constraints cleanly before executing heavy AI steps
        enabled = [s for s in recipe.steps if s.enabled]
        if not enabled:
            raise ValueError("M6 pipeline recipe has no enabled steps.")

        # If ROI requested, crop BEFORE executing multi-step chain so scales/coordinates stay clean and fast
        work_roi = None
        if roi is not None:
            work_frame, work_roi = extract_roi(frame, roi)
            work_fmt = info.model_copy(update={"width": work_frame.shape[1], "height": work_frame.shape[0]})
            work_neighbors = [extract_roi(nf, roi)[0] for nf in neighbor_frames] if neighbor_frames is not None else None
        else:
            work_frame = frame
            work_fmt = info
            work_neighbors = neighbor_frames

        orig_work_obs = work_frame.copy()
        cur = work_frame
        cur_fmt = work_fmt
        cur_neighbors = work_neighbors

        eff_tier = OperationalTier.EVIDENTIARY
        eff_det = DeterminismClass.D0
        eff_prov = ProvenanceClass.TRADITIONAL_RESTORATION
        total_scale = 1.0
        warnings: List[str] = []
        step_records: List[Dict[str, Any]] = []
        blur_used: Optional[BlurKernelSpec] = blur_kernel_hint
        ai_models_used: List[Dict[str, Any]] = []
        contributors_latest: List[Dict[str, Any]] = []
        mf_maps: Optional[Dict[str, Any]] = None

        for step in enabled:
            st0 = time.perf_counter()
            op = self.registry.get(step.operation)
            step_params = dict(step.params or {})
            if step.runtime and "runtime" not in step_params and "runtime" in op.param_schema:
                step_params["runtime"] = step.runtime
            if step.device and "device" not in step_params and "device" in op.param_schema:
                step_params["device"] = step.device
            if step.tile_size is not None and "tile_size" not in step_params and "tile_size" in op.param_schema:
                step_params["tile_size"] = step.tile_size

            # Track blur kernel from deconvolution steps cleanly
            if op.name in ("wiener_deblur", "richardson_lucy_deblur", "defocus_deblur", "motion_deblur"):
                blur_used = BlurKernelSpec(
                    blur_type=str(step_params.get("blur_type", "defocus" if op.name == "defocus_deblur" else ("motion" if op.name == "motion_deblur" else "gaussian"))),
                    sigma=float(step_params.get("sigma", 1.5)),
                    defocus_radius=float(step_params.get("defocus_radius", 3.0)),
                    motion_length=float(step_params.get("motion_length", 11.0)),
                    motion_angle_deg=float(step_params.get("motion_angle_deg", 0.0)),
                    param_source=step.param_source,
                )

            if op.is_temporal and cur_neighbors is not None and len(cur_neighbors) >= 1:
                frames_in = list(cur_neighbors)
                # Ensure center frame reflects any prior compression cleanup already applied on `cur`!
                c_pos = max(0, min(len(frames_in) - 1, int(center_index)))
                if len(step_records) > 0 and frames_in[c_pos].shape == cur.shape:
                    frames_in[c_pos] = cur
                out_step, w_list, tel = op.apply_window(
                    frames_in, c_pos, step_params, fmt=cur_fmt, roi=None, scene_ids=scene_ids, ctx=run_ctx
                )
            else:
                out_step, w_list, tel = op.apply(cur, step_params, fmt=cur_fmt, roi=None, ctx=run_ctx)

            step_scale = round(out_step.shape[1] / max(1, cur.shape[1]), 3)
            total_scale *= step_scale
            cur = out_step
            cur_fmt = cur_fmt.model_copy(update={"width": cur.shape[1], "height": cur.shape[0]})

            eff_tier = escalate_tier(eff_tier, op.default_tier)
            eff_det = max_determinism(eff_det, op.determinism_class)
            if op.provenance_class == ProvenanceClass.GENERATIVE_SR_LEAD:
                eff_prov = ProvenanceClass.GENERATIVE_SR_LEAD
            elif op.provenance_class == ProvenanceClass.NEURAL_RESTORATION and eff_prov != ProvenanceClass.GENERATIVE_SR_LEAD:
                eff_prov = ProvenanceClass.NEURAL_RESTORATION
            elif op.provenance_class == ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION and eff_prov == ProvenanceClass.TRADITIONAL_RESTORATION:
                eff_prov = ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION

            if op.category.startswith("ai_"):
                ai_models_used.append({
                    "model_id": tel.get("model_id", op.name),
                    "runtime": tel.get("runtime_used"),
                    "device": tel.get("device_used"),
                    "elapsed_ms": tel.get("elapsed_ms"),
                    "native_scale": tel.get("native_scale", 1),
                    "output_scale": tel.get("output_scale", step_scale),
                    "sha256": tel.get("weights_sha256"),
                })
            if "contributors" in tel:
                contributors_latest = list(tel["contributors"])
            if "summary" in tel or "support_mean" in tel or "bootstrap_mean_std" in tel:
                mf_maps = {k: tel.get(k) for k in ("verdict", "support_mean", "bootstrap_mean_std", "residual_mean", "summary") if k in tel}

            warnings.extend(w_list)
            step_records.append({
                "step_id": step.step_id,
                "operation": op.name,
                "display_name": op.display_name,
                "category": op.category,
                "tier": op.default_tier.value,
                "determinism_class": op.determinism_class.value,
                "provenance_class": op.provenance_class.value,
                "params": step_params,
                "param_source": step.param_source.value,
                "step_scale": step_scale,
                "elapsed_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                "warnings": w_list,
                "telemetry": {k: v for k, v in tel.items() if k != "contributors"},
            })

        # Forward observation consistency gate on restored crop / full frame
        consistency: Optional[Dict[str, Any]] = None
        if apply_consistency_gate:
            consistency = evaluate_restoration_consistency(
                orig_work_obs,
                cur,
                fmt_obs=work_fmt,
                scale_factor=total_scale,
                blur_kernel=blur_used,
                effective_tier=eff_tier,
            )
            warnings.extend(consistency.get("warnings", []))

        # For 1x ROI previews, stitch back into full canvas for 1:1 synchronized viewer wipe;
        # For SR ROI (>1x), return the crisp scaled crop cleanly alongside coordinates!
        roi_stitched = False
        if work_roi is not None and abs(total_scale - 1.0) < 0.05:
            final_frame = stitch_roi(frame, cur, work_roi)
            roi_stitched = True
        else:
            final_frame = cur

        should_wm = bool(recipe.watermark_lead_outputs if apply_watermark_if_lead is None else apply_watermark_if_lead)
        wm_applied = False
        if eff_tier == OperationalTier.LEAD and should_wm:
            final_frame = apply_lead_watermark(final_frame, cur_fmt)
            wm_applied = True

        return {
            "output_frame": final_frame,
            "input_crop": orig_work_obs if work_roi is not None else frame,
            "roi_applied": work_roi,
            "roi_stitched_to_canvas": roi_stitched,
            "output_width": int(final_frame.shape[1]),
            "output_height": int(final_frame.shape[0]),
            "scale_factor": round(total_scale, 3),
            "effective_tier": eff_tier.value,
            "effective_determinism": eff_det.value,
            "effective_provenance": eff_prov.value,
            "is_ir_monochrome": ir_mono,
            "watermark_applied": wm_applied,
            "blur_kernel_used": blur_used.model_dump() if blur_used is not None else None,
            "step_records": step_records,
            "ai_models_used": ai_models_used,
            "contributors": contributors_latest,
            "multiframe_summary": mf_maps,
            "consistency": consistency,
            "warnings": list(dict.fromkeys(warnings)),
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }
