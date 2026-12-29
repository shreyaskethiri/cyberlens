"""Tests for analyzer metrics, explainable recommendations, IR policy, Lead taint & adapter."""

from __future__ import annotations

import numpy as np
import pytest

from m5_standalone.core.types import (
    DeterminismClass,
    OperationalTier,
    OperationStepSpec,
    PipelineRecipe,
    ProvenanceClass,
)
from m5_standalone.integration.adapter import M5ExecutionConfig, M5FrameInput, M5StandaloneAdapter
from m5_standalone.metrics.analyzer import analyze_video_sample
from m5_standalone.metrics.quality import compare_before_after
from m5_standalone.pipeline.engine import PhotometricPipelineEngine


def test_analyzer_detects_dark_noisy_video_and_orders_denoise_before_lift():
    rng = np.random.default_rng(42)
    base = np.full((64, 64, 3), 24, dtype=np.uint8)
    base[:, 16:48] = 38
    frames = [
        np.clip(base.astype(np.int32) + rng.normal(0, 10, base.shape).astype(np.int32), 0, 255).astype(np.uint8)
        for _ in range(5)
    ]
    res = analyze_video_sample(frames, allow_ai_recommendation=True)
    summary = res["summary"]
    assert summary["luminance_mean"] < 0.2
    assert summary["noise_sigma"] >= 0.02

    rec_ops = [s["operation"] for s in res["recommendations"]["recommended_steps"]]
    assert "temporal_scene_aware" in rec_ops
    denoise_idx = rec_ops.index("temporal_scene_aware")
    lift_ops = [i for i, op in enumerate(rec_ops) if op in ("gamma", "ai_lowlight_zerodce", "shadow_enhancement")]
    assert lift_ops and all(li > denoise_idx for li in lift_ops)


def test_ir_monochrome_policy_excludes_or_refuses_color_ops():
    ir_y = np.full((64, 64), 75, dtype=np.uint8)
    ir_y[20:40, 20:40] = 250
    ir_bgr = np.stack([ir_y, ir_y, ir_y], axis=-1)

    res_a = analyze_video_sample([ir_bgr, ir_bgr])
    assert res_a["summary"]["is_ir_monochrome"] is True

    recipe_warn = PipelineRecipe(
        recipe_id="ir_test",
        name="IR Test",
        ir_policy="exclude_and_warn",
        steps=[
            OperationStepSpec(step_id="s1", operation="gray_world", enabled=True, params={"strength": 1.0}),
            OperationStepSpec(step_id="s2", operation="gamma", enabled=True, params={"gamma": 1.4}),
        ],
    )
    eng = PhotometricPipelineEngine()
    out_w = eng.execute_frame(ir_bgr, recipe_warn)
    assert out_w.is_ir_input is True
    assert any("SKIPPED_IR_COLOR_OP" in w for w in out_w.warnings)
    assert out_w.step_records[0].telemetry.get("skipped") is True

    recipe_strict = PipelineRecipe(
        recipe_id="ir_strict",
        name="IR Strict",
        ir_policy="refuse_all_color",
        steps=[OperationStepSpec(step_id="s1", operation="gray_world", enabled=True, params={"strength": 1.0})],
    )
    with pytest.raises(ValueError, match="IR monochrome"):
        eng.execute_frame(ir_bgr, recipe_strict)


def test_lead_taint_propagation_watermark_and_reference_gated_psnr_ssim():
    dark = np.full((64, 64, 3), 25, dtype=np.uint8)
    eng = PhotometricPipelineEngine()

    r_ev = PipelineRecipe(
        recipe_id="ev",
        name="Evidentiary",
        steps=[OperationStepSpec(step_id="s1", operation="gamma", enabled=True, params={"gamma": 1.5})],
    )
    res_ev = eng.execute_frame(dark, r_ev)
    assert res_ev.effective_tier == OperationalTier.EVIDENTIARY
    assert res_ev.effective_determinism == DeterminismClass.D0
    assert res_ev.watermark_applied is False

    r_lead = PipelineRecipe(
        recipe_id="lead",
        name="Lead Mix",
        watermark_lead_outputs=True,
        steps=[
            OperationStepSpec(step_id="s1", operation="ai_lowlight_zerodce", enabled=True, params={"runtime": "openvino", "device": "cpu"}),
            OperationStepSpec(step_id="s2", operation="linear_contrast", enabled=True, params={"alpha": 1.1}),
        ],
    )
    res_lead = eng.execute_frame(dark, r_lead)
    assert res_lead.effective_tier == OperationalTier.LEAD
    assert res_lead.effective_determinism == DeterminismClass.D1
    assert res_lead.effective_provenance == ProvenanceClass.NEURAL_ENHANCEMENT
    assert res_lead.watermark_applied is True

    comp_no_ref = compare_before_after(dark, res_lead.frame)
    assert comp_no_ref["reference_metrics"] is None
    assert "omitted" in comp_no_ref["reference_note"].lower()

    comp_with_ref = compare_before_after(dark, res_ev.frame, reference_frame=res_ev.frame)
    assert comp_with_ref["reference_metrics"] is not None
    assert comp_with_ref["reference_metrics"]["reference_verified"] is True
    assert comp_with_ref["reference_metrics"]["ssim"] == 1.0


def test_standalone_integration_adapter_contract():
    adapter = M5StandaloneAdapter()
    caps = adapter.get_capabilities()
    assert caps["module"] == "M5_PHOTOMETRIC_RESTORATION"
    assert caps["operation_count"] >= 44

    frame = np.full((64, 64, 3), 30, dtype=np.uint8)
    out = adapter.enhance_frame(
        M5FrameInput(frame=frame, frame_index=3, bit_depth=8, color_space="BGR"),
        M5ExecutionConfig(
            recipe=PipelineRecipe(
                recipe_id="c1",
                name="Contract",
                steps=[OperationStepSpec(step_id="s1", operation="gamma", enabled=True, params={"gamma": 1.6})],
            ),
        ),
    )
    assert out.output_frame is not None and out.output_frame.mean() > frame.mean()
    assert out.effective_tier == "evidentiary"
