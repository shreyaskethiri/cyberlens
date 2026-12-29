"""Tests for degradation analyzer, ordered pipeline, H.264/H.265 10-bit video scaling, cancel & M6StandaloneAdapter."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe, ParameterSource
from m6_standalone.integration.adapter import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter, M6StreamInput
from m6_standalone.metrics.analyzer import analyze_video_degradation, compare_before_after_m6
from m6_standalone.pipeline.engine import DetailRestorationPipelineEngine
from m6_standalone.provenance.manifest import compute_file_sha256
from m6_standalone.video.io import StreamingVideoWriter, probe_video
from m6_standalone.video.processor import process_video_with_recipe


def _make_test_clip(path: Path, *, format_kind: str = "h264_mp4", bit_depth: int = 8, num_frames: int = 10, w: int = 128, h: int = 96) -> Path:
    wr = StreamingVideoWriter(path, format_kind=format_kind, width=w, height=h, fps=25.0, bit_depth=bit_depth)
    for i in range(num_frames):
        base = np.full((h, w, 3), 205, dtype=np.uint8)
        cv2.putText(base, f"KA{i:02d}", (16 + (i % 3), 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (18, 18, 18), 2)
        if bit_depth == 10:
            arr = (base.astype(np.uint16) * 4)
        else:
            arr = base
        wr.write_frame(arr)
    wr.close()
    return path


def test_analyzer_pipeline_tier_escalation_and_watermark():
    img = np.full((80, 120, 3), 180, dtype=np.uint8)
    cv2.putText(img, "EV01", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)

    diag = analyze_video_degradation([img, np.roll(img, 1, axis=1)])
    assert "summary" in diag and "recommendations" in diag
    assert len(diag["recommendations"]["reasons"]) >= 1

    eng = DetailRestorationPipelineEngine()
    ev_recipe = M6PipelineRecipe(steps=[M6OperationStepSpec(step_id="s1", operation="edge_aware_sharpen")])
    ev_res = eng.run_frame(img, ev_recipe)
    assert ev_res["effective_tier"] == "evidentiary"
    assert ev_res["watermark_applied"] is False

    # Adding AI step escalates to LEAD and stamps watermark
    lead_recipe = M6PipelineRecipe(
        steps=[
            M6OperationStepSpec(step_id="s1", operation="h26x_deblock"),
            M6OperationStepSpec(step_id="s2", operation="ai_sr_realesr_general_x4v3", params={"target_scale": 2, "runtime": "onnxruntime", "device": "cpu", "tile_size": 0}),
        ],
        watermark_lead_outputs=True,
    )
    # Use a slightly larger crop (160px wide) so watermark area applies cleanly
    big = np.full((120, 180, 3), 180, dtype=np.uint8)
    cv2.putText(big, "LD99", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    lead_res = eng.run_frame(big, lead_recipe)
    assert lead_res["effective_tier"] == "lead"
    assert lead_res["watermark_applied"] is True
    assert lead_res["output_width"] == 360 and lead_res["output_height"] == 240


def test_video_processing_10bit_h265_and_2x_sr_and_cancel(tmp_path: Path):
    src_h265 = _make_test_clip(tmp_path / "src10.mp4", format_kind="h265_mp4", bit_depth=10, num_frames=8, w=128, h=96)
    src_sha = compute_file_sha256(src_h265)

    recipe_sr = M6PipelineRecipe(
        steps=[M6OperationStepSpec(step_id="u1", operation="upscale_bicubic", params={"scale_factor": 2})]
    )
    out_dir = tmp_path / "out_sr"
    res = process_video_with_recipe(
        job_id="test_10bit_sr",
        input_path=src_h265,
        output_dir=out_dir,
        recipe=recipe_sr,
        export_formats=["h265_mp4", "ffv1_mkv"],
    )
    assert res["status"] == "COMPLETED"
    assert res["processed_frames"] == 8
    assert res["output_width"] == 256 and res["output_height"] == 192
    assert compute_file_sha256(src_h265) == src_sha  # Source immutable!

    meta_out = probe_video(out_dir / "m6_restored_h265_mp4.mp4")
    assert meta_out.width == 256 and meta_out.height == 192
    assert meta_out.bit_depth == 10

    # Test cooperative cancellation cleanly after frame 1
    calls = {"n": 0}
    def _cancel_after_one() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    res_can = process_video_with_recipe(
        job_id="test_cancel",
        input_path=src_h265,
        output_dir=tmp_path / "out_cancel",
        recipe=recipe_sr,
        export_formats=["h264_mp4"],
        cancel_check=_cancel_after_one,
    )
    assert res_can["status"] == "CANCELLED"
    assert res_can["processed_frames"] <= 2


def test_m6_standalone_adapter_contract(tmp_path: Path):
    adapter = M6StandaloneAdapter()
    caps = adapter.get_capabilities()
    assert caps["module"] == "M6_DETAIL_RESTORATION"
    assert caps["operations_count"] == 30
    assert caps["ai_models_count"] == 10

    arr = np.full((96, 128, 3), 180, dtype=np.uint8)
    cv2.putText(arr, "AD1", (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    recipe = M6PipelineRecipe(steps=[M6OperationStepSpec(step_id="s1", operation="wiener_deblur", params={"blur_type": "gaussian", "sigma": 1.2})])
    r = adapter.restore_frame(M6FrameInput(frame=arr, frame_index=0), M6ExecutionConfig(recipe=recipe))
    assert r.output_frame is not None and r.output_width == 128
    assert r.effective_tier == "evidentiary" and r.effective_determinism == "D0"
