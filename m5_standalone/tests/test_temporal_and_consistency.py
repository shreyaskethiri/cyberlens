"""Tests for multi-frame temporal operations, scene cuts & TemporalConsistencyController."""

from __future__ import annotations

import numpy as np

import m5_standalone.inference.runners  # noqa: F401
from m5_standalone.core.types import FrameFormatInfo
from m5_standalone.operations.registry import OPERATION_REGISTRY
from m5_standalone.pipeline.temporal_consistency import TemporalConsistencyController


def test_temporal_ops_isolate_across_scene_cuts():
    """Frames after a scene cut must NEVER bleed into frames before the cut."""
    fmt = FrameFormatInfo(bit_depth=8, color_space="BGR")
    f0 = np.full((48, 48, 3), 40, dtype=np.uint8)
    f1 = np.full((48, 48, 3), 42, dtype=np.uint8)
    f2 = np.full((48, 48, 3), 41, dtype=np.uint8)
    f3 = np.full((48, 48, 3), 220, dtype=np.uint8)
    f4 = np.full((48, 48, 3), 222, dtype=np.uint8)
    win = [f0, f1, f2, f3, f4]

    op = OPERATION_REGISTRY.get("temporal_scene_aware")
    out, _, _, tel = op.apply_window(
        win, 2, {"window_radius": 2, "motion_h": 0.055, "scene_threshold": 0.22}, fmt=fmt
    )
    assert abs(float(out.mean()) - 41.0) < 3.0
    assert len(tel["window_frames"]) <= 3
    assert tel["scene_boundary_truncated"] is True


def test_temporal_average_reduces_random_noise_on_static_region():
    rng = np.random.default_rng(12)
    base = np.full((48, 48, 3), 90, dtype=np.uint8)
    win = [np.clip(base.astype(np.int32) + rng.normal(0, 16, base.shape).astype(np.int32), 0, 255).astype(np.uint8) for _ in range(5)]
    out, _, _, _ = OPERATION_REGISTRY.get("temporal_average").apply_window(
        win, 2, {"window_radius": 2}, fmt=FrameFormatInfo(bit_depth=8, color_space="BGR")
    )
    assert out.std() < win[2].std() * 0.7


def test_temporal_consistency_controller_damps_synthetic_strobe_and_resets_on_cut():
    fmt = FrameFormatInfo(bit_depth=8, color_space="BGR")
    tc = TemporalConsistencyController(ema_alpha=0.25, max_frame_luma_jump=0.04, enabled=True)

    raw_const = np.full((40, 40, 3), 60, dtype=np.uint8)
    enh_f0 = np.full((40, 40, 3), 95, dtype=np.uint8)
    enh_jump = np.full((40, 40, 3), 165, dtype=np.uint8)

    is_cut0, sid0, _ = tc.begin_frame(0, raw_const, fmt)
    assert not is_cut0 and sid0 == 0
    out0, _, _ = tc.stabilize_output(raw_const, enh_f0, fmt, is_scene_cut=is_cut0)
    assert abs(float(out0.mean()) - 95.0) < 1.0

    is_cut1, sid1, _ = tc.begin_frame(1, raw_const, fmt)
    assert not is_cut1 and sid1 == 0
    out1, warnings1, _ = tc.stabilize_output(raw_const, enh_jump, fmt, is_scene_cut=is_cut1)
    assert any("TEMPORAL_STABILIZATION_APPLIED" in w for w in warnings1)
    assert float(out1.mean()) < 145.0

    raw_bright = np.full((40, 40, 3), 235, dtype=np.uint8)
    is_cut2, sid2, _ = tc.begin_frame(2, raw_bright, fmt)
    assert is_cut2 and sid2 == 1
    out2, _, _ = tc.stabilize_output(raw_bright, raw_bright, fmt, is_scene_cut=is_cut2)
    assert abs(float(out2.mean()) - 235.0) < 1.0
