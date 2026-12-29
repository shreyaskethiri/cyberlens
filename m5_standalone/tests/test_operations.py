"""Unit tests for all classical M5 photometric operations, bit depths, ROIs & guards."""

from __future__ import annotations

import numpy as np
import pytest

import m5_standalone.inference.runners  # noqa: F401
from m5_standalone.core.types import FrameFormatInfo, OperationalTier
from m5_standalone.operations.registry import OPERATION_REGISTRY


def _classical_ops():
    return [o for o in OPERATION_REGISTRY.list_catalog() if o["default_tier"] == OperationalTier.EVIDENTIARY.value]


def test_registry_contains_full_classical_and_ai_catalog():
    cat = OPERATION_REGISTRY.list_catalog()
    names = {c["name"] for c in cat}
    # 38 classical + 6 AI models = 44 registered operations
    assert len(cat) >= 44
    for required in [
        "brightness", "exposure", "gamma", "auto_gamma", "black_level", "white_level",
        "dynamic_range_norm", "highlight_preservation", "shadow_enhancement", "exposure_select_fuse",
        "linear_contrast", "histogram_stretch", "histogram_equalization", "clahe",
        "adaptive_local_contrast", "percentile_normalize", "local_illumination_correction", "msr_retinex",
        "white_balance", "gray_world", "color_cast_reduction", "saturation", "color_temperature",
        "channel_correction", "luminance_preserving_color",
        "gaussian_denoise", "median_denoise", "bilateral_denoise", "nlm_denoise", "bm3d_denoise", "anscombe_vst_denoise",
        "temporal_average", "temporal_median", "temporal_motion_aware", "temporal_reliability_aware",
        "temporal_scene_aware", "derain_temporal", "dark_channel_prior",
        "ai_lowlight_zerodce", "ai_lowlight_retinexformer", "ai_denoise_fastdvdnet",
        "ai_denoise_restormer", "ai_derain_restormer", "ai_dehaze_aodnet",
    ]:
        assert required in names, f"Missing op: {required}"


@pytest.mark.parametrize("bit_depth", [8, 10, 12, 16])
def test_classical_ops_preserve_bit_depth_and_shape(bit_depth: int):
    rng = np.random.default_rng(100 + bit_depth)
    max_v = (1 << bit_depth) - 1
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    img = rng.integers(int(0.08 * max_v), int(0.85 * max_v), (48, 48, 3), dtype=dtype)
    win = [np.clip(img.astype(np.int32) + rng.integers(-8, 9, img.shape), 0, max_v).astype(dtype) for _ in range(3)]
    fmt = FrameFormatInfo(bit_depth=bit_depth, color_space="BGR")

    for entry in _classical_ops():
        op = OPERATION_REGISTRY.get(entry["name"])
        if op.is_temporal:
            out, clip, _, _ = op.apply_window(win, 1, fmt=fmt)
        else:
            out, clip, _, _ = op.apply(img, fmt=fmt)
        assert out.dtype == dtype, f"{op.name} altered dtype on {bit_depth}-bit"
        assert out.shape == img.shape
        assert int(out.max()) <= max_v
        assert 0.0 <= clip.clipped_high_percent <= 100.0


def test_unsupported_bit_depth_and_color_on_gray_raise_cleanly():
    arr_bad = np.zeros((16, 16, 3), dtype=np.uint16)
    fmt_bad = FrameFormatInfo(bit_depth=14, color_space="BGR")
    op_gamma = OPERATION_REGISTRY.get("gamma")
    with pytest.raises(ValueError, match="does not support bit depth"):
        op_gamma.apply(arr_bad, fmt=fmt_bad)

    gray = np.full((32, 32), 120, dtype=np.uint8)
    fmt_gray = FrameFormatInfo(bit_depth=8, color_space="GRAY")
    for color_op_name in ["white_balance", "gray_world", "saturation", "color_temperature"]:
        op_c = OPERATION_REGISTRY.get(color_op_name)
        with pytest.raises(ValueError, match="requires 3-channel color"):
            op_c.apply(gray, fmt=fmt_gray)


def test_roi_processing_modifies_only_roi_region():
    rng = np.random.default_rng(9)
    frame = rng.integers(15, 70, (80, 96, 3), dtype=np.uint8)
    roi = (20, 16, 40, 36)  # x, y, w, h
    op = OPERATION_REGISTRY.get("gamma")
    out, _, _, tel = op.apply(frame, {"gamma": 2.0}, fmt=FrameFormatInfo(bit_depth=8, color_space="BGR"), roi=roi)

    assert tel["roi_applied"] == roi
    # Pixels outside ROI must be bit-for-bit identical
    x, y, w, h = roi
    mask = np.ones((80, 96), dtype=bool)
    mask[y : y + h, x : x + w] = False
    assert np.array_equal(out[mask], frame[mask])
    assert out[y : y + h, x : x + w].mean() > frame[y : y + h, x : x + w].mean()


def test_bm3d_and_anscombe_vst_reduce_synthetic_noise():
    rng = np.random.default_rng(31)
    clean = np.full((64, 64, 3), 110, dtype=np.uint8)
    clean[16:48, 16:48] = 175
    noisy = np.clip(clean.astype(np.int32) + rng.normal(0, 18, clean.shape).astype(np.int32), 0, 255).astype(np.uint8)
    fmt = FrameFormatInfo(bit_depth=8, color_space="BGR")

    out_bm3d, _, _, tel_b = OPERATION_REGISTRY.get("bm3d_denoise").apply(noisy, {"sigma_psd": 0.08}, fmt=fmt)
    out_vst, _, _, tel_v = OPERATION_REGISTRY.get("anscombe_vst_denoise").apply(noisy, {"strength": 1.2, "denoiser": "nlm"}, fmt=fmt)
    assert "bm3d_version" in tel_b
    assert "poisson_gaussian_fit" in tel_v
    assert "alpha" in tel_v["poisson_gaussian_fit"] and "beta" in tel_v["poisson_gaussian_fit"]

    err_noisy = float(np.abs(noisy.astype(float) - clean.astype(float)).mean())
    err_bm3d = float(np.abs(out_bm3d.astype(float) - clean.astype(float)).mean())
    err_vst = float(np.abs(out_vst.astype(float) - clean.astype(float)).mean())
    assert err_bm3d < err_noisy * 0.65
    assert err_vst < err_noisy * 0.75
