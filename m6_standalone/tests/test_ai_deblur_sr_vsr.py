"""Tests for all 10 verified M6 AI models: SHA-256 verification, deblur, CAR, SR & BasicVSR++ scene cuts."""

from __future__ import annotations

from unittest.mock import patch
import cv2
import numpy as np

from m6_standalone.core.types import FrameFormatInfo, OperationalTier
from m6_standalone.inference.runners import run_temporal_ai_vsr
from m6_standalone.models.downloader import verify_all_models, verify_model_weights
from m6_standalone.operations import OPERATION_REGISTRY


def _sample_patch(h: int = 48, w: int = 48) -> np.ndarray:
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(img, (4, 6), (w - 5, h - 7), (20, 20, 20), 1)
    cv2.putText(img, "8B", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    return img


def test_all_10_models_verified_sha256_and_tamper_rejected():
    res = verify_all_models()
    assert len(res) == 10
    for mid, info in res.items():
        assert info["verified"], f"Model {mid} failed verification: {info}"

    # Tampered SHA-256 must never verify silently
    with patch("m6_standalone.models.downloader.compute_file_sha256", return_value="0" * 64):
        bad = verify_model_weights("realesr_general_x4v3")
        assert not bad["verified"]
        assert bad["status"] == "HASH_MISMATCH"


def test_single_image_ai_deblur_car_and_sr_ops():
    img = _sample_patch(40, 40)
    fmt = FrameFormatInfo(bit_depth=8, width=40, height=40)

    cases = [
        ("ai_deblur_opencv_nafnet", {"runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, (40, 40, 3)),
        ("ai_deblur_restormer_motion", {"runtime": "pytorch", "device": "cpu", "tile_size": 0}, (40, 40, 3)),
        ("ai_deblur_restormer_defocus", {"runtime": "pytorch", "device": "cpu", "tile_size": 0}, (40, 40, 3)),
        ("ai_car_swinir_jpeg40", {"runtime": "pytorch", "device": "cpu", "tile_size": 0}, (40, 40, 3)),
        ("ai_sr_swinir_lightweight_x4", {"target_scale": 2, "runtime": "pytorch", "device": "cpu", "tile_size": 0}, (80, 80, 3)),
        ("ai_sr_realesrnet_x4plus", {"target_scale": 4, "runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, (160, 160, 3)),
        ("ai_sr_realesrgan_x4plus", {"target_scale": 4, "runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, (160, 160, 3)),
        ("ai_sr_realesrgan_x2plus", {"target_scale": 2, "runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, (80, 80, 3)),
        ("ai_sr_realesr_general_x4v3", {"target_scale": 4, "runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, (160, 160, 3)),
    ]
    for op_name, params, exp_shape in cases:
        op = OPERATION_REGISTRY.get(op_name)
        assert op.default_tier == OperationalTier.LEAD
        out, warnings, tel = op.apply(img, params, fmt=fmt)
        assert out.shape == exp_shape and out.dtype == np.uint8
        assert tel.get("output_scale") is not None


def test_basicvsr_plusplus_temporal_and_scene_cut_isolation():
    fmt = FrameFormatInfo(bit_depth=8, width=32, height=32)
    f0 = _sample_patch(32, 32)
    f1 = np.roll(f0, 1, axis=1)
    f_cut = np.full((32, 32, 3), 20, dtype=np.uint8)  # Different scene

    # Scene cut index 2 has scene_id=1 while [0,1] have scene_id=0 -> no contamination!
    out, warnings, tel = run_temporal_ai_vsr(
        "basicvsr_plusplus",
        [f0, f1, f_cut],
        center_index=0,
        fmt=fmt,
        runtime="pytorch",
        device="cpu",
        tile_size=0,
        target_scale=2,
        scene_ids=[0, 0, 1],
    )
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert tel["temporal_window_used"] == 2
    assert any("SCENE_BOUNDARY_RESET" in w for w in warnings)
