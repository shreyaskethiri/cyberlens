"""Tests for all 6 classical sharpening ops, 4 compression ops & 4 traditional upscalers across 8-bit/10-bit."""

from __future__ import annotations

import cv2
import numpy as np

from m6_standalone.compression.restoration import detect_compression_artifacts
from m6_standalone.core.types import FrameFormatInfo
from m6_standalone.operations import OPERATION_REGISTRY


def _blocky_frame(h: int = 128, w: int = 128) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Create smooth gradient then quantize per 8x8 block to induce strong H.26x grid blocking
    y_grad = np.linspace(30, 220, w, dtype=np.float32)[None, :]
    img[:, :, :] = y_grad[:, :, None]
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            val = float(img[y : y + 8, x : x + 8].mean())
            q = round(val / 28.0) * 28.0
            img[y : y + 8, x : x + 8] = np.clip(q, 0, 255)
    cv2.putText(img, "PLATE 7", (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
    return img


def test_sharpening_and_upscale_8bit_and_10bit():
    arr8 = _blocky_frame()
    arr10 = (arr8.astype(np.uint16) * 4)
    fmt8 = FrameFormatInfo(bit_depth=8, width=128, height=128)
    fmt10 = FrameFormatInfo(bit_depth=10, width=128, height=128)

    for op_name in [
        "unsharp_mask",
        "high_boost_filter",
        "laplacian_sharpen",
        "edge_aware_sharpen",
        "noise_aware_sharpen",
        "adaptive_local_sharpen",
    ]:
        op = OPERATION_REGISTRY.get(op_name)
        o8, _, _ = op.apply(arr8, {}, fmt=fmt8)
        o10, _, _ = op.apply(arr10, {}, fmt=fmt10)
        assert o8.dtype == np.uint8 and o8.shape == arr8.shape
        assert o10.dtype == np.uint16 and int(o10.max()) <= 1023

    for up_name in ["upscale_nearest", "upscale_bilinear", "upscale_bicubic", "upscale_lanczos"]:
        op = OPERATION_REGISTRY.get(up_name)
        o8, _, _ = op.apply(arr8, {"scale_factor": 2}, fmt=fmt8)
        o10, _, _ = op.apply(arr10, {"scale_factor": 2}, fmt=fmt10)
        assert o8.shape == (256, 256, 3) and o8.dtype == np.uint8
        assert o10.shape == (256, 256, 3) and o10.dtype == np.uint16 and int(o10.max()) <= 1023


def test_compression_deblocking_reduces_blockiness():
    blocky = _blocky_frame()
    before_stats = detect_compression_artifacts(blocky)
    assert before_stats["blocking_index"] > 0.1

    fmt = FrameFormatInfo(bit_depth=8, width=128, height=128)
    for op_name in [
        "h26x_deblock",
        "deringing_suppress",
        "mosquito_noise_reduce",
        "qp_adaptive_compression_clean",
    ]:
        op = OPERATION_REGISTRY.get(op_name)
        out, _, _ = op.apply(blocky, {"strength": 0.8}, fmt=fmt)
        assert out.shape == blocky.shape
        after_stats = detect_compression_artifacts(out)
        if op_name in ("h26x_deblock", "qp_adaptive_compression_clean"):
            assert after_stats["blocking_index"] < before_stats["blocking_index"]
