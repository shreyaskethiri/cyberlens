"""Tests for blur estimation, PSF construction/visualization, Wiener & Damped TV Richardson-Lucy deconvolution."""

from __future__ import annotations

import cv2
import numpy as np

from m6_standalone.blur_estimation.estimator import (
    blur_kernel_to_png_bytes,
    build_psf,
    estimate_blur_from_frame,
    search_best_kernel_via_consistency,
)
from m6_standalone.core.types import BlurKernelSpec, FrameFormatInfo
from m6_standalone.operations import OPERATION_REGISTRY


def _synthetic_plate(h: int = 128, w: int = 256) -> np.ndarray:
    img = np.full((h, w, 3), 215, dtype=np.uint8)
    cv2.rectangle(img, (16, 20), (240, 108), (20, 20, 20), 2)
    cv2.putText(img, "KA01 AB 1234", (26, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2)
    return img


def test_psf_construction_and_png_rendering():
    for bt, kw in [
        ("gaussian", {"sigma": 1.8, "kernel_size": 11}),
        ("defocus", {"defocus_radius": 3.5, "kernel_size": 13}),
        ("motion", {"motion_length": 11.0, "motion_angle_deg": 35.0, "kernel_size": 15}),
    ]:
        spec = BlurKernelSpec(blur_type=bt, **kw)  # type: ignore[arg-type]
        psf = build_psf(spec)
        assert psf.ndim == 2 and psf.shape[0] == psf.shape[1]
        assert abs(float(psf.sum()) - 1.0) < 1e-4
        png = blur_kernel_to_png_bytes(spec)
        assert png.startswith(b"\x89PNG")


def test_blur_estimation_and_consistency_kernel_search():
    gt = _synthetic_plate()
    blur_true = cv2.GaussianBlur(gt, (0, 0), 2.0)
    est = estimate_blur_from_frame(blur_true)
    assert est["blur_severity"] > 0.5
    assert est["edge_spread"]["sigma_est"] > 0.7

    search = search_best_kernel_via_consistency(blur_true, roi=(20, 20, 200, 84))
    assert "best_kernel" in search
    assert search["best_consistency_rms"] < 0.12


def test_wiener_and_richardson_lucy_recover_sharpness():
    gt = _synthetic_plate()
    psf = build_psf(BlurKernelSpec(blur_type="gaussian", sigma=1.6, kernel_size=11))
    blurred = np.clip(cv2.filter2D(gt.astype(np.float32), -1, psf, borderType=cv2.BORDER_REFLECT_101), 0, 255).astype(np.uint8)

    fmt = FrameFormatInfo(bit_depth=8, width=256, height=128)
    for op_name, p in [
        ("wiener_deblur", {"blur_type": "gaussian", "sigma": 1.6, "snr_reg": 0.02}),
        ("richardson_lucy_deblur", {"blur_type": "gaussian", "sigma": 1.6, "iterations": 12, "tv_reg": 0.015}),
        ("defocus_deblur", {"defocus_radius": 2.5, "snr_reg": 0.03}),
        ("motion_deblur", {"motion_length": 7.0, "motion_angle_deg": 0.0, "method": "richardson_lucy"}),
    ]:
        op = OPERATION_REGISTRY.get(op_name)
        out, _, _ = op.apply(blurred, p, fmt=fmt)
        assert out.shape == blurred.shape and out.dtype == np.uint8
        lap_in = float(cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        lap_out = float(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
        assert lap_out >= lap_in * 0.95
