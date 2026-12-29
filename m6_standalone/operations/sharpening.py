"""Section 9.1: 6 Classical Sharpening ops w/ edge & noise protection and overshoot flags."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

from m6_standalone.core.color import (
    apply_luminance_edit,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m6_standalone.core.types import FrameFormatInfo
from m6_standalone.core.validation import validate_finite_float
from m6_standalone.operations.base import M6Operation


def _edge_and_noise_protection_masks(y: np.ndarray, edge_protect: float, noise_protect: float, threshold: float) -> np.ndarray:
    """Suppress detail gain on flat noise (below threshold) and already-saturated/harsh strong edges."""
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    grad = np.sqrt(gx * gx + gy * gy)

    # Coring / noise gate suppresses boosting low-amplitude sensor grain
    noise_gate = np.clip((grad - threshold * (0.4 + noise_protect)) / max(0.02, 0.06 * (0.5 + noise_protect)), 0.0, 1.0)
    # Soft edge cap prevents ringing halos next to step boundaries
    edge_cap = 1.0 - edge_protect * np.clip((grad - 0.28) / 0.35, 0.0, 0.85)
    return (noise_gate * edge_cap).astype(np.float64)


def _measure_overshoot_and_noise_gain(y_before: np.ndarray, y_after: np.ndarray) -> Tuple[float, float, List[str]]:
    gx_b = cv2.Sobel(y_before, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(y_before, cv2.CV_32F, 0, 1, ksize=3)
    mag_b = np.sqrt(gx_b * gx_b + gy_b * gy_b)

    gx_a = cv2.Sobel(y_after, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(y_after, cv2.CV_32F, 0, 1, ksize=3)
    mag_a = np.sqrt(gx_a * gx_a + gy_a * gy_a)

    top_t = max(1e-4, float(np.percentile(mag_b, 90)))
    overshoot = float((mag_a[mag_b >= top_t].mean() + 1e-5) / (mag_b[mag_b >= top_t].mean() + 1e-5))

    flat_mask = mag_b < max(0.03, float(np.percentile(mag_b, 35)))
    sig_b = float(np.std(y_before[flat_mask] - cv2.medianBlur(y_before, 3)[flat_mask])) if flat_mask.any() else 0.0
    sig_a = float(np.std(y_after[flat_mask] - cv2.medianBlur(y_after, 3)[flat_mask])) if flat_mask.any() else 0.0
    noise_gain = float((sig_a + 1e-5) / max(sig_b, 1e-4))

    warnings: List[str] = []
    if overshoot > 1.85:
        warnings.append(f"SHARPEN_OVERSHOOT_WARNING: strong-edge halo gradient increased {overshoot:.2f}x.")
    if noise_gain > 1.75:
        warnings.append(f"SHARPEN_NOISE_AMPLIFICATION: flat-region micro-noise increased {noise_gain:.2f}x.")
    return round(overshoot, 3), round(noise_gain, 3), warnings


class _BaseSharpenOperation(M6Operation):
    category = "sharpening"

    def _common_schema(self, default_strength: float = 0.65) -> Dict[str, Dict[str, Any]]:
        return {
            "strength": {"type": "float", "min": 0.05, "max": 3.0, "step": 0.05, "default": default_strength, "label": "Strength"},
            "radius": {"type": "float", "min": 0.5, "max": 6.0, "step": 0.25, "default": 1.4, "label": "Radius (px)"},
            "threshold": {"type": "float", "min": 0.0, "max": 0.15, "step": 0.005, "default": 0.015, "label": "Noise Threshold"},
            "edge_protection": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.35, "label": "Edge Halo Protection"},
            "noise_protection": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.45, "label": "Flat Noise Protection"},
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        sc = self.param_schema
        return {
            "strength": validate_finite_float("strength", params.get("strength", sc["strength"]["default"]), 0.05, 3.0),
            "radius": validate_finite_float("radius", params.get("radius", sc["radius"]["default"]), 0.5, 6.0),
            "threshold": validate_finite_float("threshold", params.get("threshold", sc["threshold"]["default"]), 0.0, 0.15),
            "edge_protection": validate_finite_float("edge_protection", params.get("edge_protection", sc["edge_protection"]["default"]), 0.0, 1.0),
            "noise_protection": validate_finite_float("noise_protection", params.get("noise_protection", sc["noise_protection"]["default"]), 0.0, 1.0),
        }

    def _finish_luma(
        self, frame: np.ndarray, fmt: FrameFormatInfo, norm: np.ndarray, y_old: np.ndarray, y_new: np.ndarray, params: Dict[str, Any]
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        overshoot, n_gain, warns = _measure_overshoot_and_noise_gain(y_old.astype(np.float32), y_new.astype(np.float32))
        out_norm = apply_luminance_edit(norm, y_old.astype(np.float64), y_new.astype(np.float64))
        tel = {**params, "edge_overshoot_ratio": overshoot, "noise_amplification_ratio": n_gain}
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), warns, tel


class UnsharpMaskOperation(_BaseSharpenOperation):
    name = "unsharp_mask"
    display_name = "Unsharp Masking (USM)"

    @property
    def param_schema(self):
        return self._common_schema(0.75)

    @property
    def math_card(self):
        return {
            "algorithm": "Coring-Gated Unsharp Masking",
            "formula": "Y_out = Y + gain * M_protect * (Y - G_sigma(Y))",
            "assumptions": "Enhances mid-frequency edge contrast; does not invert true optical PSF blur.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        blur = cv2.GaussianBlur(y, (0, 0), sigmaX=params["radius"])
        detail = (y - blur).astype(np.float64)
        mask = _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], params["threshold"])
        y_new = np.clip(y.astype(np.float64) + params["strength"] * mask * detail, 0.0, 1.0)
        return self._finish_luma(frame, fmt, norm, y, y_new, params)


class HighBoostFilterOperation(_BaseSharpenOperation):
    name = "high_boost_filter"
    display_name = "High-Boost Spatial Filtering"

    @property
    def param_schema(self):
        return self._common_schema(0.85)

    @property
    def math_card(self):
        return {
            "algorithm": "High-Boost Filtering `(A-1)*Y + (Y - G(Y))` with Halo Limiter",
            "formula": "Y_out = clip(Y + strength * M_protect * (Y - Box/Gauss_blur(Y)), 0, 1)",
            "assumptions": "Stronger high-frequency gain than USM; high strength risks halo overshoot.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        k = max(3, int(round(params["radius"] * 2.5)) | 1)
        low = cv2.boxFilter(y, cv2.CV_32F, (k, k))
        detail = (y - low).astype(np.float64)
        mask = _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], params["threshold"])
        y_new = np.clip(y.astype(np.float64) + (0.65 * params["strength"]) * mask * detail, 0.0, 1.0)
        return self._finish_luma(frame, fmt, norm, y, y_new, params)


class LaplacianSharpenOperation(_BaseSharpenOperation):
    name = "laplacian_sharpen"
    display_name = "Laplacian Second-Derivative Sharpen"

    @property
    def param_schema(self):
        return self._common_schema(0.45)

    @property
    def math_card(self):
        return {
            "algorithm": "Second-Derivative Discrete Laplacian Accentuation",
            "formula": "Y_out = Y - strength * M_protect * (0.25 * del^2 Y)",
            "assumptions": "Targets crisp single-pixel transitions; sensitive to uncompressed/noisy pixels without threshold coring.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3) * 0.25
        mask = _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], params["threshold"])
        y_new = np.clip(y.astype(np.float64) - params["strength"] * mask * lap.astype(np.float64), 0.0, 1.0)
        return self._finish_luma(frame, fmt, norm, y, y_new, params)


class EdgeAwareSharpenOperation(_BaseSharpenOperation):
    name = "edge_aware_sharpen"
    display_name = "Edge-Aware Bilateral Detail Boost"

    @property
    def param_schema(self):
        return self._common_schema(0.9)

    @property
    def math_card(self):
        return {
            "algorithm": "Bilateral Base-Detail Decomposition Boosting",
            "formula": "Y_out = Base_bilateral + (1 + strength*M) * (Y - Base_bilateral)",
            "assumptions": "Bilateral base preserves large step boundaries, dramatically reducing overshoot halos.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        d = max(5, int(round(params["radius"] * 3.0)) | 1)
        base = cv2.bilateralFilter(y, d=d, sigmaColor=0.08 + 0.08 * params["edge_protection"], sigmaSpace=params["radius"] * 1.5)
        detail = (y - base).astype(np.float64)
        mask = _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], params["threshold"])
        y_new = np.clip(y.astype(np.float64) + params["strength"] * mask * detail, 0.0, 1.0)
        return self._finish_luma(frame, fmt, norm, y, y_new, params)


class NoiseAwareSharpenOperation(_BaseSharpenOperation):
    name = "noise_aware_sharpen"
    display_name = "Noise-Aware Adaptive Coring Sharpen"

    @property
    def param_schema(self):
        return self._common_schema(0.8)

    @property
    def math_card(self):
        return {
            "algorithm": "MAD-Calibrated Soft-Threshold Detail Extraction",
            "formula": "Soft-shrink high-frequency residual by MAD sensor sigma before adding back to Y",
            "assumptions": "Automatically raises coring floor proportional to measured noise sigma.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        med = cv2.medianBlur(y, 3)
        mad_sigma = float(np.median(np.abs(y - med)) * 1.4826)
        blur = cv2.GaussianBlur(y, (0, 0), sigmaX=params["radius"])
        detail = (y - blur).astype(np.float64)
        # Soft-threshold detail by estimated noise floor + operator threshold
        tau = max(params["threshold"], mad_sigma * (1.0 + 1.5 * params["noise_protection"]))
        detail_clean = np.sign(detail) * np.maximum(np.abs(detail) - tau, 0.0)
        mask = _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], 0.0)
        y_new = np.clip(y.astype(np.float64) + params["strength"] * mask * detail_clean, 0.0, 1.0)
        out, warns, tel = self._finish_luma(frame, fmt, norm, y, y_new, params)
        tel["estimated_mad_sigma"] = round(mad_sigma, 5)
        return out, warns, tel


class AdaptiveLocalSharpenOperation(_BaseSharpenOperation):
    name = "adaptive_local_sharpen"
    display_name = "Adaptive Local Texture Sharpen"

    @property
    def param_schema(self):
        return self._common_schema(0.85)

    @property
    def math_card(self):
        return {
            "algorithm": "Local Variance-Normalized Structural Sharpening",
            "formula": "Gain scales with medium-texture structure tensor while suppressing flat/extreme edges",
            "assumptions": "Adaptively balances text/plate edges while avoiding uniform sky/road noise.",
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space).astype(np.float32)
        blur = cv2.GaussianBlur(y, (0, 0), sigmaX=params["radius"])
        detail = (y - blur).astype(np.float64)

        local_mean = cv2.GaussianBlur(y, (11, 11), 2.0)
        local_var = np.maximum(cv2.GaussianBlur(y * y, (11, 11), 2.0) - local_mean * local_mean, 0.0)
        local_std = np.sqrt(local_var)
        # Peak response in textured mid-gradient windows (`local_std` ~ 0.04..0.22)
        tex_w = np.clip((local_std - params["threshold"]) / 0.06, 0.0, 1.0)
        mask = tex_w * _edge_and_noise_protection_masks(y, params["edge_protection"], params["noise_protection"], params["threshold"])
        y_new = np.clip(y.astype(np.float64) + params["strength"] * mask * detail, 0.0, 1.0)
        return self._finish_luma(frame, fmt, norm, y, y_new, params)
