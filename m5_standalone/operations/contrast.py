"""Section 6.2: Linear contrast, histogram stretch/equalization, CLAHE, adaptive local contrast, illumination & Retinex."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np

from m5_standalone.core.color import (
    apply_luminance_ratio,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m5_standalone.core.validation import validate_finite_float, validate_int_range
from m5_standalone.operations.base import M5Operation


def _apply_clahe_channel(y_norm: np.ndarray, bit_depth: int, clip_limit: float, tile_size: int) -> np.ndarray:
    """Run bit-depth-faithful CLAHE (uint16 for >=10-bit, uint8 for 8-bit)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    if bit_depth > 8:
        q = np.clip(np.rint(y_norm * 65535.0), 0, 65535).astype(np.uint16)
        eq = clahe.apply(q)
        return eq.astype(np.float64) / 65535.0
    q8 = np.clip(np.rint(y_norm * 255.0), 0, 255).astype(np.uint8)
    eq8 = clahe.apply(q8)
    return eq8.astype(np.float64) / 255.0


class LinearContrastOperation(M5Operation):
    name = "linear_contrast"
    category = "contrast"
    display_name = "Linear Contrast Adjustment"

    param_schema = {
        "contrast": {"type": "float", "min": 0.25, "max": 3.5, "step": 0.05, "default": 1.2, "label": "Contrast Gain"},
        "pivot": {"type": "float", "min": 0.1, "max": 0.9, "step": 0.02, "default": 0.5, "label": "Contrast Pivot"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Luminance-Preserving Affine Contrast Around Pivot",
            "formula": "Y_out = clip((Y_in - pivot) * contrast + pivot, 0, 1)",
            "assumptions": "Scales RGB channels proportionally to luminance change to prevent hue shifts.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "contrast": validate_finite_float("contrast", params.get("contrast", 1.2), 0.25, 3.5),
            "pivot": validate_finite_float("pivot", params.get("pivot", 0.5), 0.1, 0.9),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        y_new = np.clip((y - params["pivot"]) * params["contrast"] + params["pivot"], 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params


class HistogramStretchOperation(M5Operation):
    name = "histogram_stretch"
    category = "contrast"
    display_name = "Histogram Stretching"

    param_schema = {
        "low_pct": {"type": "float", "min": 0.0, "max": 10.0, "step": 0.25, "default": 1.0, "label": "Low Tail %"},
        "high_pct": {"type": "float", "min": 90.0, "max": 100.0, "step": 0.25, "default": 99.0, "label": "High Tail %"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Luminance Percentile Histogram Stretch",
            "formula": "Y_out = clip((Y - Q_low) / (Q_high - Q_low), 0, 1)",
            "assumptions": "Preserves color balance via luminance scaling.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lo = validate_finite_float("low_pct", params.get("low_pct", 1.0), 0.0, 10.0)
        hi = validate_finite_float("high_pct", params.get("high_pct", 99.0), 90.0, 100.0)
        if lo >= hi:
            raise ValueError("low_pct must be < high_pct")
        return {"low_pct": lo, "high_pct": hi}

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        lo_v = float(np.percentile(y, params["low_pct"]))
        hi_v = float(np.percentile(y, params["high_pct"]))
        if hi_v - lo_v < 1e-4:
            return frame.copy(), ["Zero-variance luminance; histogram stretch unchanged."], {}
        y_new = np.clip((y - lo_v) / (hi_v - lo_v), 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"lo": lo_v, "hi": hi_v}


class HistogramEqualizationOperation(M5Operation):
    name = "histogram_equalization"
    category = "contrast"
    display_name = "Global Histogram Equalization"

    param_schema = {
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5, "label": "Equalization Blend"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "CDF Luminance Histogram Equalization with Blend",
            "formula": "Y_out = (1 - strength) * Y + strength * CDF(Y)",
            "assumptions": "Global CDF computed over 65536 bins for high-bit-depth or 256 bins for 8-bit.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"strength": validate_finite_float("strength", params.get("strength", 0.5), 0.0, 1.0)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        bins = 4096 if fmt.bit_depth > 8 else 256
        hist, _ = np.histogram(y, bins=bins, range=(0.0, 1.0))
        cdf = np.cumsum(hist).astype(np.float64)
        cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0.0
        denom = max(float(cdf[-1] - cdf_min), 1.0)
        cdf_norm = np.clip((cdf - cdf_min) / denom, 0.0, 1.0)
        idx = np.clip(np.rint(y * (bins - 1)).astype(np.int64), 0, bins - 1)
        y_eq = cdf_norm[idx]
        s = params["strength"]
        y_new = np.clip((1.0 - s) * y + s * y_eq, 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"bins": bins}


class CLAHEOperation(M5Operation):
    name = "clahe"
    category = "contrast"
    display_name = "CLAHE (Local Contrast)"

    param_schema = {
        "clip_limit": {"type": "float", "min": 0.5, "max": 12.0, "step": 0.2, "default": 2.0, "label": "Clip Limit"},
        "tile_size": {"type": "int", "min": 2, "max": 32, "step": 2, "default": 8, "label": "Tile Grid Size"},
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 1.0, "label": "Blend Strength"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Contrast-Limited Adaptive Histogram Equalization on Luminance",
            "formula": "Y_clahe = CLAHE(Y, clipLimit, tileGridSize); Chroma scaled proportionally",
            "assumptions": "Labelled local enhancement (Spec 2.5); may amplify noise in flat dark patches.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "clip_limit": validate_finite_float("clip_limit", params.get("clip_limit", 2.0), 0.5, 12.0),
            "tile_size": validate_int_range("tile_size", params.get("tile_size", 8), 2, 32),
            "strength": validate_finite_float("strength", params.get("strength", 1.0), 0.0, 1.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        y_eq = _apply_clahe_channel(y, fmt.bit_depth, params["clip_limit"], params["tile_size"])
        s = params["strength"]
        y_new = np.clip((1.0 - s) * y + s * y_eq, 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            ["Local adaptive enhancement (CLAHE): preserve source for verification against local contrast artifacts."],
            params,
        )


class AdaptiveLocalContrastOperation(M5Operation):
    name = "adaptive_local_contrast"
    category = "contrast"
    display_name = "Adaptive Local Contrast"

    param_schema = {
        "sigma": {"type": "float", "min": 3.0, "max": 80.0, "step": 1.0, "default": 18.0, "label": "Spatial Scale (px)"},
        "amount": {"type": "float", "min": 0.0, "max": 2.0, "step": 0.05, "default": 0.6, "label": "Local Gain"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Adaptive Variance-Normalized Unsharp Contrast on Luminance",
            "formula": "Y_out = Y + amount * w_edge * (Y - G_sigma * Y)",
            "assumptions": "High-variance edges weighted cleanly; flat dark areas receive damped boost to suppress noise.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "sigma": validate_finite_float("sigma", params.get("sigma", 18.0), 3.0, 80.0),
            "amount": validate_finite_float("amount", params.get("amount", 0.6), 0.0, 2.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        y32 = y.astype(np.float32)
        base = cv2.GaussianBlur(y32, (0, 0), params["sigma"]).astype(np.float64)
        detail = y - base
        local_std = np.sqrt(
            np.maximum(cv2.GaussianBlur((detail * detail).astype(np.float32), (0, 0), params["sigma"]), 0.0)
        ).astype(np.float64)
        # Damp flat noisy patches (very small detail energy)
        gain_map = params["amount"] * np.clip(local_std / (local_std + 0.02), 0.2, 1.0)
        y_new = np.clip(y + gain_map * detail, 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params


class PercentileNormalizeOperation(M5Operation):
    name = "percentile_normalize"
    category = "contrast"
    display_name = "Percentile Contrast Normalization"

    param_schema = {
        "low_percentile": {"type": "float", "min": 0.0, "max": 10.0, "step": 0.25, "default": 1.0, "label": "Lower Percentile"},
        "high_percentile": {"type": "float", "min": 90.0, "max": 100.0, "step": 0.25, "default": 99.0, "label": "Upper Percentile"},
        "per_channel": {"type": "bool", "default": False, "label": "Independent Channels"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Percentile Clipped Contrast Normalization",
            "formula": "I_out = clip((I - Q_low) / (Q_high - Q_low), 0, 1)",
            "assumptions": "Defaults to luminance scaling so neutral hues stay stable.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lo = validate_finite_float("low_percentile", params.get("low_percentile", 1.0), 0.0, 10.0)
        hi = validate_finite_float("high_percentile", params.get("high_percentile", 99.0), 90.0, 100.0)
        if lo >= hi:
            raise ValueError("low_percentile must be < high_percentile")
        return {"low_percentile": lo, "high_percentile": hi, "per_channel": bool(params.get("per_channel", False))}

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        if params["per_channel"] and norm.ndim == 3:
            out_norm = np.empty_like(norm)
            for c in range(3):
                lo_v = float(np.percentile(norm[..., c], params["low_percentile"]))
                hi_v = float(np.percentile(norm[..., c], params["high_percentile"]))
                out_norm[..., c] = np.clip((norm[..., c] - lo_v) / max(hi_v - lo_v, 1e-4), 0.0, 1.0)
        else:
            y = compute_luminance(norm, fmt.color_space)
            lo_v = float(np.percentile(y, params["low_percentile"]))
            hi_v = float(np.percentile(y, params["high_percentile"]))
            y_new = np.clip((y - lo_v) / max(hi_v - lo_v, 1e-4), 0.0, 1.0)
            out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params


class LocalIlluminationCorrectionOperation(M5Operation):
    name = "local_illumination_correction"
    category = "contrast"
    display_name = "Local Illumination Correction"

    param_schema = {
        "illumination_sigma": {"type": "float", "min": 15.0, "max": 200.0, "step": 5.0, "default": 55.0, "label": "Illumination Smooth Scale"},
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.6, "label": "Correction Strength"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Reflectance-Illumination Quotient Flattening on Luminance",
            "formula": "L = G_sigma * Y; Y_corr = Y * (mean(L) / max(L, 0.05))",
            "assumptions": "Compensates uneven IR spot vignetting or streetlamp falloff; may create edge halos at strong transitions.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "illumination_sigma": validate_finite_float("illumination_sigma", params.get("illumination_sigma", 55.0), 15.0, 200.0),
            "strength": validate_finite_float("strength", params.get("strength", 0.6), 0.0, 1.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        illum = np.maximum(cv2.GaussianBlur(y.astype(np.float32), (0, 0), params["illumination_sigma"]).astype(np.float64), 0.05)
        target_mean = float(np.clip(np.mean(illum), 0.15, 0.75))
        y_flat = np.clip(y * (target_mean / illum), 0.0, 1.0)
        s = params["strength"]
        y_new = np.clip((1.0 - s) * y + s * y_flat, 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            ["Local illumination flattening modifies macro-shading and may introduce mild halos around bright point sources."],
            {"target_mean": round(target_mean, 4)},
        )


class MultiScaleRetinexOperation(M5Operation):
    name = "msr_retinex"
    category = "contrast"
    display_name = "Multi-Scale Retinex (Spec 2.5)"

    param_schema = {
        "sigmas": {"type": "list_float", "default": [15.0, 80.0, 200.0], "label": "Gaussian Scales"},
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.55, "label": "Retinex Blend"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Multi-Scale Luminance Retinex (Spec 2.5)",
            "formula": "R(x) = mean_k [log(Y + eps) - log(G_{sigma_k} * Y + eps)], robustly normalized to [0, 1]",
            "assumptions": "Local enhancement; may amplify dark-region noise and produce halos near high-contrast edges.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        sigmas_raw = params.get("sigmas", [15.0, 80.0, 200.0])
        if not isinstance(sigmas_raw, (list, tuple)) or len(sigmas_raw) == 0:
            raise ValueError("sigmas must be a non-empty list of positive floats")
        sigmas = [validate_finite_float("sigma", s, 2.0, 400.0) for s in sigmas_raw]
        strength = validate_finite_float("strength", params.get("strength", 0.55), 0.0, 1.0)
        return {"sigmas": sigmas, "strength": strength}

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        y32 = y.astype(np.float32)
        eps = 1e-3
        log_y = np.log(np.maximum(y, eps))
        msr = np.zeros_like(y, dtype=np.float64)
        for sigma in params["sigmas"]:
            blur = np.maximum(cv2.GaussianBlur(y32, (0, 0), sigma).astype(np.float64), eps)
            msr += log_y - np.log(blur)
        msr /= float(len(params["sigmas"]))
        lo_v = float(np.percentile(msr, 1.0))
        hi_v = float(np.percentile(msr, 99.0))
        msr_norm = np.clip((msr - lo_v) / max(hi_v - lo_v, 1e-4), 0.0, 1.0)
        s = params["strength"]
        y_new = np.clip((1.0 - s) * y + s * msr_norm, 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            ["Multi-Scale Retinex is a local enhancement and can amplify shadow noise or halos."],
            {"sigmas": params["sigmas"]},
        )
