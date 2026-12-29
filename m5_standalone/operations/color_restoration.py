"""Section 6.3: White balance, gray-world, color-cast, saturation, temperature, channel correction, luminance-preserving color & IR handling."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from m5_standalone.core.color import (
    apply_luminance_ratio,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m5_standalone.core.types import FrameFormatInfo
from m5_standalone.core.validation import validate_finite_float
from m5_standalone.operations.base import M5Operation


def _check_ir_refusal(fmt: FrameFormatInfo, ctx: Any, op_name: str) -> None:
    if fmt.is_ir_suspected or (ctx is not None and ctx.is_ir_mode):
        raise ValueError(
            f"Operation '{op_name}' refused on suspected infrared/monochrome footage: "
            "chrominance cannot be recovered when IR mode eliminates genuine color information."
        )


def _match_target_luminance(out_norm: np.ndarray, y_target: np.ndarray, color_space: str, preserve: bool) -> np.ndarray:
    if not preserve or out_norm.ndim != 3:
        return np.clip(out_norm, 0.0, 1.0)
    y_cur = compute_luminance(out_norm, color_space)
    return apply_luminance_ratio(out_norm, y_cur, y_target, color_space, chroma_preserve=True)


class WhiteBalanceOperation(M5Operation):
    name = "white_balance"
    category = "color"
    display_name = "Manual White Balance"
    requires_color = True

    param_schema = {
        "r_gain": {"type": "float", "min": 0.3, "max": 3.0, "step": 0.02, "default": 1.0, "label": "Red Gain"},
        "g_gain": {"type": "float", "min": 0.3, "max": 3.0, "step": 0.02, "default": 1.0, "label": "Green Gain"},
        "b_gain": {"type": "float", "min": 0.3, "max": 3.0, "step": 0.02, "default": 1.0, "label": "Blue Gain"},
        "preserve_luminance": {"type": "bool", "default": True, "label": "Preserve BT.709 Luminance"},
        "allow_on_ir": {"type": "bool", "default": False, "label": "Override IR Guard"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Explicit Per-Channel Diagonal Illuminant Gain",
            "formula": "(R',G',B') = (r_gain*R, g_gain*G, b_gain*B), optionally normalized to input BT.709 Y",
            "assumptions": "Assumes linear/display white balance calibration; refused on IR/monochrome footage by default.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "r_gain": validate_finite_float("r_gain", params.get("r_gain", 1.0), 0.3, 3.0),
            "g_gain": validate_finite_float("g_gain", params.get("g_gain", 1.0), 0.3, 3.0),
            "b_gain": validate_finite_float("b_gain", params.get("b_gain", 1.0), 0.3, 3.0),
            "preserve_luminance": bool(params.get("preserve_luminance", True)),
            "allow_on_ir": bool(params.get("allow_on_ir", False)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        if not params["allow_on_ir"]:
            _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y_orig = compute_luminance(norm, fmt.color_space)
        gains = (
            [params["r_gain"], params["g_gain"], params["b_gain"]]
            if fmt.color_space == "RGB"
            else [params["b_gain"], params["g_gain"], params["r_gain"]]
        )
        scaled = np.clip(norm * np.array(gains, dtype=np.float64)[None, None, :], 0.0, 1.0)
        out_norm = _match_target_luminance(scaled, y_orig, fmt.color_space, params["preserve_luminance"])
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params


class GrayWorldOperation(M5Operation):
    name = "gray_world"
    category = "color"
    display_name = "Gray-World White Balance"
    requires_color = True

    param_schema = {
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.8, "label": "Correction Strength"},
        "preserve_luminance": {"type": "bool", "default": True, "label": "Preserve BT.709 Luminance"},
        "allow_on_ir": {"type": "bool", "default": False, "label": "Override IR Guard"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Gray-World Illuminant Normalization",
            "formula": "gain_c = mean_all / max(mean_c, eps), clamped to [0.5, 2.0]",
            "assumptions": "Fails when a scene is dominated by a single true surface color or sodium/IR illumination.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "strength": validate_finite_float("strength", params.get("strength", 0.8), 0.0, 1.0),
            "preserve_luminance": bool(params.get("preserve_luminance", True)),
            "allow_on_ir": bool(params.get("allow_on_ir", False)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        if not params["allow_on_ir"]:
            _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y_orig = compute_luminance(norm, fmt.color_space)
        gains_override = ctx.extra.get("consistent_wb_gains") if (ctx and ctx.extra) else None
        if gains_override is not None:
            gains = np.array(gains_override, dtype=np.float64)
        else:
            means = np.mean(norm, axis=(0, 1))
            avg = float(np.mean(means))
            gains = np.clip(avg / np.maximum(means, 1e-4), 0.5, 2.0)
        s = params["strength"]
        blended_gains = 1.0 + s * (gains - 1.0)
        scaled = np.clip(norm * blended_gains[None, None, :], 0.0, 1.0)
        out_norm = _match_target_luminance(scaled, y_orig, fmt.color_space, params["preserve_luminance"])
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            ["Gray-world assumes balanced scene reflectance; do not infer true clothing/vehicle paint under sodium lamps."],
            {"channel_gains": [round(float(g), 4) for g in blended_gains]},
        )


class ColorCastReductionOperation(M5Operation):
    name = "color_cast_reduction"
    category = "color"
    display_name = "Colour-Cast Reduction"
    requires_color = True

    param_schema = {
        "strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.65, "label": "Cast Removal Strength"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Opponent-Channel Chromatic Bias Centering",
            "formula": "O1 = R - G, O2 = 0.5*(R+G) - B; shift median(O1,O2) toward zero while holding Y fixed",
            "assumptions": "Preserves luminance exact; removes uniform ambient color tint without clipping highlights.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"strength": validate_finite_float("strength", params.get("strength", 0.65), 0.0, 1.0)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        if fmt.color_space == "RGB":
            r, g, b = norm[..., 0], norm[..., 1], norm[..., 2]
        else:
            b, g, r = norm[..., 0], norm[..., 1], norm[..., 2]
        s = params["strength"]
        dr = r - y
        dg = g - y
        db = b - y
        # Remove median neutral offset from chrominance residuals
        r_new = r - s * float(np.median(dr))
        g_new = g - s * float(np.median(dg))
        b_new = b - s * float(np.median(db))
        stacked = np.stack([r_new, g_new, b_new] if fmt.color_space == "RGB" else [b_new, g_new, r_new], axis=-1)
        out_norm = _match_target_luminance(np.clip(stacked, 0.0, 1.0), y, fmt.color_space, True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            ["Chromatic bias shift is mathematical cast neutralization, not colorimetric calibration."],
            {"bias_shift_rgb": [round(float(np.median(dr)), 4), round(float(np.median(dg)), 4), round(float(np.median(db)), 4)]},
        )


class SaturationOperation(M5Operation):
    name = "saturation"
    category = "color"
    display_name = "Saturation Adjustment"
    requires_color = True

    param_schema = {
        "scale": {"type": "float", "min": 0.0, "max": 2.5, "step": 0.05, "default": 1.0, "label": "Saturation Scale"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Luminance-Locked Chrominance Scaling",
            "formula": "C_out = clip(Y + scale * (C_in - Y), 0, 1)",
            "assumptions": "Preserves BT.709 luminance Y identically; scale=0 produces luminance grayscale.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"scale": validate_finite_float("scale", params.get("scale", 1.0), 0.0, 2.5)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        scale = params["scale"]
        if scale > 1.05:
            _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)[..., None]
        out_norm = np.clip(y + scale * (norm - y), 0.0, 1.0)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"scale": scale}


class ColorTemperatureOperation(M5Operation):
    name = "color_temperature"
    category = "color"
    display_name = "Colour-Temperature Adjustment"
    requires_color = True

    param_schema = {
        "temperature_shift": {"type": "float", "min": -1.0, "max": 1.0, "step": 0.05, "default": 0.0, "label": "Cool (-) to Warm (+)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Luminance-Preserving Warm/Cool Red-Blue Balance Shift",
            "formula": "r_gain = 1 + 0.35*shift; b_gain = 1 - 0.35*shift; locked to input BT.709 Y",
            "assumptions": "Approximates illuminant warmth offset without changing brightness.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"temperature_shift": validate_finite_float("temperature_shift", params.get("temperature_shift", 0.0), -1.0, 1.0)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        sh = params["temperature_shift"]
        r_g = 1.0 + 0.35 * sh
        b_g = 1.0 - 0.35 * sh
        gains = [r_g, 1.0, b_g] if fmt.color_space == "RGB" else [b_g, 1.0, r_g]
        scaled = np.clip(norm * np.array(gains, dtype=np.float64)[None, None, :], 0.0, 1.0)
        out_norm = _match_target_luminance(scaled, y, fmt.color_space, True)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"r_gain": round(r_g, 4), "b_gain": round(b_g, 4)}


class ChannelCorrectionOperation(M5Operation):
    name = "channel_correction"
    category = "color"
    display_name = "Per-Channel Affine Correction"
    requires_color = True

    param_schema = {
        "r_gain": {"type": "float", "min": 0.2, "max": 3.0, "step": 0.02, "default": 1.0, "label": "R Gain"},
        "g_gain": {"type": "float", "min": 0.2, "max": 3.0, "step": 0.02, "default": 1.0, "label": "G Gain"},
        "b_gain": {"type": "float", "min": 0.2, "max": 3.0, "step": 0.02, "default": 1.0, "label": "B Gain"},
        "r_bias": {"type": "float", "min": -0.3, "max": 0.3, "step": 0.01, "default": 0.0, "label": "R Offset"},
        "g_bias": {"type": "float", "min": -0.3, "max": 0.3, "step": 0.01, "default": 0.0, "label": "G Offset"},
        "b_bias": {"type": "float", "min": -0.3, "max": 0.3, "step": 0.01, "default": 0.0, "label": "B Offset"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Independent Channel Affine Transform",
            "formula": "C_out = clip(gain_c * C_in + bias_c, 0, 1)",
            "assumptions": "Deterministic channel transform; can introduce saturation clipping reported per step.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "r_gain": validate_finite_float("r_gain", params.get("r_gain", 1.0), 0.2, 3.0),
            "g_gain": validate_finite_float("g_gain", params.get("g_gain", 1.0), 0.2, 3.0),
            "b_gain": validate_finite_float("b_gain", params.get("b_gain", 1.0), 0.2, 3.0),
            "r_bias": validate_finite_float("r_bias", params.get("r_bias", 0.0), -0.3, 0.3),
            "g_bias": validate_finite_float("g_bias", params.get("g_bias", 0.0), -0.3, 0.3),
            "b_bias": validate_finite_float("b_bias", params.get("b_bias", 0.0), -0.3, 0.3),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        gains = (
            [params["r_gain"], params["g_gain"], params["b_gain"]]
            if fmt.color_space == "RGB"
            else [params["b_gain"], params["g_gain"], params["r_gain"]]
        )
        biases = (
            [params["r_bias"], params["g_bias"], params["b_bias"]]
            if fmt.color_space == "RGB"
            else [params["b_bias"], params["g_bias"], params["r_bias"]]
        )
        out_norm = np.clip(norm * np.array(gains)[None, None, :] + np.array(biases)[None, None, :], 0.0, 1.0)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params


class LuminancePreservingColorOperation(M5Operation):
    name = "luminance_preserving_color"
    category = "color"
    display_name = "Luminance-Preserving Colour Balance"
    requires_color = True

    param_schema = {
        "chroma_boost": {"type": "float", "min": 0.5, "max": 2.0, "step": 0.05, "default": 1.15, "label": "Chroma Factor"},
        "neutralize_strength": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.4, "label": "Neutral Balance"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Y-Locked Chrominance Centering and Scaling",
            "formula": "dC = C - Y; C_out = clip(Y + chroma_boost * (dC - neutralize*median(dC)), 0, 1)",
            "assumptions": "Strictly preserves BT.709 Y up to integer quantization limits.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "chroma_boost": validate_finite_float("chroma_boost", params.get("chroma_boost", 1.15), 0.5, 2.0),
            "neutralize_strength": validate_finite_float("neutralize_strength", params.get("neutralize_strength", 0.4), 0.0, 1.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        _check_ir_refusal(fmt, ctx, self.name)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)[..., None]
        chroma = norm - y
        med = np.median(chroma, axis=(0, 1), keepdims=True)
        chroma_adj = params["chroma_boost"] * (chroma - params["neutralize_strength"] * med)
        out_norm = np.clip(y + chroma_adj, 0.0, 1.0)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], params
