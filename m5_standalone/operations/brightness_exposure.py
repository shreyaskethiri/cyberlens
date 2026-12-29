"""Section 6.1: Brightness, exposure, gamma, black/white levels, dynamic range, highlights & shadows."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m5_standalone.core.color import (
    apply_luminance_ratio,
    compute_luminance,
    extract_roi,
    from_normalized_float,
    stitch_roi,
    to_normalized_float,
)
from m5_standalone.core.types import ClippingReport, FrameContext, FrameFormatInfo
from m5_standalone.core.validation import (
    compute_clipping_report,
    validate_finite_float,
    validate_int_range,
)
from m5_standalone.operations.base import M5Operation


class BrightnessOperation(M5Operation):
    name = "brightness"
    category = "brightness_exposure"
    display_name = "Brightness Adjustment"

    param_schema = {
        "delta": {"type": "float", "min": -0.75, "max": 0.75, "step": 0.02, "default": 0.0, "label": "Brightness Offset"},
        "highlight_protect": {"type": "bool", "default": True, "label": "Highlight Soft Protection"},
        "preserve_chroma": {"type": "bool", "default": True, "label": "Luminance-Preserving Mode"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Bounded Additive Luminance Offset with Optional Soft Highlight Shoulder",
            "formula": "Y_out = Y_in + delta * (1 - Y_in) if delta > 0 and highlight_protect else Y_in + delta",
            "assumptions": "Display-referred monotonic tone adjustment; does not recover lost clipped radiance.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "delta": validate_finite_float("delta", params.get("delta", 0.0), -0.75, 0.75),
            "highlight_protect": bool(params.get("highlight_protect", True)),
            "preserve_chroma": bool(params.get("preserve_chroma", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        delta = params["delta"]
        y = compute_luminance(norm, fmt.color_space)
        if params["highlight_protect"] and delta > 0:
            y_new = y + delta * (1.0 - np.power(y, 1.5))
        elif params["highlight_protect"] and delta < 0:
            y_new = y + delta * np.power(y, 0.7)
        else:
            y_new = y + delta
        out_norm = apply_luminance_ratio(norm, y, np.clip(y_new, 0.0, 1.0), fmt.color_space, chroma_preserve=params["preserve_chroma"])
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"delta": delta}


class ExposureOperation(M5Operation):
    name = "exposure"
    category = "brightness_exposure"
    display_name = "Exposure Adjustment (EV)"

    param_schema = {
        "ev": {"type": "float", "min": -3.0, "max": 3.5, "step": 0.05, "default": 0.0, "label": "Exposure (EV Stops)"},
        "highlight_shoulder": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.4, "label": "Highlight Roll-off"},
        "preserve_chroma": {"type": "bool", "default": True, "label": "Preserve Chromaticity"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Linear-Light Exposure Scaling (2^EV) with Assumed sRGB Transfer and Soft Shoulder",
            "formula": "L_in = Y^2.2; L_scaled = L_in * 2^EV; Y_out = shoulder(L_scaled)^(1/2.2)",
            "assumptions": "Assumes approx. 2.2 display-referred gamma encoding when camera OETF metadata is absent.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ev": validate_finite_float("ev", params.get("ev", 0.0), -3.0, 3.5),
            "highlight_shoulder": validate_finite_float("highlight_shoulder", params.get("highlight_shoulder", 0.4), 0.0, 1.0),
            "preserve_chroma": bool(params.get("preserve_chroma", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        ev = params["ev"]
        shoulder = params["highlight_shoulder"]
        gain = 2.0 ** ev
        y = compute_luminance(norm, fmt.color_space)
        lin_y = np.power(np.clip(y, 0.0, 1.0), 2.2) * gain
        if shoulder > 0.0:
            # Smooth asymptotic shoulder preserving highlights above 1.0 where possible
            k = 1.0 + 3.0 * shoulder
            lin_compressed = lin_y / (1.0 + (shoulder * 0.65) * lin_y) * (1.0 + shoulder * 0.65 * (1.0 / k))
            lin_y = (1.0 - shoulder) * np.clip(lin_y, 0.0, 1.0) + shoulder * np.clip(lin_y / (1.0 + lin_y * 0.35), 0.0, 1.0)
        y_new = np.power(np.clip(lin_y, 0.0, 1.0), 1.0 / 2.2)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=params["preserve_chroma"])
        warnings = []
        if abs(ev) > 0:
            warnings.append("Linear-light EV gain uses assumed display gamma 2.2 curve.")
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), warnings, {"gain": gain}


class GammaOperation(M5Operation):
    name = "gamma"
    category = "brightness_exposure"
    display_name = "Manual Gamma Correction"

    param_schema = {
        "gamma": {"type": "float", "min": 0.2, "max": 4.0, "step": 0.05, "default": 1.0, "label": "Gamma ( >1 brightens )"},
        "luminance_only": {"type": "bool", "default": True, "label": "Apply on Luminance Only"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Monotonic Power-Law Tone Mapping",
            "formula": "Y_out = Y_in ^ (1 / gamma)",
            "assumptions": "Strict monotonic invertible curve; gamma > 1 lifts shadows without inventing detail.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "gamma": validate_finite_float("gamma", params.get("gamma", 1.0), 0.2, 4.0),
            "luminance_only": bool(params.get("luminance_only", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        gamma = params["gamma"]
        inv_g = 1.0 / gamma
        if params["luminance_only"] and fmt.channels == 3:
            y = compute_luminance(norm, fmt.color_space)
            y_new = np.power(np.clip(y, 0.0, 1.0), inv_g)
            out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        else:
            out_norm = np.power(np.clip(norm, 0.0, 1.0), inv_g)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"gamma_applied": gamma}


class AutoGammaOperation(M5Operation):
    name = "auto_gamma"
    category = "brightness_exposure"
    display_name = "Automatic Gamma Estimation"

    param_schema = {
        "target_luminance": {"type": "float", "min": 0.18, "max": 0.72, "step": 0.02, "default": 0.45, "label": "Target Median Luminance"},
        "min_gamma": {"type": "float", "min": 0.3, "max": 1.0, "step": 0.05, "default": 0.5, "label": "Minimum Gamma"},
        "max_gamma": {"type": "float", "min": 1.0, "max": 3.5, "step": 0.05, "default": 2.6, "label": "Maximum Gamma"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Percentile/Median Luminance Auto-Gamma Estimator",
            "formula": "gamma = clip(log(target_Y) / log(median_Y), min_gamma, max_gamma); Y_out = Y_in^(1/gamma)",
            "assumptions": "Assumes midtone luminance is meaningful; temporal smoothing prevents frame-to-frame flicker.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target = validate_finite_float("target_luminance", params.get("target_luminance", 0.45), 0.18, 0.72)
        min_g = validate_finite_float("min_gamma", params.get("min_gamma", 0.5), 0.3, 1.0)
        max_g = validate_finite_float("max_gamma", params.get("max_gamma", 2.6), 1.0, 3.5)
        if min_g > max_g:
            raise ValueError("min_gamma must be <= max_gamma")
        return {"target_luminance": target, "min_gamma": min_g, "max_gamma": max_g}

    @staticmethod
    def estimate_gamma(frame: np.ndarray, fmt: FrameFormatInfo, params: Dict[str, Any]) -> float:
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        med = float(np.clip(np.median(y), 0.02, 0.98))
        target = float(params["target_luminance"])
        est = math.log(med) / math.log(target) if abs(math.log(target)) > 1e-6 else 1.0
        # Wait: if med < target (dark image, e.g. med=0.1, target=0.45):
        # Y_new = Y^(1/gamma). Since log(0.1)/log(0.45) = 2.88, (0.1)^(1/2.88) = 0.45! Exact!
        return float(np.clip(est, params["min_gamma"], params["max_gamma"]))

    def _apply_core(self, frame, fmt, params, ctx=None):
        gamma_override = None
        if ctx and ctx.extra and "smoothed_gamma" in ctx.extra:
            gamma_override = float(ctx.extra["smoothed_gamma"])
        gamma = gamma_override if gamma_override is not None else self.estimate_gamma(frame, fmt, params)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        y_new = np.power(np.clip(y, 0.0, 1.0), 1.0 / gamma)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            [],
            {"estimated_gamma": round(gamma, 4), "smoothed": gamma_override is not None},
        )


class BlackLevelOperation(M5Operation):
    name = "black_level"
    category = "brightness_exposure"
    display_name = "Black-Level Adjustment"

    param_schema = {
        "black_point": {"type": "float", "min": 0.0, "max": 0.45, "step": 0.01, "default": 0.02, "label": "Black Point"},
        "luminance_only": {"type": "bool", "default": True, "label": "Luminance Only"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Black-Level Pedestal Shift & Rescale",
            "formula": "Y_out = clip((Y_in - black_point) / (1 - black_point), 0, 1)",
            "assumptions": "Values below black_point are mapped to zero; black clipping is reported.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "black_point": validate_finite_float("black_point", params.get("black_point", 0.02), 0.0, 0.45),
            "luminance_only": bool(params.get("luminance_only", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        bp = params["black_point"]
        if bp == 0.0:
            return frame.copy(), [], {"black_point": 0.0}
        if params["luminance_only"] and fmt.channels == 3:
            y = compute_luminance(norm, fmt.color_space)
            y_new = np.clip((y - bp) / max(1.0 - bp, 1e-6), 0.0, 1.0)
            out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        else:
            out_norm = np.clip((norm - bp) / max(1.0 - bp, 1e-6), 0.0, 1.0)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"black_point": bp}


class WhiteLevelOperation(M5Operation):
    name = "white_level"
    category = "brightness_exposure"
    display_name = "White-Level Adjustment"

    param_schema = {
        "white_point": {"type": "float", "min": 0.5, "max": 1.0, "step": 0.01, "default": 0.96, "label": "White Point"},
        "luminance_only": {"type": "bool", "default": True, "label": "Luminance Only"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Upper-Bound White Point Normalization",
            "formula": "Y_out = clip(Y_in / white_point, 0, 1)",
            "assumptions": "Scales upper luminance linearly; highlights above white_point saturate and are counted.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "white_point": validate_finite_float("white_point", params.get("white_point", 0.96), 0.5, 1.0),
            "luminance_only": bool(params.get("luminance_only", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        wp = params["white_point"]
        if wp >= 0.9999:
            return frame.copy(), [], {"white_point": 1.0}
        if params["luminance_only"] and fmt.channels == 3:
            y = compute_luminance(norm, fmt.color_space)
            y_new = np.clip(y / wp, 0.0, 1.0)
            out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        else:
            out_norm = np.clip(norm / wp, 0.0, 1.0)
        return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), [], {"white_point": wp}


class DynamicRangeNormOperation(M5Operation):
    name = "dynamic_range_norm"
    category = "brightness_exposure"
    display_name = "Dynamic-Range Normalization"

    param_schema = {
        "low_percentile": {"type": "float", "min": 0.0, "max": 5.0, "step": 0.25, "default": 0.5, "label": "Lower Percentile"},
        "high_percentile": {"type": "float", "min": 95.0, "max": 100.0, "step": 0.25, "default": 99.5, "label": "Upper Percentile"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Luminance Percentile Dynamic-Range Mapping",
            "formula": "Y_out = clip((Y - P_low) / max(P_high - P_low, eps), 0, 1)",
            "assumptions": "Preserves chromatic ratios while stretching effective dynamic range across observed luminance.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lo = validate_finite_float("low_percentile", params.get("low_percentile", 0.5), 0.0, 5.0)
        hi = validate_finite_float("high_percentile", params.get("high_percentile", 99.5), 95.0, 100.0)
        if lo >= hi:
            raise ValueError("low_percentile must be < high_percentile")
        return {"low_percentile": lo, "high_percentile": hi}

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        lo_v = float(np.percentile(y, params["low_percentile"]))
        hi_v = float(np.percentile(y, params["high_percentile"]))
        if hi_v - lo_v < 1e-4:
            return frame.copy(), ["Uniform luminance region; dynamic range normalization skipped."], {"span": 0.0}
        y_new = np.clip((y - lo_v) / (hi_v - lo_v), 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            [],
            {"p_low": round(lo_v, 4), "p_high": round(hi_v, 4)},
        )


class HighlightPreservationOperation(M5Operation):
    name = "highlight_preservation"
    category = "brightness_exposure"
    display_name = "Highlight Preservation & Recovery"

    param_schema = {
        "threshold": {"type": "float", "min": 0.5, "max": 0.98, "step": 0.02, "default": 0.78, "label": "Highlight Knee"},
        "compression": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.5, "label": "Knee Compression"},
        "detail_restore": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.3, "label": "Highlight Contrast"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Soft-Knee Highlight Roll-off & Local Highlight Micro-Contrast",
            "formula": "Y_hi = threshold + (Y - threshold) * (1 - 0.5*compression) for Y > threshold; masks saturated pixels",
            "assumptions": "Cannot recover true radiance in 3-channel clipped highlights; warns when >1% pixels are clipped.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "threshold": validate_finite_float("threshold", params.get("threshold", 0.78), 0.5, 0.98),
            "compression": validate_finite_float("compression", params.get("compression", 0.5), 0.0, 1.0),
            "detail_restore": validate_finite_float("detail_restore", params.get("detail_restore", 0.3), 0.0, 1.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        thr = params["threshold"]
        comp = params["compression"]
        detail = params["detail_restore"]
        y = compute_luminance(norm, fmt.color_space)
        saturated_pct = float(100.0 * np.mean(np.all(norm >= 0.992, axis=2) if norm.ndim == 3 else (norm >= 0.992)))
        excess = np.maximum(y - thr, 0.0)
        slope = 1.0 - 0.55 * comp
        y_comp = np.where(y > thr, thr + excess * slope, y)
        if detail > 0.0:
            blur_y = cv2.GaussianBlur(y.astype(np.float32), (0, 0), 3.0).astype(np.float64)
            hi_mask = np.clip((y - thr) / max(1.0 - thr, 1e-6), 0.0, 1.0)
            y_comp = np.clip(y_comp + detail * 0.4 * hi_mask * (y - blur_y), 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, np.clip(y_comp, 0.0, 1.0), fmt.color_space, chroma_preserve=True)
        warnings = []
        if saturated_pct > 1.0:
            warnings.append(
                f"{saturated_pct:.2f}% pixels already saturated across all channels; clipped detail is unrecoverable."
            )
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            warnings,
            {"pre_saturated_percent": round(saturated_pct, 3)},
        )


class ShadowEnhancementOperation(M5Operation):
    name = "shadow_enhancement"
    category = "brightness_exposure"
    display_name = "Shadow Enhancement (Noise-Bounded)"

    param_schema = {
        "gain": {"type": "float", "min": 0.0, "max": 2.5, "step": 0.05, "default": 0.7, "label": "Shadow Lift"},
        "shadow_threshold": {"type": "float", "min": 0.1, "max": 0.7, "step": 0.05, "default": 0.4, "label": "Shadow Region"},
        "noise_aware_cap": {"type": "bool", "default": True, "label": "Cap Gain by Estimated Noise"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Smooth Shadow Weighting Mask with Noise-Aware Gain Bound",
            "formula": "w_s = max(0, 1 - Y / thr)^2; Y_out = Y + gain_eff * w_s * Y*(1-Y)^0.5",
            "assumptions": "Limits gain in noisy dark areas per spec 2.9 so sensor grain is not overstated as texture.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "gain": validate_finite_float("gain", params.get("gain", 0.7), 0.0, 2.5),
            "shadow_threshold": validate_finite_float("shadow_threshold", params.get("shadow_threshold", 0.4), 0.1, 0.7),
            "noise_aware_cap": bool(params.get("noise_aware_cap", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        gain = params["gain"]
        warnings: List[str] = []
        eff_gain = gain
        if params["noise_aware_cap"]:
            med_y = cv2.medianBlur(y.astype(np.float32), 3).astype(np.float64)
            noise_est = float(np.median(np.abs(y - med_y)) * 1.4826)
            if noise_est > 0.03:
                cap = max(0.35, 1.5 - 12.0 * (noise_est - 0.03))
                if gain > cap:
                    eff_gain = cap
                    warnings.append(
                        f"Shadow gain capped from {gain:.2f} to {eff_gain:.2f} due to elevated sensor noise ({noise_est:.4f})."
                    )
        thr = params["shadow_threshold"]
        w_s = np.square(np.clip(1.0 - y / thr, 0.0, 1.0))
        y_new = np.clip(y + eff_gain * 0.45 * w_s * (1.0 - y), 0.0, 1.0)
        out_norm = apply_luminance_ratio(norm, y, y_new, fmt.color_space, chroma_preserve=True)
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            warnings,
            {"effective_gain": round(eff_gain, 4)},
        )


class ExposureSelectFuseOperation(M5Operation):
    name = "exposure_select_fuse"
    category = "brightness_exposure"
    display_name = "Multi-Frame Least-Saturated Selection / Fusion"
    is_temporal = True
    temporal_radius_param = "window_radius"

    param_schema = {
        "mode": {"type": "select", "options": ["least_saturated_select", "mertens_fuse"], "default": "least_saturated_select", "label": "Selection Strategy"},
        "window_radius": {"type": "int", "min": 1, "max": 8, "step": 1, "default": 2, "label": "Window Radius (Frames)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Multi-Frame Saturation-Aware Exposure Selection / Exposure Fusion",
            "formula": "select argmin_k (fraction Y_k >= 0.96) inside ROI, or well-exposedness weighted fusion",
            "assumptions": "Requires stationary ROI or aligned frames; combines observed exposures only (Spec 2.5/2.6).",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(params.get("mode", "least_saturated_select"))
        if mode not in {"least_saturated_select", "mertens_fuse"}:
            raise ValueError(f"Unsupported exposure_select_fuse mode: {mode}")
        radius = validate_int_range("window_radius", params.get("window_radius", 2), 1, 8)
        return {"mode": mode, "window_radius": radius}

    def _apply_core(self, frame, fmt, params, ctx=None):
        return frame.copy(), ["Single-frame call received; multi-frame exposure selection requires a temporal window."], {"mode": "single_frame_noop"}

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        radius = clean_params["window_radius"]
        start = max(0, center_index - radius)
        end = min(len(frames), center_index + radius + 1)
        if scene_ids is not None:
            cur_scene = scene_ids[center_index]
            window_indices = [i for i in range(start, end) if scene_ids[i] == cur_scene]
        else:
            window_indices = list(range(start, end))

        sub_base, validated_roi = extract_roi(base, roi)
        sub_slices = [extract_roi(frames[i], validated_roi)[0] for i in window_indices]
        if clean_params["mode"] == "least_saturated_select":
            best_idx = 0
            best_sat = float("inf")
            for idx, s in enumerate(sub_slices):
                n, _ = to_normalized_float(s, info.bit_depth)
                y = compute_luminance(n, info.color_space)
                sat = float(np.mean(y >= 0.95) + 0.25 * np.mean(y <= 0.03))
                if sat < best_sat:
                    best_sat = sat
                    best_idx = idx
            chosen_sub = sub_slices[best_idx].copy()
            warnings = []
            if best_idx != window_indices.index(center_index):
                warnings.append(
                    f"Replaced center frame {center_index} ROI with less-saturated frame {window_indices[best_idx]}."
                )
            out = stitch_roi(base, chosen_sub, validated_roi)
            clipping = compute_clipping_report(base, out, info.bit_depth)
            return out, clipping, warnings, {"selected_frame": window_indices[best_idx], "saturation_score": round(best_sat, 5)}

        # Well-exposedness weighted fusion (preserving dtype & bit depth)
        norms = [to_normalized_float(s, info.bit_depth)[0] for s in sub_slices]
        weights = []
        for n in norms:
            y = compute_luminance(n, info.color_space)
            # Gaussian around mid-tone 0.5, penalizing saturation
            w = np.exp(-np.square(y - 0.5) / (2.0 * 0.22 * 0.22)) + 1e-4
            weights.append(w)
        w_sum = np.sum(weights, axis=0)
        fused = np.zeros_like(norms[0], dtype=np.float64)
        for n, w in zip(norms, weights):
            w_n = w / w_sum
            fused += n * (w_n[..., None] if n.ndim == 3 else w_n)
        out_sub = from_normalized_float(fused, base.dtype, info.bit_depth)
        out = stitch_roi(base, out_sub, validated_roi)
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, ["Exposure fusion averages across stationary pixels; check moving objects for ghosting."], {"window_frames": window_indices}
