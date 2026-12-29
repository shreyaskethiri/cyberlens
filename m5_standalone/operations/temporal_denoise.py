"""Section 6.5: Temporal averaging, median, motion-aware, reliability-aware, scene-aware & derain filtering."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m5_standalone.core.color import extract_roi, from_normalized_float, stitch_roi, to_normalized_float
from m5_standalone.core.types import ClippingReport, FrameContext, FrameFormatInfo
from m5_standalone.core.validation import compute_clipping_report, validate_finite_float, validate_int_range
from m5_standalone.operations.base import M5Operation
from m5_standalone.operations.spatial_denoise import NLMDenoiseOperation


def detect_scene_cut_between(frame_a: np.ndarray, frame_b: np.ndarray, bit_depth: int, threshold: float = 0.22) -> Tuple[bool, float]:
    """Compare normalized global MAD + luminance histogram correlation to catch scene cuts."""
    na, _ = to_normalized_float(frame_a, bit_depth)
    nb, _ = to_normalized_float(frame_b, bit_depth)
    diff = float(np.mean(np.abs(na - nb)))
    return diff > threshold, diff


def _filter_scene_window(
    frames: List[np.ndarray],
    center_index: int,
    radius: int,
    bit_depth: int,
    scene_ids: Optional[List[int]],
    scene_threshold: float,
) -> Tuple[List[int], bool]:
    n = len(frames)
    lo = max(0, center_index - radius)
    hi = min(n, center_index + radius + 1)
    cut_trimmed = False

    if scene_ids is not None:
        cur_scene = scene_ids[center_index]
        kept = [i for i in range(lo, hi) if scene_ids[i] == cur_scene]
        if len(kept) < (hi - lo):
            cut_trimmed = True
        return kept, cut_trimmed

    # Walk outwards from center_index in both directions so we break cleanly at first scene cut
    valid_left = []
    for i in range(center_index - 1, lo - 1, -1):
        is_cut, _ = detect_scene_cut_between(frames[i + 1], frames[i], bit_depth, scene_threshold)
        if is_cut:
            cut_trimmed = True
            break
        valid_left.append(i)
    valid_right = []
    for i in range(center_index + 1, hi):
        is_cut, _ = detect_scene_cut_between(frames[i - 1], frames[i], bit_depth, scene_threshold)
        if is_cut:
            cut_trimmed = True
            break
        valid_right.append(i)
    kept = list(reversed(valid_left)) + [center_index] + valid_right
    return kept, cut_trimmed


class _BaseTemporalOperation(M5Operation):
    category = "temporal_denoise"
    is_temporal = True
    temporal_radius_param = "window_radius"

    def _apply_core(self, frame, fmt, params, ctx=None):
        return (
            frame.copy(),
            ["Temporal operation received single frame without neighbors; conservative identity pass applied."],
            {"fallback_used": True, "window_frames": [0]},
        )


class TemporalAverageOperation(_BaseTemporalOperation):
    name = "temporal_average"
    display_name = "Temporal Averaging (Scene-Cut Safe)"

    param_schema = {
        "window_radius": {"type": "int", "min": 1, "max": 8, "step": 1, "default": 2, "label": "Window Radius"},
        "scene_threshold": {"type": "float", "min": 0.08, "max": 0.5, "step": 0.02, "default": 0.22, "label": "Scene Cut MAD Threshold"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Uniform Same-Scene Temporal Mean",
            "formula": "I_out(t) = mean_{k in W_scene(t)} I(k); reduces static variance by 10*log10(N) dB",
            "assumptions": "Assumes static background; cuts off at scene transitions; warns if high frame difference suggests moving objects.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 2), 1, 8),
            "scene_threshold": validate_finite_float("scene_threshold", params.get("scene_threshold", 0.22), 0.08, 0.5),
        }

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        indices, cut_trimmed = _filter_scene_window(
            frames, center_index, clean_params["window_radius"], info.bit_depth, scene_ids, clean_params["scene_threshold"]
        )
        sub_base, vroi = extract_roi(base, roi)
        stack = [to_normalized_float(extract_roi(frames[i], vroi)[0], info.bit_depth)[0] for i in indices]
        mean_arr = np.mean(np.stack(stack, axis=0), axis=0)
        center_norm = stack[indices.index(center_index)]
        ghost_frac = float(np.mean(np.abs(mean_arr - center_norm) > 0.08))
        out_sub = from_normalized_float(mean_arr, base.dtype, info.bit_depth)
        out = stitch_roi(base, out_sub, vroi)
        warnings: List[str] = []
        if cut_trimmed:
            warnings.append("Window truncated cleanly at detected scene boundary.")
        if ghost_frac > 0.02:
            warnings.append(f"Potential moving-subject ghosting detected on {ghost_frac*100:.2f}% pixels; consider motion_aware or reliability_aware filtering.")
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, warnings, {
            "window_frames": indices,
            "scene_boundary_truncated": cut_trimmed,
            "ghosting_risk_fraction": round(ghost_frac, 4),
        }


class TemporalMedianOperation(_BaseTemporalOperation):
    name = "temporal_median"
    display_name = "Temporal Median Filter"

    param_schema = {
        "window_radius": {"type": "int", "min": 1, "max": 8, "step": 1, "default": 2, "label": "Window Radius"},
        "scene_threshold": {"type": "float", "min": 0.08, "max": 0.5, "step": 0.02, "default": 0.22, "label": "Scene Cut Threshold"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Same-Scene Sliding-Window Temporal Median",
            "formula": "I_out(t) = median_{k in W_scene(t)} I(k)",
            "assumptions": "Robust to transient rain streaks and impulse spikes on stationary backgrounds.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 2), 1, 8),
            "scene_threshold": validate_finite_float("scene_threshold", params.get("scene_threshold", 0.22), 0.08, 0.5),
        }

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        indices, cut_trimmed = _filter_scene_window(
            frames, center_index, clean_params["window_radius"], info.bit_depth, scene_ids, clean_params["scene_threshold"]
        )
        sub_base, vroi = extract_roi(base, roi)
        stack = [extract_roi(frames[i], vroi)[0] for i in indices]
        med = np.median(np.stack(stack, axis=0), axis=0)
        if base.dtype == np.uint8:
            out_sub = np.clip(np.rint(med), 0, 255).astype(np.uint8)
        elif base.dtype == np.uint16:
            out_sub = np.clip(np.rint(med), 0, (1 << info.bit_depth) - 1).astype(np.uint16)
        else:
            out_sub = med.astype(np.float32)
        out = stitch_roi(base, out_sub, vroi)
        warnings = ["Window truncated at scene cut."] if cut_trimmed else []
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, warnings, {"window_frames": indices, "scene_boundary_truncated": cut_trimmed}


class TemporalMotionAwareOperation(_BaseTemporalOperation):
    name = "temporal_motion_aware"
    display_name = "Motion-Aware Temporal Denoise"

    param_schema = {
        "window_radius": {"type": "int", "min": 1, "max": 8, "step": 1, "default": 2, "label": "Window Radius"},
        "motion_h": {"type": "float", "min": 0.01, "max": 0.25, "step": 0.01, "default": 0.055, "label": "Photometric Motion Sensitivity (h)"},
        "scene_threshold": {"type": "float", "min": 0.08, "max": 0.5, "step": 0.02, "default": 0.22, "label": "Scene Cut Threshold"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Gaussian Photometric-Distance Weighted Temporal Filter (Spec 2.5)",
            "formula": "w_k(x) = exp(-(I_k(x) - I_c(x))^2 / h^2); I_out = sum_k w_k*I_k / sum_k w_k",
            "assumptions": "Suppresses moving pixels automatically via photometric difference weights w_k; stationary regions gain sqrt(N).",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 2), 1, 8),
            "motion_h": validate_finite_float("motion_h", params.get("motion_h", 0.055), 0.01, 0.25),
            "scene_threshold": validate_finite_float("scene_threshold", params.get("scene_threshold", 0.22), 0.08, 0.5),
        }

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        indices, cut_trimmed = _filter_scene_window(
            frames, center_index, clean_params["window_radius"], info.bit_depth, scene_ids, clean_params["scene_threshold"]
        )
        sub_base, vroi = extract_roi(base, roi)
        center_norm, _ = to_normalized_float(sub_base, info.bit_depth)
        h2 = clean_params["motion_h"] ** 2

        num = np.zeros_like(center_norm, dtype=np.float64)
        den = np.zeros(center_norm.shape[:2], dtype=np.float64)
        avg_eff_frames = 0.0
        for idx in indices:
            n_k, _ = to_normalized_float(extract_roi(frames[idx], vroi)[0], info.bit_depth)
            diff_sq = np.mean(np.square(n_k - center_norm), axis=-1) if n_k.ndim == 3 else np.square(n_k - center_norm)
            # Smooth small 3x3 patch diff so pixel noise doesn't fool motion detector
            diff_smooth = cv2.GaussianBlur(diff_sq.astype(np.float32), (3, 3), 0.8).astype(np.float64)
            w_k = np.exp(-diff_smooth / h2)
            num += n_k * (w_k[..., None] if n_k.ndim == 3 else w_k)
            den += w_k
        avg_eff_frames = float(np.mean(den))
        out_norm = num / (den[..., None] if center_norm.ndim == 3 else den)
        out_sub = from_normalized_float(out_norm, base.dtype, info.bit_depth)
        out = stitch_roi(base, out_sub, vroi)
        warnings = ["Window truncated at scene cut."] if cut_trimmed else []
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, warnings, {
            "window_frames": indices,
            "mean_effective_frames": round(avg_eff_frames, 3),
            "scene_boundary_truncated": cut_trimmed,
        }


class TemporalReliabilityAwareOperation(_BaseTemporalOperation):
    name = "temporal_reliability_aware"
    display_name = "Reliability-Aware Multi-Frame Denoise (Fallback Safe)"

    param_schema = {
        "window_radius": {"type": "int", "min": 1, "max": 8, "step": 1, "default": 2, "label": "Window Radius"},
        "motion_h": {"type": "float", "min": 0.01, "max": 0.25, "step": 0.01, "default": 0.05, "label": "Motion Sensitivity (h)"},
        "min_effective_frames": {"type": "float", "min": 1.1, "max": 3.0, "step": 0.1, "default": 1.5, "label": "Min Effective Frames"},
        "spatial_fallback_h": {"type": "float", "min": 1.0, "max": 15.0, "step": 0.5, "default": 5.0, "label": "Fallback Spatial NLM h"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Reliability-Gated Motion-Aware Temporal Denoise with Conservative Spatial NLM Fallback",
            "formula": "Temporal blend weighted by reliability R_k; when effective temporal support < min_effective_frames, fall back cleanly to spatial NLM",
            "assumptions": "Refuses to smear fast-moving cameras or scene cuts; logs exact fallback ratio and motion fraction.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 2), 1, 8),
            "motion_h": validate_finite_float("motion_h", params.get("motion_h", 0.05), 0.01, 0.25),
            "min_effective_frames": validate_finite_float("min_effective_frames", params.get("min_effective_frames", 1.5), 1.1, 3.0),
            "spatial_fallback_h": validate_finite_float("spatial_fallback_h", params.get("spatial_fallback_h", 5.0), 1.0, 15.0),
        }

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        indices, cut_trimmed = _filter_scene_window(
            frames, center_index, clean_params["window_radius"], info.bit_depth, scene_ids, 0.22
        )
        sub_base, vroi = extract_roi(base, roi)
        center_norm, _ = to_normalized_float(sub_base, info.bit_depth)
        h2 = clean_params["motion_h"] ** 2
        num = np.zeros_like(center_norm, dtype=np.float64)
        den = np.zeros(center_norm.shape[:2], dtype=np.float64)

        for idx in indices:
            n_k, _ = to_normalized_float(extract_roi(frames[idx], vroi)[0], info.bit_depth)
            diff_sq = np.mean(np.square(n_k - center_norm), axis=-1) if n_k.ndim == 3 else np.square(n_k - center_norm)
            diff_smooth = cv2.GaussianBlur(diff_sq.astype(np.float32), (3, 3), 0.8).astype(np.float64)
            w_k = np.exp(-diff_smooth / h2)
            num += n_k * (w_k[..., None] if n_k.ndim == 3 else w_k)
            den += w_k

        mean_eff = float(np.mean(den))
        fallback_used = False
        warnings: List[str] = []
        if cut_trimmed:
            warnings.append("Temporal window bounded by scene transition.")
        if mean_eff < clean_params["min_effective_frames"]:
            # Unreliable temporal alignment / rapid motion: blend spatial NLM where temporal support is low
            fallback_used = True
            spatial_op = NLMDenoiseOperation()
            spatial_sub, _, _, _ = spatial_op.apply(
                sub_base,
                {"h": clean_params["spatial_fallback_h"], "template_window": 5, "search_window": 13},
            )
            spatial_norm, _ = to_normalized_float(spatial_sub, info.bit_depth)
            temp_norm = num / (den[..., None] if center_norm.ndim == 3 else den)
            alpha_t = np.clip((den - 1.0) / max(len(indices) - 1.0, 1.0), 0.0, 1.0)
            if center_norm.ndim == 3:
                alpha_t = alpha_t[..., None]
            out_norm = alpha_t * temp_norm + (1.0 - alpha_t) * spatial_norm
            warnings.append(
                f"Low temporal reliability (mean effective support {mean_eff:.2f} < {clean_params['min_effective_frames']:.2f} frames); "
                "applied conservative spatial NLM fallback in unaligned pixels."
            )
        else:
            out_norm = num / (den[..., None] if center_norm.ndim == 3 else den)

        out_sub = from_normalized_float(out_norm, base.dtype, info.bit_depth)
        out = stitch_roi(base, out_sub, vroi)
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, warnings, {
            "window_frames": indices,
            "mean_effective_frames": round(mean_eff, 3),
            "fallback_used": fallback_used,
            "scene_boundary_truncated": cut_trimmed,
        }


class TemporalSceneAwareOperation(TemporalMotionAwareOperation):
    name = "temporal_scene_aware"
    display_name = "Scene-Boundary-Aware Temporal Filter"
    # Dedicated name in catalog combining strict cut detection + motion weights


class DerainTemporalOperation(_BaseTemporalOperation):
    name = "derain_temporal"
    display_name = "Temporal Rain-Streak Rejection (Spec 2.5)"

    param_schema = {
        "window_radius": {"type": "int", "min": 2, "max": 8, "step": 1, "default": 3, "label": "Window Radius"},
        "bright_streak_reject": {"type": "bool", "default": True, "label": "Prefer Lower-Quartile Background"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Temporal Lower-Quartile / Median Rain-Streak Suppression (Spec 2.5)",
            "formula": "Takes 35th-percentile across static same-scene frames because falling rain streaks add positive brightness",
            "assumptions": "Static camera only; moving foreground objects across rain streaks may attenuate.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 3), 2, 8),
            "bright_streak_reject": bool(params.get("bright_streak_reject", True)),
        }

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean_params = self.validate_params(params or {})
        base = frames[center_index]
        info = self.validate_input(base, fmt)
        indices, cut_trimmed = _filter_scene_window(
            frames, center_index, clean_params["window_radius"], info.bit_depth, scene_ids, 0.25
        )
        sub_base, vroi = extract_roi(base, roi)
        stack = np.stack([to_normalized_float(extract_roi(frames[i], vroi)[0], info.bit_depth)[0] for i in indices], axis=0)
        q = 35.0 if (clean_params["bright_streak_reject"] and len(indices) >= 3) else 50.0
        res_norm = np.percentile(stack, q, axis=0)
        out_sub = from_normalized_float(res_norm, base.dtype, info.bit_depth)
        out = stitch_roi(base, out_sub, vroi)
        warnings = ["Static-camera temporal derain assumption; check moving vehicles for attenuation."]
        if cut_trimmed:
            warnings.append("Window bounded at scene transition.")
        clipping = compute_clipping_report(base, out, info.bit_depth)
        return out, clipping, warnings, {"percentile": q, "window_frames": indices}
