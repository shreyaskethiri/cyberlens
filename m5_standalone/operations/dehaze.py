"""Section 7.4: Dark Channel Prior, Atmospheric Light, Transmission & Guided Filter Dehazing."""

from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np

from m5_standalone.core.color import compute_luminance, from_normalized_float, to_normalized_float
from m5_standalone.core.validation import validate_finite_float, validate_int_range
from m5_standalone.operations.base import M5Operation


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He et al. O(N) box-filtered grayscale guided filter."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float64)
    p = src.astype(np.float64)
    mean_i = cv2.boxFilter(g, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_64F, ksize)
    corr_ip = cv2.boxFilter(g * p, cv2.CV_64F, ksize)
    cov_ip = corr_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(g * g, cv2.CV_64F, ksize)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_64F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, ksize)
    return mean_a * g + mean_b


def compute_dark_channel(norm_img: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute patch-wise minimum across channels and spatial window."""
    min_chan = np.min(norm_img, axis=2) if norm_img.ndim == 3 else norm_img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    return cv2.erode(min_chan.astype(np.float32), kernel).astype(np.float64)


def estimate_atmospheric_light(norm_img: np.ndarray, dark_channel: np.ndarray) -> np.ndarray:
    """Estimate atmospheric veil A from top 0.1% brightest dark-channel pixels."""
    h, w = dark_channel.shape[:2]
    num_top = max(1, int(round(h * w * 0.001)))
    flat_dark = dark_channel.reshape(-1)
    top_indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    flat_img = norm_img.reshape(-1, norm_img.shape[2]) if norm_img.ndim == 3 else norm_img.reshape(-1, 1)
    # Pick brightest pixel magnitude inside those top dark-channel candidates
    lum = np.mean(flat_img[top_indices], axis=1)
    best_idx = top_indices[int(np.argmax(lum))]
    a_est = np.clip(flat_img[best_idx], 0.1, 0.99)
    return a_est


class DarkChannelDehazeOperation(M5Operation):
    name = "dark_channel_prior"
    category = "dehaze"
    display_name = "Dark Channel Prior + Guided Filter Dehazing"

    param_schema = {
        "omega": {"type": "float", "min": 0.1, "max": 0.98, "step": 0.05, "default": 0.85, "label": "Haze Removal Factor (omega)"},
        "patch_size": {"type": "int", "min": 5, "max": 31, "step": 2, "default": 15, "label": "Dark-Channel Patch (Odd)"},
        "t0": {"type": "float", "min": 0.05, "max": 0.5, "step": 0.05, "default": 0.15, "label": "Min Transmission Bound (t0)"},
        "guided_radius": {"type": "int", "min": 5, "max": 60, "step": 5, "default": 25, "label": "Guided Filter Radius"},
        "guided_eps": {"type": "float", "min": 1e-4, "max": 0.1, "step": 0.001, "default": 0.005, "label": "Guided Filter Epsilon"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "He et al. Dark Channel Prior with Guided Filter Transmission Refinement (Spec 2.5)",
            "formula": "t_raw = 1 - omega * min_{patch,c}(I_c / A_c); t = guided_filter(Y, t_raw); J = (I - A) / max(t, t0) + A",
            "assumptions": "Assumes daytime homogeneous airlight; weak on dark night scenes, bright skies, and infrared CCTV (Spec 2.5).",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "omega": validate_finite_float("omega", params.get("omega", 0.85), 0.1, 0.98),
            "patch_size": validate_int_range("patch_size", params.get("patch_size", 15), 5, 31, odd=True),
            "t0": validate_finite_float("t0", params.get("t0", 0.15), 0.05, 0.5),
            "guided_radius": validate_int_range("guided_radius", params.get("guided_radius", 25), 5, 60),
            "guided_eps": validate_finite_float("guided_eps", params.get("guided_eps", 0.005), 1e-5, 0.2),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        guide_y = compute_luminance(norm, fmt.color_space)
        dc = compute_dark_channel(norm, params["patch_size"])
        a_light = estimate_atmospheric_light(norm, dc)
        norm_scaled = norm / (a_light[None, None, :] if norm.ndim == 3 else a_light[0])
        dc_norm = compute_dark_channel(norm_scaled, params["patch_size"])
        t_raw = np.clip(1.0 - params["omega"] * dc_norm, 0.0, 1.0)
        t_ref = np.clip(_guided_filter(guide_y, t_raw, params["guided_radius"], params["guided_eps"]), params["t0"], 1.0)
        if norm.ndim == 3:
            recovered = (norm - a_light[None, None, :]) / t_ref[..., None] + a_light[None, None, :]
        else:
            recovered = (norm - a_light[0]) / t_ref + a_light[0]

        warnings: List[str] = []
        mean_y = float(np.mean(guide_y))
        if mean_y < 0.22:
            warnings.append("Dark/night scene detected: Dark Channel Prior assumption is weak at night.")
        if fmt.is_ir_suspected or (ctx and ctx.is_ir_mode):
            warnings.append("IR/monochrome footage detected: Dark Channel Prior assumption is degraded under IR illumination.")

        return (
            from_normalized_float(np.clip(recovered, 0.0, 1.0), frame.dtype, fmt.bit_depth),
            warnings,
            {
                "atmospheric_light": [round(float(x), 4) for x in a_light],
                "mean_transmission": round(float(np.mean(t_ref)), 4),
            },
        )
