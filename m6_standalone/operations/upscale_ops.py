"""Section 12.1: Conventional Interpolation Upscalers (Nearest, Bilinear, Bicubic, Lanczos)."""

from __future__ import annotations

from typing import Any, Dict
import cv2
import numpy as np

from m6_standalone.core.color import bit_depth_max
from m6_standalone.core.validation import validate_finite_float
from m6_standalone.operations.base import M6Operation


class _BaseInterpolationUpscale(M6Operation):
    category = "traditional_upscale"
    is_super_resolution = True
    cv2_flag = cv2.INTER_CUBIC
    interp_name = "bicubic"

    param_schema = {
        "scale_factor": {"type": "select", "options": ["1.5", "2.0", "3.0", "4.0"], "default": "2.0", "label": "Scale Factor"},
    }

    def validate_params(self, params):
        sf = float(params.get("scale_factor", 2.0))
        if sf not in (1.5, 2.0, 3.0, 4.0):
            raise ValueError(f"Unsupported scale factor {sf}; allowed: 1.5, 2.0, 3.0, 4.0")
        return {"scale_factor": validate_finite_float("scale_factor", sf, 1.5, 4.0)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        sf = params["scale_factor"]
        h, w = frame.shape[:2]
        new_w = max(2, int(round(w * sf)))
        new_h = max(2, int(round(h * sf)))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=self.cv2_flag)
        max_v = bit_depth_max(fmt.bit_depth, frame.dtype)
        out = np.clip(resized, 0, max_v).astype(frame.dtype)
        warns = [
            f"INTERPOLATION_ONLY: {self.interp_name} {sf}x increases pixel dimensions ({w}x{h} -> {new_w}x{new_h}) without recovering missing physical information."
        ]
        tel = {
            "native_scale": sf,
            "applied_scale": sf,
            "interpolation_method": self.interp_name,
            "input_size": [w, h],
            "output_size": [new_w, new_h],
        }
        return out, warns, tel


class UpscaleNearestOperation(_BaseInterpolationUpscale):
    name = "upscale_nearest"
    display_name = "Nearest-Neighbor Pixel Inspect Upscale"
    cv2_flag = cv2.INTER_NEAREST
    interp_name = "nearest"

    @property
    def math_card(self):
        return {
            "algorithm": "Nearest-Neighbor Grid Replication (D0)",
            "formula": "P'(y, x) = P(round(y/s), round(x/s))",
            "assumptions": "Zero subpixel mixing; ideal for forensic raw pixel boundary inspection. Adds no new detail.",
        }


class UpscaleBilinearOperation(_BaseInterpolationUpscale):
    name = "upscale_bilinear"
    display_name = "Bilinear Upscale"
    cv2_flag = cv2.INTER_LINEAR
    interp_name = "bilinear"

    @property
    def math_card(self):
        return {
            "algorithm": "2x2 Bilinear Interpolation (D0)",
            "formula": "Linear distance-weighted interpolation across 4 neighboring pixels",
            "assumptions": "Smooth continuous resampling; slightly softens edges; adds no physical detail.",
        }


class UpscaleBicubicOperation(_BaseInterpolationUpscale):
    name = "upscale_bicubic"
    display_name = "Bicubic Upscale (Standard Baseline)"
    cv2_flag = cv2.INTER_CUBIC
    interp_name = "bicubic"

    @property
    def math_card(self):
        return {
            "algorithm": "Keys 4x4 Cubic Convolution Interpolation (D0)",
            "formula": "Cubic spline kernel over 16 nearest pixels",
            "assumptions": "Industry-standard evidentiary display zoom baseline; does not recover new high frequencies.",
        }


class UpscaleLanczosOperation(_BaseInterpolationUpscale):
    name = "upscale_lanczos"
    display_name = "Lanczos-4 Sinc-Windowed Upscale"
    cv2_flag = cv2.INTER_LANCZOS4
    interp_name = "lanczos4"

    @property
    def math_card(self):
        return {
            "algorithm": "8x8 Windowed Sinc (Lanczos4) Resampling (D0)",
            "formula": "sinc(x)*sinc(x/4) kernel across 8x8 support",
            "assumptions": "Sharpest classical interpolator; slight ringing possible around hard step edges; adds no physical information.",
        }
