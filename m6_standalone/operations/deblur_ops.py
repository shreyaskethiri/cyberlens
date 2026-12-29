"""Sections 9.2 - 9.5: Wiener, Richardson-Lucy, Defocus, and Motion Deblurring operations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m6_standalone.blur_estimation.estimator import build_psf, estimate_blur_from_frame
from m6_standalone.core.color import (
    apply_luminance_edit,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m6_standalone.core.types import BlurKernelSpec, FrameFormatInfo, ParameterSource
from m6_standalone.core.validation import validate_finite_float, validate_int_range
from m6_standalone.deconvolution.classical import (
    richardson_lucy_deconvolve,
    wiener_deconvolve,
)
from m6_standalone.operations.base import M6Operation


def _resolve_kernel_from_params(
    frame: np.ndarray, fmt: FrameFormatInfo, params: Dict[str, Any], ctx: Any = None, force_blur_type: Optional[str] = None
) -> Tuple[BlurKernelSpec, List[str]]:
    warns: List[str] = []
    if params.get("auto_estimate_kernel", False) and force_blur_type != "defocus":
        m7_v = ctx.m7_velocity_vector if ctx else None
        est = estimate_blur_from_frame(frame, fmt, m7_velocity_vector=m7_v)
        kdict = est["recommended_kernel"]
        spec = BlurKernelSpec(**kdict)
        if spec.rejection_reason:
            warns.append(f"BLUR_EST_WARNING: {spec.rejection_reason}; fell back to manual kernel.")
        else:
            return spec, warns

    btype = force_blur_type or str(params.get("blur_type", "gaussian"))
    spec = BlurKernelSpec(
        blur_type=btype,  # type: ignore[arg-type]
        kernel_size=int(params.get("kernel_size", 15)),
        sigma=float(params.get("sigma", 1.5)),
        defocus_radius=float(params.get("defocus_radius", 3.0)),
        motion_length=float(params.get("motion_length", 9.0)),
        motion_angle_deg=float(params.get("motion_angle_deg", 0.0)),
        estimation_method="operator_manual",
        param_source=ParameterSource.OPERATOR_SET,
        confidence=1.0 if force_blur_type else 0.75,
        assumptions=[f"Operator-supplied {btype} PSF model (not physical proof without calibration)."],
    )
    return spec, warns


def _common_psf_schema(default_blur: str = "gaussian") -> Dict[str, Dict[str, Any]]:
    return {
        "blur_type": {"type": "select", "options": ["gaussian", "defocus", "motion"], "default": default_blur, "label": "PSF Kernel Type"},
        "kernel_size": {"type": "int", "min": 3, "max": 45, "step": 2, "default": 15, "label": "Kernel Size (odd px)"},
        "sigma": {"type": "float", "min": 0.4, "max": 6.0, "step": 0.1, "default": 1.5, "label": "Gaussian Sigma"},
        "defocus_radius": {"type": "float", "min": 0.5, "max": 12.0, "step": 0.25, "default": 3.0, "label": "Defocus Disk Radius"},
        "motion_length": {"type": "float", "min": 2.0, "max": 35.0, "step": 0.5, "default": 9.0, "label": "Motion Length (px)"},
        "motion_angle_deg": {"type": "float", "min": 0.0, "max": 180.0, "step": 2.5, "default": 0.0, "label": "Motion Angle (deg)"},
        "auto_estimate_kernel": {"type": "bool", "default": False, "label": "Auto-Estimate PSF Indicator"},
        "luminance_only": {"type": "bool", "default": True, "label": "Luminance-Only (Avoid Color Halo)"},
    }


def _validate_common_psf(params: Dict[str, Any], default_blur: str = "gaussian") -> Dict[str, Any]:
    bt = str(params.get("blur_type", default_blur)).lower()
    if bt not in {"gaussian", "defocus", "motion"}:
        raise ValueError(f"Unsupported blur_type '{bt}'")
    return {
        "blur_type": bt,
        "kernel_size": validate_int_range("kernel_size", params.get("kernel_size", 15), 3, 45, odd=True),
        "sigma": validate_finite_float("sigma", params.get("sigma", 1.5), 0.3, 6.0),
        "defocus_radius": validate_finite_float("defocus_radius", params.get("defocus_radius", 3.0), 0.5, 12.0),
        "motion_length": validate_finite_float("motion_length", params.get("motion_length", 9.0), 1.5, 35.0),
        "motion_angle_deg": validate_finite_float("motion_angle_deg", params.get("motion_angle_deg", 0.0), -180.0, 360.0),
        "auto_estimate_kernel": bool(params.get("auto_estimate_kernel", False)),
        "luminance_only": bool(params.get("luminance_only", True)),
    }


def _deconv_channels(
    frame: np.ndarray, fmt: FrameFormatInfo, luminance_only: bool, fn_ch
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[str]]:
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    metas: List[Dict[str, Any]] = []
    warns: List[str] = []
    if norm.ndim == 2 or luminance_only:
        y = compute_luminance(norm, fmt.color_space)
        res_y, m, w = fn_ch(y)
        metas.append(m)
        warns.extend(w)
        out_norm = apply_luminance_edit(norm, y, res_y)
    else:
        chans = []
        for c in range(3):
            rc, m, w = fn_ch(norm[:, :, c])
            chans.append(rc)
            metas.append(m)
            warns.extend(w)
        out_norm = np.stack(chans, axis=-1)
    return from_normalized_float(out_norm, frame.dtype, fmt.bit_depth), metas, warns


class WienerDeblurOperation(M6Operation):
    name = "wiener_deblur"
    category = "classical_deblur"
    display_name = "Wiener Frequency Deconvolution"

    @property
    def param_schema(self):
        sc = _common_psf_schema("gaussian")
        sc["k_nsr"] = {"type": "float", "min": 0.0005, "max": 0.25, "step": 0.002, "default": 0.015, "label": "Noise-to-Signal K"}
        sc["edge_taper"] = {"type": "bool", "default": True, "label": "FFT Edge Taper (Anti-Ringing)"}
        return sc

    @property
    def math_card(self):
        return {
            "algorithm": "Tapered FFT Wiener Filter (D0)",
            "formula": "X(f) = [conj(H(f)) / (|H(f)|^2 + K)] * Y(f)",
            "assumptions": "Stationary blur PSF across ROI and white noise spectrum approximation K.",
        }

    def validate_params(self, params):
        base = _validate_common_psf(params, "gaussian")
        base["k_nsr"] = validate_finite_float("k_nsr", params.get("k_nsr", 0.015), 0.0002, 0.5)
        base["edge_taper"] = bool(params.get("edge_taper", True))
        return base

    def _apply_core(self, frame, fmt, params, ctx=None):
        spec, warns = _resolve_kernel_from_params(frame, fmt, params, ctx)
        psf = build_psf(spec)

        def _fn(ch):
            res = wiener_deconvolve(ch, psf, k_nsr=params["k_nsr"], edge_taper=params["edge_taper"])
            return res, {"k_nsr": params["k_nsr"]}, []

        out, _, cw = _deconv_channels(frame, fmt, params["luminance_only"], _fn)
        return out, [*warns, *cw], {"blur_kernel": spec.model_dump(), **params}


class RichardsonLucyDeblurOperation(M6Operation):
    name = "richardson_lucy_deblur"
    category = "classical_deblur"
    display_name = "Richardson-Lucy Iterative Deconvolution"

    @property
    def param_schema(self):
        sc = _common_psf_schema("gaussian")
        sc["iterations"] = {"type": "int", "min": 2, "max": 50, "step": 1, "default": 12, "label": "Max Iterations"}
        sc["tv_reg"] = {"type": "float", "min": 0.0, "max": 0.03, "step": 0.0005, "default": 0.002, "label": "TV Regularization"}
        sc["damping"] = {"type": "float", "min": 0.0, "max": 0.5, "step": 0.02, "default": 0.04, "label": "Residual Damping"}
        return sc

    @property
    def math_card(self):
        return {
            "algorithm": "TV-Regularized Damped Richardson-Lucy w/ Early Stop",
            "formula": "x^{n+1} = x^n * [(y / (h * x^n)) * h(-)] / (1 - lambda * div(grad x^n / |grad x^n|))",
            "assumptions": "Non-negative Poisson likelihood; stops early if high-frequency noise gain exceeds 2.6x.",
        }

    def validate_params(self, params):
        base = _validate_common_psf(params, "gaussian")
        base["iterations"] = validate_int_range("iterations", params.get("iterations", 12), 1, 60)
        base["tv_reg"] = validate_finite_float("tv_reg", params.get("tv_reg", 0.002), 0.0, 0.05)
        base["damping"] = validate_finite_float("damping", params.get("damping", 0.04), 0.0, 0.5)
        return base

    def _apply_core(self, frame, fmt, params, ctx=None):
        spec, warns = _resolve_kernel_from_params(frame, fmt, params, ctx)
        psf = build_psf(spec)

        def _fn(ch):
            return richardson_lucy_deconvolve(
                ch, psf, iterations=params["iterations"], tv_reg=params["tv_reg"], damping=params["damping"]
            )

        out, metas, cw = _deconv_channels(frame, fmt, params["luminance_only"], _fn)
        return out, [*warns, *cw], {"blur_kernel": spec.model_dump(), "rl_summary": metas[0], **params}


class DefocusDeblurOperation(RichardsonLucyDeblurOperation):
    name = "defocus_deblur"
    display_name = "Classical Optical Defocus Restoration (Disk PSF)"

    @property
    def param_schema(self):
        sc = _common_psf_schema("defocus")
        sc["iterations"] = {"type": "int", "min": 2, "max": 50, "step": 1, "default": 14, "label": "Iterations"}
        sc["tv_reg"] = {"type": "float", "min": 0.0, "max": 0.03, "step": 0.0005, "default": 0.0025, "label": "TV Reg"}
        sc["damping"] = {"type": "float", "min": 0.0, "max": 0.5, "step": 0.02, "default": 0.05, "label": "Damping"}
        return sc

    def validate_params(self, params):
        return super().validate_params({**params, "blur_type": "defocus"})


class MotionDeblurClassicalOperation(M6Operation):
    name = "motion_deblur"
    category = "classical_deblur"
    display_name = "Classical Linear Motion Deblur"

    @property
    def param_schema(self):
        sc = _common_psf_schema("motion")
        sc["method"] = {"type": "select", "options": ["wiener", "richardson_lucy"], "default": "wiener", "label": "Solver"}
        sc["k_nsr"] = {"type": "float", "min": 0.0005, "max": 0.25, "step": 0.002, "default": 0.018, "label": "Wiener K"}
        sc["iterations"] = {"type": "int", "min": 2, "max": 45, "step": 1, "default": 12, "label": "RL Iterations"}
        return sc

    @property
    def math_card(self):
        return {
            "algorithm": "Linear Motion-PSF Wiener / TV-Damped RL Restoration",
            "formula": "Linear PSF along angle theta of length L inverted via FFT Wiener or TV-RL",
            "assumptions": "Uniform camera-plane linear velocity during shutter; rejects if auto-estimation finds flat texture.",
        }

    def validate_params(self, params):
        base = _validate_common_psf(params, "motion")
        m = str(params.get("method", "wiener")).lower()
        if m not in {"wiener", "richardson_lucy"}:
            raise ValueError(f"Unsupported solver '{m}'")
        base["method"] = m
        base["k_nsr"] = validate_finite_float("k_nsr", params.get("k_nsr", 0.018), 0.0002, 0.5)
        base["iterations"] = validate_int_range("iterations", params.get("iterations", 12), 1, 60)
        return base

    def _apply_core(self, frame, fmt, params, ctx=None):
        spec, warns = _resolve_kernel_from_params(frame, fmt, {**params, "blur_type": "motion"}, ctx, force_blur_type="motion")
        psf = build_psf(spec)

        def _fn(ch):
            if params["method"] == "wiener":
                return wiener_deconvolve(ch, psf, k_nsr=params["k_nsr"], edge_taper=True), {"solver": "wiener"}, []
            return richardson_lucy_deconvolve(ch, psf, iterations=params["iterations"], tv_reg=0.002, damping=0.04)

        out, metas, cw = _deconv_channels(frame, fmt, params["luminance_only"], _fn)
        return out, [*warns, *cw], {"blur_kernel": spec.model_dump(), "solver_meta": metas[0], **params}
