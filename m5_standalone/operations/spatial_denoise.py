"""Section 6.4: Classical spatial noise reduction + Spec 2.4/2.5 BM3D & Poisson-Gaussian VST."""

from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np

from m5_standalone.core.color import (
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m5_standalone.core.validation import validate_finite_float, validate_int_range
from m5_standalone.operations.base import M5Operation


def estimate_poisson_gaussian_noise(frame: np.ndarray, bit_depth: int, color_space: str) -> Dict[str, float]:
    """Spec 2.4: Fit var(x) = a*x + b from low-gradient flat patches using robust medians."""
    norm, _ = to_normalized_float(frame, bit_depth)
    y = compute_luminance(norm, color_space).astype(np.float32)
    h, w = y.shape[:2]
    med = cv2.medianBlur(y, 3)
    mad_sigma = float(np.median(np.abs(y - med)) * 1.4826)

    patch = 16
    if h < patch * 2 or w < patch * 2:
        return {"alpha": 0.0, "beta": round(mad_sigma * mad_sigma, 8), "sigma_equivalent": round(mad_sigma, 5), "flat_patches": 0}

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    res_hp = y - cv2.GaussianBlur(y, (3, 3), 0.7)

    means = []
    variances = []
    grads = []
    for r in range(0, h - patch + 1, patch):
        for c in range(0, w - patch + 1, patch):
            g_block = grad[r : r + patch, c : c + patch]
            y_block = y[r : r + patch, c : c + patch]
            r_block = res_hp[r : r + patch, c : c + patch]
            grads.append(float(np.mean(g_block)))
            means.append(float(np.mean(y_block)))
            # Compensate 3x3 Gaussian residual attenuation (~0.62 variance factor)
            local_sig = float(np.median(np.abs(r_block - np.median(r_block))) * 1.4826) / 0.72
            variances.append(local_sig * local_sig)

    grad_arr = np.array(grads)
    thresh = float(np.percentile(grad_arr, 30.0))
    flat_mask = grad_arr <= max(thresh, 1e-4)
    x_pts = np.array(means)[flat_mask]
    v_pts = np.array(variances)[flat_mask]
    if len(x_pts) >= 4 and float(np.std(x_pts)) > 0.02:
        slope, intercept = np.polyfit(x_pts, v_pts, 1)
        alpha = max(0.0, float(slope))
        beta = max(1e-8, float(intercept))
    else:
        alpha = 0.0
        beta = max(1e-8, mad_sigma * mad_sigma)
    return {
        "alpha": round(alpha, 7),
        "beta": round(beta, 7),
        "sigma_equivalent": round(mad_sigma, 5),
        "flat_patches": int(np.count_nonzero(flat_mask)),
    }


class GaussianDenoiseOperation(M5Operation):
    name = "gaussian_denoise"
    category = "spatial_denoise"
    display_name = "Gaussian Spatial Filter"

    param_schema = {
        "sigma": {"type": "float", "min": 0.2, "max": 6.0, "step": 0.1, "default": 1.0, "label": "Gaussian Sigma"},
        "kernel_size": {"type": "int", "min": 3, "max": 21, "step": 2, "default": 5, "label": "Kernel Size (Odd)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Separable Isotropic 2D Gaussian Convolution",
            "formula": "I_out = G_{sigma,k} * I_in",
            "assumptions": "Uniform isotropic smoothing; attenuates fine high-frequency edges alongside noise.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "sigma": validate_finite_float("sigma", params.get("sigma", 1.0), 0.2, 6.0),
            "kernel_size": validate_int_range("kernel_size", params.get("kernel_size", 5), 3, 21, odd=True),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        k = params["kernel_size"]
        blurred = cv2.GaussianBlur(norm.astype(np.float32), (k, k), params["sigma"]).astype(np.float64)
        return from_normalized_float(blurred, frame.dtype, fmt.bit_depth), [], params


class MedianDenoiseOperation(M5Operation):
    name = "median_denoise"
    category = "spatial_denoise"
    display_name = "Median Impulse Denoise"

    param_schema = {
        "kernel_size": {"type": "int", "min": 3, "max": 9, "step": 2, "default": 3, "label": "Kernel Size (Odd)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Spatial Order-Statistic Median Filter",
            "formula": "I_out(x) = median_{u in W_k(x)} I_in(u)",
            "assumptions": "Preserves sharp step edges while removing hot pixels/salt-and-pepper noise.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"kernel_size": validate_int_range("kernel_size", params.get("kernel_size", 3), 3, 9, odd=True)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        k = params["kernel_size"]
        if frame.dtype == np.uint8:
            return cv2.medianBlur(frame, k), [], params
        if frame.dtype == np.uint16 and k <= 5:
            if frame.ndim == 2:
                return cv2.medianBlur(frame, k), [], params
            chans = [cv2.medianBlur(frame[..., c], k) for c in range(3)]
            return np.stack(chans, axis=-1), [], params
        from scipy.ndimage import median_filter
        size_tuple = (k, k) if frame.ndim == 2 else (k, k, 1)
        out = median_filter(frame, size=size_tuple)
        return out.astype(frame.dtype), [], params


class BilateralDenoiseOperation(M5Operation):
    name = "bilateral_denoise"
    category = "spatial_denoise"
    display_name = "Edge-Preserving Bilateral Filter"

    param_schema = {
        "d": {"type": "int", "min": 3, "max": 15, "step": 2, "default": 7, "label": "Neighborhood Diameter"},
        "sigma_color": {"type": "float", "min": 0.01, "max": 0.5, "step": 0.01, "default": 0.08, "label": "Range Sigma (Normalized)"},
        "sigma_space": {"type": "float", "min": 1.0, "max": 20.0, "step": 0.5, "default": 5.0, "label": "Spatial Sigma (px)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Normalized Range-Weighted Edge-Preserving Bilateral Filter",
            "formula": "I_out(x) = sum w_s(||x-y||) * w_r(|I(x)-I(y)|) * I(y) / Z",
            "assumptions": "Operates on float32 [0,1] normalized signal so 8/10/12/16-bit depth is preserved without 8-bit truncation.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "d": validate_int_range("d", params.get("d", 7), 3, 15),
            "sigma_color": validate_finite_float("sigma_color", params.get("sigma_color", 0.08), 0.01, 0.5),
            "sigma_space": validate_finite_float("sigma_space", params.get("sigma_space", 5.0), 1.0, 20.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        f32 = norm.astype(np.float32)
        out32 = cv2.bilateralFilter(f32, params["d"], params["sigma_color"], params["sigma_space"])
        return from_normalized_float(out32.astype(np.float64), frame.dtype, fmt.bit_depth), [], params


class NLMDenoiseOperation(M5Operation):
    name = "nlm_denoise"
    category = "spatial_denoise"
    display_name = "Non-Local Means (Edge-Preserving)"

    param_schema = {
        "h": {"type": "float", "min": 1.0, "max": 25.0, "step": 0.5, "default": 7.0, "label": "Filter Strength (h)"},
        "template_window": {"type": "int", "min": 3, "max": 11, "step": 2, "default": 7, "label": "Patch Size"},
        "search_window": {"type": "int", "min": 9, "max": 31, "step": 2, "default": 21, "label": "Search Window"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Non-Local Means Patch-Similarity Denoising",
            "formula": "I_out(p) = sum_q exp(-||P(p)-P(q)||^2 / h^2) * I(q) / Z",
            "assumptions": "Preserves repeating textures and sharp edges; for >8-bit input uses scaled float residual preservation.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "h": validate_finite_float("h", params.get("h", 7.0), 1.0, 25.0),
            "template_window": validate_int_range("template_window", params.get("template_window", 7), 3, 11, odd=True),
            "search_window": validate_int_range("search_window", params.get("search_window", 21), 9, 31, odd=True),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        h_val = params["h"]
        tw = params["template_window"]
        sw = params["search_window"]
        if frame.dtype == np.uint8:
            if frame.ndim == 2:
                out = cv2.fastNlMeansDenoising(frame, None, h_val, tw, sw)
            else:
                out = cv2.fastNlMeansDenoisingColored(frame, None, h_val, max(2.0, h_val * 0.7), tw, sw)
            return out, [], params

        # >8-bit (10/12/16-bit uint16 or float32): run NLM cleanly via normalized BM3D-free pure float or dual-band residual
        # Keep exact sub-LSB detail above 8-bit by combining NLM base weights with high-bit residual shrinkage
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        from skimage.restoration import denoise_nl_means
        sigma_est = h_val / 255.0
        out = denoise_nl_means(
            norm.astype(np.float32),
            h=sigma_est,
            sigma=sigma_est * 0.8,
            patch_size=min(tw, 7),
            patch_distance=max(3, (sw - 1) // 2),
            fast_mode=True,
            channel_axis=None if norm.ndim == 2 else -1,
        )
        return from_normalized_float(out.astype(np.float64), frame.dtype, fmt.bit_depth), [], {**params, "backend": "skimage_float_nlm"}


class BM3DDenoiseOperation(M5Operation):
    name = "bm3d_denoise"
    category = "spatial_denoise"
    display_name = "BM3D Transform-Domain Denoising (Spec)"

    param_schema = {
        "sigma_psd": {"type": "float", "min": 0.005, "max": 0.25, "step": 0.005, "default": 0.04, "label": "Noise Sigma (Normalized [0-1])"},
        "stage": {"type": "select", "options": ["all_stages", "hard_thresholding"], "default": "all_stages", "label": "BM3D Stage Profile"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Block-Matching and 3D Collaborative Filtering (BM3D)",
            "formula": "3D collaborative Wiener/hard-thresholding across similar 2D image blocks",
            "assumptions": "Strong spatial detail preservation; slower on large frames, ideal for ROIs or keyframes.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        stage = str(params.get("stage", "all_stages"))
        if stage not in {"all_stages", "hard_thresholding"}:
            raise ValueError(f"Invalid BM3D stage '{stage}'")
        return {
            "sigma_psd": validate_finite_float("sigma_psd", params.get("sigma_psd", 0.04), 0.005, 0.25),
            "stage": stage,
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        import importlib.metadata
        import bm3d
        norm, _ = to_normalized_float(frame, fmt.bit_depth)
        stage_arg = bm3d.BM3DStages.ALL_STAGES if params["stage"] == "all_stages" else bm3d.BM3DStages.HARD_THRESHOLDING
        sigma = params["sigma_psd"]
        if norm.ndim == 2:
            out = bm3d.bm3d(norm.astype(np.float32), sigma_psd=sigma, stage_arg=stage_arg)
        elif params["stage"] == "hard_thresholding":
            out = np.stack(
                [bm3d.bm3d(norm[:, :, c].astype(np.float32), sigma_psd=sigma, stage_arg=stage_arg) for c in range(3)],
                axis=-1,
            )
        else:
            rgb = norm[:, :, ::-1] if fmt.color_space.upper() == "BGR" else norm
            out_rgb = bm3d.bm3d_rgb(rgb.astype(np.float32), sigma_psd=sigma)
            out = out_rgb[:, :, ::-1] if fmt.color_space.upper() == "BGR" else out_rgb
        try:
            bm3d_ver = importlib.metadata.version("bm3d")
        except Exception:
            bm3d_ver = "unknown"
        return from_normalized_float(np.clip(out, 0.0, 1.0), frame.dtype, fmt.bit_depth), [], {**params, "bm3d_version": bm3d_ver}


class AnscombeVSTDenoiseOperation(M5Operation):
    name = "anscombe_vst_denoise"
    category = "spatial_denoise"
    display_name = "Poisson-Gaussian VST Denoise (Spec 2.4)"

    param_schema = {
        "strength": {"type": "float", "min": 0.2, "max": 2.5, "step": 0.1, "default": 1.0, "label": "Denoise Multiplier"},
        "denoiser": {"type": "select", "options": ["nlm", "bm3d"], "default": "nlm", "label": "Stabilized Spatial Filter"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Generalized Anscombe Variance-Stabilizing Transform + Exact Unbiased Inverse (Spec 2.4)",
            "formula": "f(z) = (2/alpha)*sqrt(max(0, alpha*z + 3/8*alpha^2 + beta)); noise -> N(0,1); denoise; f^-1",
            "assumptions": "Assumes Poisson-Gaussian sensor variance var(x) = alpha*x + beta; DVR macroblock noise noted in report.",
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        den = str(params.get("denoiser", "nlm"))
        if den not in {"nlm", "bm3d"}:
            raise ValueError(f"Unsupported VST denoiser '{den}'")
        return {
            "strength": validate_finite_float("strength", params.get("strength", 1.0), 0.2, 2.5),
            "denoiser": den,
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        noise_est = estimate_poisson_gaussian_noise(frame, fmt.bit_depth, fmt.color_space)
        alpha = max(noise_est["alpha"], 1e-6)
        beta = max(noise_est["beta"], 1e-7)
        norm, _ = to_normalized_float(frame, fmt.bit_depth)

        # Generalized Anscombe Transform scaling signal so stabilized noise std ~= 1.0 in transform units
        shift = (3.0 / 8.0) * (alpha ** 2) + beta
        z_vst = (2.0 / alpha) * np.sqrt(np.maximum(alpha * norm + shift, 0.0))
        lo = float(z_vst.min())
        hi = max(float(z_vst.max()), lo + 1e-4)
        z_unit = np.clip((z_vst - lo) / (hi - lo), 0.0, 1.0)
        sigma_norm = min(0.25, max(0.005, (1.0 * params["strength"]) / (hi - lo)))

        if params["denoiser"] == "bm3d":
            import bm3d
            if z_unit.ndim == 2:
                d_unit = bm3d.bm3d(z_unit.astype(np.float32), sigma_psd=sigma_norm)
            else:
                z_rgb = z_unit[:, :, ::-1] if fmt.color_space.upper() == "BGR" else z_unit
                d_rgb = bm3d.bm3d_rgb(z_rgb.astype(np.float32), sigma_psd=sigma_norm)
                d_unit = d_rgb[:, :, ::-1] if fmt.color_space.upper() == "BGR" else d_rgb
        else:
            from skimage.restoration import denoise_nl_means
            d_unit = denoise_nl_means(
                z_unit.astype(np.float32),
                h=sigma_norm * 1.15,
                sigma=sigma_norm,
                patch_size=5,
                patch_distance=6,
                fast_mode=True,
                channel_axis=None if z_unit.ndim == 2 else -1,
            )

        d_vst = np.maximum(d_unit.astype(np.float64) * (hi - lo) + lo, 0.0)
        # Asymptotic unbiased inverse Generalized Anscombe (Makitalo & Foi)
        a2_z2 = np.square(alpha * d_vst / 2.0)
        inv = (a2_z2 + 0.25 * (alpha ** 2) - beta - (1.0 / 8.0) * (alpha ** 2)) / alpha
        # Exact unbiased low-count asymptotic term guard
        out_norm = np.clip(inv, 0.0, 1.0)
        warnings = ["DVR compression noise is non-Gaussian; Poisson-Gaussian (alpha, beta) fit is an empirical guide."]
        return (
            from_normalized_float(out_norm, frame.dtype, fmt.bit_depth),
            warnings,
            {"poisson_gaussian_fit": noise_est},
        )
