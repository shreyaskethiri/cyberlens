"""M5Operation adapters wrapping verified AI restoration models via InferenceEngineManager."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from m5_standalone.core.color import (
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m5_standalone.core.types import (
    DeterminismClass,
    FrameContext,
    FrameFormatInfo,
    OperationalTier,
    ProvenanceClass,
)
from m5_standalone.core.validation import validate_finite_float, validate_int_range
from m5_standalone.inference.manager import get_inference_manager
from m5_standalone.models.registry import get_model_spec
from m5_standalone.operations.base import M5Operation
from m5_standalone.operations.registry import OPERATION_REGISTRY
from m5_standalone.operations.spatial_denoise import estimate_poisson_gaussian_noise


def _frame_to_ai_rgb01(frame: np.ndarray, fmt: FrameFormatInfo) -> Tuple[np.ndarray, bool]:
    """Convert BGR/RGB/GRAY frame of any supported bit depth into HxWx3 float32 RGB in [0, 1]."""
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    is_mono_3ch = (
        norm.ndim == 3
        and norm.shape[2] == 3
        and float(np.abs(norm[:, :, 0] - norm[:, :, 1]).mean()) < 0.008
        and float(np.abs(norm[:, :, 1] - norm[:, :, 2]).mean()) < 0.008
    )
    was_gray = bool(norm.ndim == 2 or fmt.is_monochrome or fmt.is_ir_suspected or is_mono_3ch)
    if norm.ndim == 2:
        rgb = np.stack([norm, norm, norm], axis=-1).astype(np.float32)
    elif fmt.color_space.upper() == "BGR":
        rgb = norm[:, :, ::-1].astype(np.float32)
    else:
        rgb = norm.astype(np.float32)
    return np.clip(rgb, 0.0, 1.0), was_gray


def _ai_rgb01_to_frame(
    out_rgb01: np.ndarray,
    orig_frame: np.ndarray,
    fmt: FrameFormatInfo,
    was_gray: bool,
    strength: float,
) -> np.ndarray:
    """Blend strength with original normalized input, convert back to orig bit depth and channel layout."""
    orig_norm, _ = to_normalized_float(orig_frame, fmt.bit_depth)
    if was_gray:
        out_gray = (0.299 * out_rgb01[:, :, 0] + 0.587 * out_rgb01[:, :, 1] + 0.114 * out_rgb01[:, :, 2]).astype(np.float64)
        orig_luma = (
            orig_norm
            if orig_norm.ndim == 2
            else compute_luminance(orig_norm, fmt.color_space)
        )
        blended_gray = (1.0 - strength) * orig_luma + strength * out_gray
        blended = (
            blended_gray
            if orig_norm.ndim == 2
            else np.stack([blended_gray, blended_gray, blended_gray], axis=-1)
        )
    else:
        out_cs = out_rgb01[:, :, ::-1] if fmt.color_space.upper() == "BGR" else out_rgb01
        blended = (1.0 - strength) * orig_norm + strength * out_cs.astype(np.float64)
    return from_normalized_float(np.clip(blended, 0.0, 1.0), orig_frame.dtype, fmt.bit_depth)


class BaseAIOperation(M5Operation):
    model_id: str = ""

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D1

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.LEAD

    @property
    def provenance_class(self) -> ProvenanceClass:
        return ProvenanceClass.NEURAL_ENHANCEMENT

    @property
    def version(self) -> str:
        return "1.0.0-ai"

    @property
    def spec(self):
        return get_model_spec(self.model_id)

    @property
    def math_card(self) -> Dict[str, Any]:
        s = self.spec
        return {
            "algorithm": s.display_name,
            "formula": s.task_summary,
            "assumptions": f"Pretrained weights SHA-256: {s.expected_sha256[:16]}... | License: {s.license} | {s.limitations}",
            "model_id": s.model_id,
            "upstream_repo": s.upstream_repo,
            "paper_or_reference": s.paper_or_reference,
            "license": s.license,
            "commercial_use_allowed": s.commercial_use_allowed,
            "expected_sha256": s.expected_sha256,
        }

    def _base_schema(self) -> Dict[str, Dict[str, Any]]:
        s = self.spec
        return {
            "strength": {"type": "float", "min": 0.1, "max": 1.0, "step": 0.05, "default": 1.0, "label": "Blend Strength"},
            "runtime": {"type": "select", "options": ["auto", *s.supported_runtimes], "default": "auto", "label": "AI Runtime"},
            "device": {"type": "select", "options": ["auto", "cpu", "gpu", "cuda"], "default": "auto", "label": "Target Device"},
            "tile_size": {"type": "int", "min": 0, "max": 1024, "step": 64, "default": s.default_tile_size, "label": "Tile Size (0 = full)"},
            "tile_overlap": {"type": "int", "min": 0, "max": 128, "step": 8, "default": s.default_tile_overlap, "label": "Tile Overlap (px)"},
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        s = self.spec
        rt = str(params.get("runtime", "auto")).lower()
        if rt not in {"auto", *s.supported_runtimes}:
            raise ValueError(f"Unsupported runtime '{rt}' for '{self.model_id}'. Allowed: auto, {s.supported_runtimes}")
        dev = str(params.get("device", "auto")).lower()
        if dev not in {"auto", "cpu", "gpu", "cuda"}:
            raise ValueError(f"Unsupported device '{dev}' for '{self.model_id}'")
        return {
            "strength": validate_finite_float("strength", params.get("strength", 1.0), 0.1, 1.0),
            "runtime": rt,
            "device": dev,
            "tile_size": validate_int_range("tile_size", params.get("tile_size", s.default_tile_size), 0, 2048),
            "tile_overlap": validate_int_range("tile_overlap", params.get("tile_overlap", s.default_tile_overlap), 0, 256),
        }

    def _run_ai(
        self,
        frame: np.ndarray,
        fmt: FrameFormatInfo,
        params: Dict[str, Any],
        ctx: Optional[FrameContext],
        *,
        window_rgb: Optional[Sequence[np.ndarray]] = None,
        noise_sigma_norm: float = 25.0 / 255.0,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        rgb01, was_gray = _frame_to_ai_rgb01(frame, fmt)
        mgr = get_inference_manager()
        rt = None if params["runtime"] == "auto" else params["runtime"]
        dev = None if params["device"] == "auto" else params["device"]
        if rt is None and ctx and ctx.extra.get("preferred_runtime"):
            rt = str(ctx.extra["preferred_runtime"])
        if dev is None and ctx and ctx.extra.get("preferred_device"):
            dev = str(ctx.extra["preferred_device"])

        out_rgb, infer_tel = mgr.infer_image(
            self.model_id,
            rgb01,
            window_rgb_float01=window_rgb,
            noise_sigma_norm=noise_sigma_norm,
            runtime=rt,
            device=dev,
            tile_size=params["tile_size"],
            tile_overlap=params["tile_overlap"],
        )
        final_arr = _ai_rgb01_to_frame(out_rgb, frame, fmt, was_gray, params["strength"])
        warnings = [
            f"LEAD_TIER: Output generated by neural model '{self.model_id}' ({self.spec.license}); inspect against raw frame before evidentiary claims."
        ]
        if not self.spec.commercial_use_allowed:
            warnings.append(f"NON_COMMERCIAL_MODEL_NOTICE: Weights license is {self.spec.license}.")
        if was_gray:
            warnings.append("IR/Monochrome input kept single-channel (no chroma synthesis).")
        return final_arr, warnings, {**params, **infer_tel}

    def _apply_core(self, frame, fmt, params, ctx=None):
        return self._run_ai(frame, fmt, params, ctx)


class ZeroDCEPlusPlusOperation(BaseAIOperation):
    model_id = "zerodce_pp"
    name = "ai_lowlight_zerodce"
    category = "ai_lowlight"
    display_name = "AI Low-Light: Zero-DCE++ (Fast)"

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return self._base_schema()


class RetinexFormerOperation(BaseAIOperation):
    model_id = "retinexformer"
    name = "ai_lowlight_retinexformer"
    category = "ai_lowlight"
    display_name = "AI Low-Light: Retinexformer (LOL-v2)"

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return self._base_schema()


class FastDVDnetOperation(BaseAIOperation):
    model_id = "fastdvdnet"
    name = "ai_denoise_fastdvdnet"
    category = "ai_denoise"
    display_name = "AI Video Denoise: FastDVDnet (5-Frame)"

    @property
    def is_temporal(self) -> bool:
        return True

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        base = self._base_schema()
        base["noise_sigma"] = {
            "type": "float",
            "min": 0.0,
            "max": 55.0,
            "step": 1.0,
            "default": 0.0,
            "label": "Noise Sigma (0 = Auto Estimate)",
        }
        return base

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        clean = super().validate_params(params)
        clean["noise_sigma"] = validate_finite_float("noise_sigma", params.get("noise_sigma", 0.0), 0.0, 55.0)
        return clean

    def _estimate_sigma_norm(self, frame: np.ndarray, fmt: FrameFormatInfo, manual_sigma: float) -> Tuple[float, Dict[str, Any]]:
        if manual_sigma > 0.0:
            return float(np.clip(manual_sigma / 255.0, 5.0 / 255.0, 55.0 / 255.0)), {"sigma_source": "operator_set"}
        est = estimate_poisson_gaussian_noise(frame, fmt.bit_depth, fmt.color_space)
        sig = float(np.clip(est["sigma_equivalent"], 5.0 / 255.0, 55.0 / 255.0))
        return sig, {"sigma_source": "auto_estimated", "sigma_255": round(sig * 255.0, 2)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        sigma_norm, sig_meta = self._estimate_sigma_norm(frame, fmt, params["noise_sigma"])
        rgb01, _ = _frame_to_ai_rgb01(frame, fmt)
        out, w, t = self._run_ai(
            frame,
            fmt,
            params,
            ctx,
            window_rgb=[rgb01] * 5,
            noise_sigma_norm=sigma_norm,
        )
        w.append("FastDVDnet single-frame invocation replicated center frame across 5-frame buffer.")
        return out, w, {**t, **sig_meta}

    def apply_window(
        self,
        frames: List[np.ndarray],
        center_index: int,
        params: Optional[Dict[str, Any]] = None,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        scene_ids: Optional[List[int]] = None,
        ctx: Optional[FrameContext] = None,
    ):
        if not frames:
            raise ValueError("Empty temporal buffer passed to FastDVDnet")
        info = self.validate_input(frames[center_index], fmt)
        clean_params = self.validate_params(params or {})
        center_scene = scene_ids[center_index] if scene_ids else 0

        # Gather 5-frame neighborhood clamped cleanly at sequence and scene-cut boundaries
        win_indices: List[int] = []
        for offset in (-2, -1, 0, 1, 2):
            idx = max(0, min(len(frames) - 1, center_index + offset))
            if scene_ids and scene_ids[idx] != center_scene:
                idx = center_index
            win_indices.append(idx)

        target_slices: List[np.ndarray] = []
        for idx in win_indices:
            fr = frames[idx]
            if roi is not None:
                from m5_standalone.core.color import extract_roi
                fr = extract_roi(fr, roi)
            rgb, _ = _frame_to_ai_rgb01(fr, info)
            target_slices.append(rgb)

        center_raw = frames[center_index]
        from m5_standalone.core.color import extract_roi, stitch_roi
        from m5_standalone.core.validation import compute_clipping_report
        work_center = extract_roi(center_raw, roi) if roi is not None else center_raw
        sigma_norm, sig_meta = self._estimate_sigma_norm(work_center, info, clean_params["noise_sigma"])

        enhanced_sub, warnings, tel = self._run_ai(
            work_center,
            info,
            clean_params,
            ctx,
            window_rgb=target_slices,
            noise_sigma_norm=sigma_norm,
        )
        out_full = stitch_roi(center_raw, enhanced_sub, roi) if roi is not None else enhanced_sub
        clip_rep = compute_clipping_report(center_raw, out_full, info.bit_depth)
        tel.update({"temporal_window": 5, "window_indices": win_indices, **sig_meta})
        return out_full, clip_rep, warnings, tel


class RestormerDenoiseOperation(BaseAIOperation):
    model_id = "restormer_denoise"
    name = "ai_denoise_restormer"
    category = "ai_denoise"
    display_name = "AI Denoise: Restormer (Real Noise)"

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return self._base_schema()


class RestormerDerainOperation(BaseAIOperation):
    model_id = "restormer_derain"
    name = "ai_derain_restormer"
    category = "ai_weather"
    display_name = "AI Weather: Restormer Deraining"

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return self._base_schema()


class AODNetDehazeOperation(BaseAIOperation):
    model_id = "aodnet_dehaze"
    name = "ai_dehaze_aodnet"
    category = "ai_dehaze"
    display_name = "AI Dehaze: AOD-Net"

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return self._base_schema()


AI_OPERATION_CLASSES = (
    ZeroDCEPlusPlusOperation,
    RetinexFormerOperation,
    FastDVDnetOperation,
    RestormerDenoiseOperation,
    RestormerDerainOperation,
    AODNetDehazeOperation,
)

_REGISTERED = False


def register_ai_operations() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    for cls in AI_OPERATION_CLASSES:
        inst = cls()
        if not OPERATION_REGISTRY.has(inst.name):
            OPERATION_REGISTRY.register(inst)
    _REGISTERED = True


register_ai_operations()
