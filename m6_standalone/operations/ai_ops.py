"""Sections 11, 12.2, 12.3 & 14: M6Operation wrappers for all 10 pretrained M6 AI models (STRICTLY LEAD TIER)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m6_standalone.core.color import from_normalized_float, to_normalized_float
from m6_standalone.core.types import (
    DeterminismClass,
    FrameFormatInfo,
    M6Context,
    OperationalTier,
    ProvenanceClass,
)
from m6_standalone.core.validation import validate_finite_float, validate_int_range
from m6_standalone.inference.runners import run_single_image_ai_model, run_temporal_ai_vsr
from m6_standalone.models.registry import get_model_spec
from m6_standalone.operations.base import M6Operation


class _BaseM6SingleFrameAIOperation(M6Operation):
    _model_id: str = ""
    _category: str = ""
    _is_sr: bool = False

    @property
    def name(self) -> str:
        return get_model_spec(self._model_id).operation_name

    @property
    def category(self) -> str:
        return self._category

    @property
    def display_name(self) -> str:
        return get_model_spec(self._model_id).display_name

    @property
    def determinism_class(self) -> DeterminismClass:
        spec = get_model_spec(self._model_id)
        return DeterminismClass.D2 if spec.is_generative else DeterminismClass.D1

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.LEAD

    @property
    def provenance_class(self) -> ProvenanceClass:
        spec = get_model_spec(self._model_id)
        return ProvenanceClass.GENERATIVE_SR_LEAD if spec.is_generative else ProvenanceClass.NEURAL_RESTORATION

    @property
    def is_super_resolution(self) -> bool:
        return self._is_sr

    @property
    def requires_color(self) -> bool:
        return True

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        spec = get_model_spec(self._model_id)
        schema: Dict[str, Dict[str, Any]] = {
            "runtime": {
                "type": "select",
                "options": ["auto"] + list(spec.supported_runtimes),
                "default": spec.recommended_runtime,
                "label": "Inference Runtime",
            },
            "device": {
                "type": "select",
                "options": ["auto", "cpu", "gpu"],
                "default": "cpu",
                "label": "Target Device",
            },
            "tile_size": {
                "type": "int",
                "min": 64,
                "max": 512,
                "step": 32,
                "default": spec.default_tile_size,
                "label": "Tile Size (px)",
            },
        }
        if self._is_sr:
            if spec.native_scale == 4:
                schema["target_scale"] = {"type": "select", "options": ["2", "3", "4"], "default": "4", "label": "Output SR Scale"}
            else:
                schema["target_scale"] = {"type": "select", "options": ["2"], "default": "2", "label": "Output SR Scale"}
        return schema

    @property
    def math_card(self) -> Dict[str, Any]:
        spec = get_model_spec(self._model_id)
        return {
            "algorithm": f"{spec.display_name} ({spec.paper_or_reference})",
            "formula": f"y = f_theta(x) [{spec.license}; {'GENERATIVE GAN' if spec.is_generative else 'Learned Fidelity'}]",
            "assumptions": spec.limitations,
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        spec = get_model_spec(self._model_id)
        rt = str(params.get("runtime", spec.recommended_runtime)).lower()
        if rt not in {"auto", "pytorch", "onnxruntime", "openvino"}:
            raise ValueError(f"Unsupported runtime '{rt}'")
        dev = str(params.get("device", "cpu")).lower()
        if dev not in {"auto", "cpu", "gpu", "dml", "cuda"}:
            raise ValueError(f"Unsupported device '{dev}'")
        ts = validate_int_range("tile_size", params.get("tile_size", spec.default_tile_size), 0, 1024)
        out: Dict[str, Any] = {"runtime": rt, "device": dev, "tile_size": ts}
        if self._is_sr:
            ts_scale = int(float(params.get("target_scale", spec.native_scale)))
            if ts_scale not in (2, 3, 4):
                raise ValueError(f"Unsupported target_scale '{ts_scale}'")
            out["target_scale"] = ts_scale
        return out

    def _apply_core(self, frame: np.ndarray, fmt: FrameFormatInfo, params: Dict[str, Any], ctx: Optional[M6Context] = None) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        spec = get_model_spec(self._model_id)
        out_arr, tel = run_single_image_ai_model(
            self._model_id,
            frame,
            fmt,
            runtime=params["runtime"],
            device=params["device"],
            tile_size=params["tile_size"] if params["tile_size"] > 0 else None,
            target_scale=params.get("target_scale"),
        )
        warnings: List[str] = []
        if spec.is_generative:
            warnings.append(
                f"GENERATIVE_SR_LEAD_ONLY: '{spec.display_name}' uses GAN loss that can hallucinate plausible strokes/textures; do not use as primary identification evidence."
            )
        if self._model_id == "swinir_color_car_jpeg40":
            warnings.append(
                "DOMAIN_MISMATCH_NOTE: SwinIR-CAR was trained on JPEG Q40 still images rather than H.264/H.265 video inter-prediction artifacts."
            )
        if fmt.bit_depth > 8:
            warnings.append(
                f"AI_MODEL_8BIT_DOMAIN_NOTE: Input {fmt.bit_depth}-bit values normalized to [0,1] float for neural inference and mapped back; network weights trained on 8-bit imagery."
            )
        if ctx is not None and ctx.is_ir_monochrome:
            warnings.append("IR_MONOCHROME_AI_NOTICE: Verify chroma neutrality of AI output; do not rely on inferred colors.")
        return out_arr, warnings, tel


# --- AI Deblurring (3) ---
class RestormerMotionDeblurOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "restormer_motion_deblur"
    _category = "ai_deblurring"


class RestormerDefocusDeblurOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "restormer_defocus_deblur"
    _category = "ai_deblurring"


class OpenCVNAFNetMotionDeblurOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "opencv_nafnet_motion_deblur"
    _category = "ai_deblurring"


# --- AI Compression Artifact Restoration (1) ---
class SwinIRColorCAROperation(_BaseM6SingleFrameAIOperation):
    _model_id = "swinir_color_car_jpeg40"
    _category = "ai_compression"


# --- AI Super-Resolution (5) ---
class SwinIRLightweightX4Operation(_BaseM6SingleFrameAIOperation):
    _model_id = "swinir_lightweight_x4"
    _category = "ai_super_resolution"
    _is_sr = True


class RealESRNetX4PlusOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "realesrnet_x4plus"
    _category = "ai_super_resolution"
    _is_sr = True


class RealESRGANX4PlusOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "realesrgan_x4plus"
    _category = "ai_super_resolution"
    _is_sr = True


class RealESRGANX2PlusOperation(_BaseM6SingleFrameAIOperation):
    _model_id = "realesrgan_x2plus"
    _category = "ai_super_resolution"
    _is_sr = True


class RealESRGeneralX4V3Operation(_BaseM6SingleFrameAIOperation):
    _model_id = "realesr_general_x4v3"
    _category = "ai_super_resolution"
    _is_sr = True


# --- AI Video Super-Resolution (Temporal BasicVSR++) (1) ---
class BasicVSRPlusPlusOperation(M6Operation):
    name = "ai_vsr_basicvsr_plusplus"
    category = "ai_video_sr"
    display_name = "BasicVSR++ (Temporal Bidirectional Video SR)"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D1

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.LEAD

    @property
    def provenance_class(self) -> ProvenanceClass:
        return ProvenanceClass.NEURAL_RESTORATION

    @property
    def is_temporal(self) -> bool:
        return True

    @property
    def is_super_resolution(self) -> bool:
        return True

    @property
    def requires_color(self) -> bool:
        return True

    param_schema = {
        "target_scale": {"type": "select", "options": ["2", "3", "4"], "default": "2", "label": "Output SR Scale"},
        "window_radius": {"type": "int", "min": 1, "max": 4, "step": 1, "default": 2, "label": "Temporal Radius (frames)"},
        "runtime": {"type": "select", "options": ["pytorch"], "default": "pytorch", "label": "Runtime"},
        "device": {"type": "select", "options": ["cpu"], "default": "cpu", "label": "Device"},
        "tile_size": {"type": "int", "min": 96, "max": 320, "step": 32, "default": 160, "label": "Tile Size (px)"},
    }

    @property
    def math_card(self) -> Dict[str, Any]:
        spec = get_model_spec("basicvsr_plusplus")
        return {
            "algorithm": "BasicVSR++ Second-Order Grid Propagation + Modulated Deformable Alignment (CPU grid_sample)",
            "formula": "h_t^p = F(h_{t+-1}, h_{t+-2}, SPyNet, DeformAlign(offset, mask)); Y_t = Upsample(Conv(concat h_t))",
            "assumptions": spec.limitations,
        }

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ts_scale = int(float(params.get("target_scale", 2)))
        if ts_scale not in (2, 3, 4):
            raise ValueError(f"Unsupported target_scale '{ts_scale}'")
        return {
            "target_scale": ts_scale,
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 2), 1, 5),
            "runtime": "pytorch",
            "device": "cpu",
            "tile_size": validate_int_range("tile_size", params.get("tile_size", 160), 0, 512),
        }

    def _apply_core(self, frame: np.ndarray, fmt: FrameFormatInfo, params: Dict[str, Any], ctx: Optional[M6Context] = None) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        return self.apply_window([frame], 0, params, fmt=fmt, ctx=ctx)

    def apply_window(self, frames: List[np.ndarray], center_index: int, params: Optional[Dict[str, Any]] = None, *, fmt: Optional[FrameFormatInfo] = None, roi: Optional[Tuple[int, int, int, int]] = None, scene_ids: Optional[List[int]] = None, ctx: Optional[M6Context] = None) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        clean = self.validate_params(params or {})
        c_idx = max(0, min(len(frames) - 1, int(center_index)))
        info = self.validate_input(frames[c_idx], fmt)
        sub_frames = frames
        vroi = roi
        if roi is not None:
            from m6_standalone.core.color import extract_roi
            sub_frames = [extract_roi(fr, roi)[0] for fr in frames]
            _, vroi = extract_roi(frames[c_idx], roi)
            sub_fmt = info.model_copy(update={"width": sub_frames[c_idx].shape[1], "height": sub_frames[c_idx].shape[0]})
        else:
            sub_fmt = info

        out_sub, warnings, tel = run_temporal_ai_vsr(
            "basicvsr_plusplus",
            sub_frames,
            c_idx,
            sub_fmt,
            runtime=clean["runtime"],
            device=clean["device"],
            tile_size=clean["tile_size"] if clean["tile_size"] > 0 else None,
            target_scale=clean["target_scale"],
            scene_ids=scene_ids,
        )
        # Note for SR ops on ROI: return full HR ROI when user explicitly targets ROI inspection!
        # Wait: matching UpscaleOperation & MultiFrameMAPSR convention, when roi is applied, return the scaled ROI cleanly!
        if vroi is not None:
            tel["roi_applied"] = list(vroi)
        return out_sub, warnings, tel
