"""Section 13: M6Operation wrappers for Multi-Frame Fusion and Subpixel MAP Super-Resolution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m6_standalone.core.types import (
    BlurKernelSpec,
    ConsistencyVerdict,
    DeterminismClass,
    FrameFormatInfo,
    M6Context,
    OperationalTier,
    ProvenanceClass,
)
from m6_standalone.core.validation import validate_finite_float, validate_int_range
from m6_standalone.fusion.multiframe import (
    fuse_multiframe_observations,
    super_resolve_multiframe_map,
)
from m6_standalone.operations.base import M6Operation


class MultiFrameFusionOperation(M6Operation):
    name = "multiframe_fusion"
    category = "multiframe_fusion"
    display_name = "Multi-Frame Robust Detail Fusion (Evidentiary)"

    @property
    def is_temporal(self) -> bool:
        return True

    @property
    def provenance_class(self) -> ProvenanceClass:
        return ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION

    param_schema = {
        "window_radius": {"type": "int", "min": 1, "max": 12, "step": 1, "default": 4, "label": "Frame Radius"},
        "fusion_method": {
            "type": "select",
            "options": ["robust_huber", "occlusion_aware", "weighted_mean", "median"],
            "default": "robust_huber",
            "label": "Fusion Rule",
        },
        "alignment_method": {
            "type": "select",
            "options": ["phase_correlation", "ecc_affine", "feature_homography", "farneback_flow", "pre_aligned"],
            "default": "phase_correlation",
            "label": "Alignment Method",
        },
        "occlusion_threshold": {"type": "float", "min": 0.02, "max": 0.3, "step": 0.01, "default": 0.08, "label": "Occlusion Reject Threshold"},
        "max_residual": {"type": "float", "min": 0.02, "max": 0.35, "step": 0.02, "default": 0.14, "label": "Max Alignment Residual"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "Quality-Gated Multi-Frame Registration & Huber-Robust Fusion (D0)",
            "formula": "I_out = sum_{k in accepted} w_k * I_k(M_k(x)) / sum w_k; outliers down-weighted via Huber M-estimator",
            "assumptions": "Fuses compatible same-scene frames only; rejects scene cuts, saturated frames, and bad alignment residuals.",
        }

    def validate_params(self, params):
        fm = str(params.get("fusion_method", "robust_huber")).lower()
        if fm not in {"robust_huber", "occlusion_aware", "weighted_mean", "median", "validity_mask_aware"}:
            raise ValueError(f"Unsupported fusion_method '{fm}'")
        am = str(params.get("alignment_method", "phase_correlation")).lower()
        if am not in {"phase_correlation", "ecc_affine", "feature_homography", "farneback_flow", "pre_aligned"}:
            raise ValueError(f"Unsupported alignment_method '{am}'")
        return {
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 4), 1, 15),
            "fusion_method": fm,
            "alignment_method": am,
            "occlusion_threshold": validate_finite_float("occlusion_threshold", params.get("occlusion_threshold", 0.08), 0.01, 0.4),
            "max_residual": validate_finite_float("max_residual", params.get("max_residual", 0.14), 0.01, 0.5),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        return (
            frame.copy(),
            ["INSUFFICIENT_INFORMATION: Multi-frame fusion invoked on single frame without neighbor window; returned untouched anchor."],
            {"verdict": ConsistencyVerdict.INSUFFICIENT_INFORMATION.value, "fallback_single_frame": True},
        )

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean = self.validate_params(params or {})
        info = self.validate_input(frames[center_index], fmt)
        sub_frames = frames
        vroi = roi
        if roi is not None:
            from m6_standalone.core.color import extract_roi
            sub_frames = [extract_roi(fr, roi)[0] for fr in frames]
            _, vroi = extract_roi(frames[center_index], roi)
            sub_fmt = info.model_copy(update={"width": sub_frames[center_index].shape[1], "height": sub_frames[center_index].shape[0]})
        else:
            sub_fmt = info

        ext_t = ctx.m4_transforms if ctx else None
        ext_vm = ctx.m4_validity_masks if ctx else None
        out_dict = fuse_multiframe_observations(
            sub_frames,
            center_index,
            sub_fmt,
            method=clean["fusion_method"],
            alignment_method=clean["alignment_method"],
            scene_ids=scene_ids,
            external_transforms=ext_t,
            validity_masks=ext_vm,
            occlusion_threshold=clean["occlusion_threshold"],
            max_residual=clean["max_residual"],
        )
        fused_sub = out_dict["fused_frame"]
        if vroi is not None:
            from m6_standalone.core.color import stitch_roi
            final = stitch_roi(frames[center_index], fused_sub, vroi)
        else:
            final = fused_sub
        return final, out_dict["warnings"], {
            "verdict": out_dict["verdict"],
            "contributors": out_dict["contributors"],
            "summary": out_dict["summary"],
            "support_mean": float(out_dict["support_map"].mean()),
        }


class MultiFrameMAPSuperResOperation(M6Operation):
    name = "multiframe_sr"
    category = "multiframe_fusion"
    display_name = "Multi-Frame Subpixel MAP Super-Resolution (Evidentiary)"

    @property
    def is_temporal(self) -> bool:
        return True

    @property
    def is_super_resolution(self) -> bool:
        return True

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def provenance_class(self) -> ProvenanceClass:
        return ProvenanceClass.MULTIFRAME_OBSERVATION_FUSION

    param_schema = {
        "scale_factor": {"type": "select", "options": ["2", "3", "4"], "default": "2", "label": "SR Scale (2x/3x/4x)"},
        "iterations": {"type": "int", "min": 4, "max": 30, "step": 1, "default": 12, "label": "MAP/IBP Iterations"},
        "tv_reg": {"type": "float", "min": 0.0, "max": 0.08, "step": 0.002, "default": 0.015, "label": "TV Regularization"},
        "alignment_method": {
            "type": "select",
            "options": ["phase_correlation", "ecc_affine", "feature_homography", "farneback_flow"],
            "default": "phase_correlation",
            "label": "Subpixel Registration",
        },
        "window_radius": {"type": "int", "min": 2, "max": 12, "step": 1, "default": 5, "label": "Frame Radius"},
        "require_diversity": {"type": "bool", "default": True, "label": "Require Subpixel Shift Diversity"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "Physics-Informed Subpixel MAP Iterative Back-Projection + TV Prior (D0)",
            "formula": "argmin_x sum_k w_k ||D B_k M_k x - y_k||_2^2 + lambda_tv * TV(x)",
            "assumptions": "Requires multiple unaliased frames with subpixel shift diversity; returns INSUFFICIENT_INFORMATION otherwise.",
        }

    def validate_params(self, params):
        sf = int(float(params.get("scale_factor", 2)))
        if sf not in (2, 3, 4):
            raise ValueError(f"multiframe_sr scale_factor must be 2, 3, or 4; got {sf}")
        am = str(params.get("alignment_method", "phase_correlation")).lower()
        if am not in {"phase_correlation", "ecc_affine", "feature_homography", "farneback_flow", "pre_aligned"}:
            raise ValueError(f"Unsupported alignment_method '{am}'")
        return {
            "scale_factor": sf,
            "iterations": validate_int_range("iterations", params.get("iterations", 12), 2, 40),
            "tv_reg": validate_finite_float("tv_reg", params.get("tv_reg", 0.015), 0.0, 0.1),
            "alignment_method": am,
            "window_radius": validate_int_range("window_radius", params.get("window_radius", 5), 1, 15),
            "require_diversity": bool(params.get("require_diversity", True)),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        import cv2
        sf = params["scale_factor"]
        h, w = frame.shape[:2]
        bic = cv2.resize(frame, (w * sf, h * sf), interpolation=cv2.INTER_CUBIC)
        return (
            bic,
            ["INSUFFICIENT_INFORMATION: Multi-frame SR called on single frame; fell back to bicubic display scale."],
            {"verdict": ConsistencyVerdict.INSUFFICIENT_INFORMATION.value, "native_scale": sf, "applied_scale": sf, "fallback_to_bicubic": True},
        )

    def apply_window(self, frames, center_index, params=None, *, fmt=None, roi=None, scene_ids=None, ctx=None):
        clean = self.validate_params(params or {})
        info = self.validate_input(frames[center_index], fmt)
        sub_frames = frames
        if roi is not None:
            from m6_standalone.core.color import extract_roi
            sub_frames = [extract_roi(fr, roi)[0] for fr in frames]
            sub_fmt = info.model_copy(update={"width": sub_frames[center_index].shape[1], "height": sub_frames[center_index].shape[0]})
        else:
            sub_fmt = info

        ext_t = ctx.m4_transforms if ctx else None
        out_dict = super_resolve_multiframe_map(
            sub_frames,
            center_index,
            sub_fmt,
            scale_factor=clean["scale_factor"],
            iterations=clean["iterations"],
            tv_reg=clean["tv_reg"],
            alignment_method=clean["alignment_method"],
            scene_ids=scene_ids,
            external_transforms=ext_t,
            require_diversity=clean["require_diversity"],
        )
        return out_dict["sr_frame"], out_dict["warnings"], {
            "verdict": out_dict["verdict"],
            "native_scale": clean["scale_factor"],
            "applied_scale": clean["scale_factor"],
            "contributors": out_dict["contributors"],
            "summary": out_dict["summary"],
        }
