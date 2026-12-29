"""Base class for all M6 detail restoration, SR, deblurring & compression operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m6_standalone.core.color import extract_roi, stitch_roi
from m6_standalone.core.types import (
    DeterminismClass,
    FrameFormatInfo,
    M6Context,
    OperationalTier,
    ProvenanceClass,
)
from m6_standalone.core.validation import infer_frame_format, validate_supported_bit_depth


class M6Operation(ABC):
    """Abstract base class for every standalone M6 restoration operation."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    @abstractmethod
    def category(self) -> str:
        pass

    @property
    @abstractmethod
    def display_name(self) -> str:
        pass

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def provenance_class(self) -> ProvenanceClass:
        return ProvenanceClass.TRADITIONAL_RESTORATION

    @property
    def allowed_bit_depths(self) -> Tuple[int, ...]:
        return (8, 10, 12, 16, 32)

    @property
    def is_temporal(self) -> bool:
        return False

    @property
    def is_super_resolution(self) -> bool:
        return False

    @property
    def requires_color(self) -> bool:
        return False

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        return {}

    @property
    @abstractmethod
    def math_card(self) -> Dict[str, Any]:
        pass

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return dict(params or {})

    def validate_input(self, frame: np.ndarray, fmt: Optional[FrameFormatInfo] = None) -> FrameFormatInfo:
        info = fmt or infer_frame_format(frame)
        validate_supported_bit_depth(info, self.allowed_bit_depths, self.name)
        is_single = (info.channels == 1) or (frame.ndim == 2) or (info.color_space == "GRAY")
        if self.requires_color and is_single:
            raise ValueError(f"Operation '{self.name}' requires 3-channel color input (BGR/RGB).")
        return info

    @abstractmethod
    def _apply_core(
        self,
        frame: np.ndarray,
        fmt: FrameFormatInfo,
        params: Dict[str, Any],
        ctx: Optional[M6Context] = None,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        pass

    def apply(
        self,
        frame: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        ctx: Optional[M6Context] = None,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """Execute operation on full frame or ROI sub-crop.

        For non-upscaling ops, ROI output stitches cleanly back onto original full-resolution canvas.
        For upscaling/SR ops when ROI is provided, returns the scaled ROI directly (mapped coordinates recorded).
        """
        clean_params = self.validate_params(params or {})
        info = self.validate_input(frame, fmt)
        sub_frame, vroi = extract_roi(frame, roi)
        sub_fmt = info
        if vroi is not None:
            sub_fmt = info.model_copy(update={"width": sub_frame.shape[1], "height": sub_frame.shape[0]})

        enhanced_sub, warnings, telemetry = self._apply_core(sub_frame, sub_fmt, clean_params, ctx)
        telemetry = dict(telemetry)
        if vroi is not None:
            telemetry["roi_applied"] = vroi

        if enhanced_sub.dtype != sub_frame.dtype:
            raise RuntimeError(
                f"Operation '{self.name}' changed dtype unexpectedly: {sub_frame.dtype} -> {enhanced_sub.dtype}"
            )

        if self.is_super_resolution:
            # SR alters spatial dimensions; ROI mode deliberately outputs upscaled crop to keep RAM bounded
            return enhanced_sub, warnings, telemetry

        if enhanced_sub.shape != sub_frame.shape:
            raise RuntimeError(
                f"Non-SR operation '{self.name}' changed spatial shape: {sub_frame.shape} -> {enhanced_sub.shape}"
            )
        out = stitch_roi(frame, enhanced_sub, vroi)
        return out, warnings, telemetry

    def apply_window(
        self,
        frames: List[np.ndarray],
        center_index: int,
        params: Optional[Dict[str, Any]] = None,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        scene_ids: Optional[List[int]] = None,
        ctx: Optional[M6Context] = None,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        return self.apply(frames[center_index], params, fmt=fmt, roi=roi, ctx=ctx)
