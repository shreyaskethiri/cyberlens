"""Base M5 operation interface with Math Card, tier, determinism, and ROI handling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m5_standalone.core.color import extract_roi, stitch_roi
from m5_standalone.core.types import (
    ClippingReport,
    DeterminismClass,
    FrameContext,
    FrameFormatInfo,
    OperationalTier,
    ProvenanceClass,
)
from m5_standalone.core.validation import (
    compute_clipping_report,
    infer_frame_format,
    validate_supported_bit_depth,
)


class M5Operation(ABC):
    """Abstract base class for every standalone M5 photometric operation."""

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
        return ProvenanceClass.TRADITIONAL_ENHANCEMENT

    @property
    def allowed_bit_depths(self) -> Tuple[int, ...]:
        return (8, 10, 12, 16, 32)

    @property
    def requires_color(self) -> bool:
        return False

    @property
    def is_temporal(self) -> bool:
        return False

    @property
    def temporal_radius_param(self) -> Optional[str]:
        return None

    @property
    def param_schema(self) -> Dict[str, Dict[str, Any]]:
        """UI and validation schema for each parameter."""
        return {}

    @property
    @abstractmethod
    def math_card(self) -> Dict[str, Any]:
        pass

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and normalize parameter dictionary."""
        return dict(params or {})

    def validate_input(self, frame: np.ndarray, fmt: Optional[FrameFormatInfo] = None) -> FrameFormatInfo:
        info = fmt or infer_frame_format(frame)
        validate_supported_bit_depth(info, self.allowed_bit_depths, self.name)
        is_single_ch = (info.channels == 1) or (frame.ndim == 2) or (info.color_space == "GRAY")
        if self.requires_color and is_single_ch:
            raise ValueError(
                f"Operation '{self.name}' requires 3-channel color input (BGR/RGB); single-channel GRAY is unsupported."
            )
        return info

    @abstractmethod
    def _apply_core(
        self,
        frame: np.ndarray,
        fmt: FrameFormatInfo,
        params: Dict[str, Any],
        ctx: Optional[FrameContext] = None,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """Apply operation to full frame or ROI slice, returning `(out_array, warnings, telemetry)`."""
        pass

    def apply(
        self,
        frame: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        *,
        fmt: Optional[FrameFormatInfo] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        ctx: Optional[FrameContext] = None,
    ) -> Tuple[np.ndarray, ClippingReport, List[str], Dict[str, Any]]:
        clean_params = self.validate_params(params or {})
        info = self.validate_input(frame, fmt)
        sub_frame, validated_roi = extract_roi(frame, roi)
        sub_fmt = info
        if validated_roi is not None:
            sub_fmt = info.model_copy(update={"width": sub_frame.shape[1], "height": sub_frame.shape[0]})
        enhanced_sub, warnings, telemetry = self._apply_core(sub_frame, sub_fmt, clean_params, ctx)
        if validated_roi is not None:
            telemetry = {**telemetry, "roi_applied": validated_roi}
        if enhanced_sub.shape != sub_frame.shape or enhanced_sub.dtype != sub_frame.dtype:
            raise RuntimeError(
                f"Operation '{self.name}' altered output shape/dtype unexpectedly: "
                f"{sub_frame.shape}/{sub_frame.dtype} -> {enhanced_sub.shape}/{enhanced_sub.dtype}"
            )
        out = stitch_roi(frame, enhanced_sub, validated_roi)
        clipping = compute_clipping_report(frame, out, info.bit_depth)
        if clipping.excessive_clipping_warning and clipping.message:
            warnings = [*warnings, clipping.message]
        return out, clipping, warnings, telemetry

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
    ) -> Tuple[np.ndarray, ClippingReport, List[str], Dict[str, Any]]:
        """Default temporal wrapper delegates to single-frame apply; temporal ops override."""
        return self.apply(frames[center_index], params, fmt=fmt, roi=roi, ctx=ctx)
