"""Unified registry of all M5 traditional photometric and temporal operations."""

from __future__ import annotations

from typing import Dict, List

from m5_standalone.operations.base import M5Operation
from m5_standalone.operations.brightness_exposure import (
    AutoGammaOperation,
    BlackLevelOperation,
    BrightnessOperation,
    DynamicRangeNormOperation,
    ExposureOperation,
    ExposureSelectFuseOperation,
    GammaOperation,
    HighlightPreservationOperation,
    ShadowEnhancementOperation,
    WhiteLevelOperation,
)
from m5_standalone.operations.color_restoration import (
    ChannelCorrectionOperation,
    ColorCastReductionOperation,
    ColorTemperatureOperation,
    GrayWorldOperation,
    LuminancePreservingColorOperation,
    SaturationOperation,
    WhiteBalanceOperation,
)
from m5_standalone.operations.contrast import (
    AdaptiveLocalContrastOperation,
    CLAHEOperation,
    HistogramEqualizationOperation,
    HistogramStretchOperation,
    LinearContrastOperation,
    LocalIlluminationCorrectionOperation,
    MultiScaleRetinexOperation,
    PercentileNormalizeOperation,
)
from m5_standalone.operations.dehaze import DarkChannelDehazeOperation
from m5_standalone.operations.spatial_denoise import (
    AnscombeVSTDenoiseOperation,
    BM3DDenoiseOperation,
    BilateralDenoiseOperation,
    GaussianDenoiseOperation,
    MedianDenoiseOperation,
    NLMDenoiseOperation,
)
from m5_standalone.operations.temporal_denoise import (
    DerainTemporalOperation,
    TemporalAverageOperation,
    TemporalMedianOperation,
    TemporalMotionAwareOperation,
    TemporalReliabilityAwareOperation,
    TemporalSceneAwareOperation,
)


class M5OperationRegistry:
    def __init__(self) -> None:
        self._ops: Dict[str, M5Operation] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        ops: List[M5Operation] = [
            # 6.1 Brightness & Exposure
            BrightnessOperation(),
            ExposureOperation(),
            GammaOperation(),
            AutoGammaOperation(),
            BlackLevelOperation(),
            WhiteLevelOperation(),
            DynamicRangeNormOperation(),
            HighlightPreservationOperation(),
            ShadowEnhancementOperation(),
            ExposureSelectFuseOperation(),
            # 6.2 Contrast Enhancement
            LinearContrastOperation(),
            HistogramStretchOperation(),
            HistogramEqualizationOperation(),
            CLAHEOperation(),
            AdaptiveLocalContrastOperation(),
            PercentileNormalizeOperation(),
            LocalIlluminationCorrectionOperation(),
            MultiScaleRetinexOperation(),
            # 6.3 Colour Restoration
            WhiteBalanceOperation(),
            GrayWorldOperation(),
            ColorCastReductionOperation(),
            SaturationOperation(),
            ColorTemperatureOperation(),
            ChannelCorrectionOperation(),
            LuminancePreservingColorOperation(),
            # 6.4 Spatial Noise Reduction
            GaussianDenoiseOperation(),
            MedianDenoiseOperation(),
            BilateralDenoiseOperation(),
            NLMDenoiseOperation(),
            BM3DDenoiseOperation(),
            AnscombeVSTDenoiseOperation(),
            # 6.5 Temporal Noise Reduction
            TemporalAverageOperation(),
            TemporalMedianOperation(),
            TemporalMotionAwareOperation(),
            TemporalReliabilityAwareOperation(),
            TemporalSceneAwareOperation(),
            DerainTemporalOperation(),
            # 7.4 Classical Fog / Haze Removal
            DarkChannelDehazeOperation(),
        ]
        for op in ops:
            self._ops[op.name] = op

    def register(self, op: M5Operation) -> None:
        self._ops[op.name] = op

    def get(self, name: str) -> M5Operation:
        if name not in self._ops:
            raise KeyError(f"Unknown M5 operation '{name}'")
        return self._ops[name]

    def has(self, name: str) -> bool:
        return name in self._ops

    def list_catalog(self) -> List[Dict[str, object]]:
        return [
            {
                "name": op.name,
                "display_name": op.display_name,
                "category": op.category,
                "version": op.version,
                "tier": op.default_tier.value,
                "default_tier": op.default_tier.value,
                "determinism_class": op.determinism_class.value,
                "provenance_class": op.provenance_class.value,
                "is_temporal": op.is_temporal,
                "requires_color": op.requires_color,
                "allowed_bit_depths": list(op.allowed_bit_depths),
                "param_schema": op.param_schema,
                "math_card": op.math_card,
            }
            for op in self._ops.values()
        ]


OPERATION_REGISTRY = M5OperationRegistry()
