"""Unified M6 operations package (classical + multi-frame + AI runners)."""

from __future__ import annotations

from typing import Dict, List

from m6_standalone.operations.base import M6Operation
from m6_standalone.operations.compression_ops import (
    DeringingSuppressOperation,
    H26xDeblockOperation,
    MosquitoNoiseReduceOperation,
    QPAdaptiveCompressionCleanOperation,
)
from m6_standalone.operations.deblur_ops import (
    DefocusDeblurOperation,
    MotionDeblurClassicalOperation,
    RichardsonLucyDeblurOperation,
    WienerDeblurOperation,
)
from m6_standalone.operations.fusion_ops import (
    MultiFrameFusionOperation,
    MultiFrameMAPSuperResOperation,
)
from m6_standalone.operations.sharpening import (
    AdaptiveLocalSharpenOperation,
    EdgeAwareSharpenOperation,
    HighBoostFilterOperation,
    LaplacianSharpenOperation,
    NoiseAwareSharpenOperation,
    UnsharpMaskOperation,
)
from m6_standalone.operations.upscale_ops import (
    UpscaleBicubicOperation,
    UpscaleBilinearOperation,
    UpscaleLanczosOperation,
    UpscaleNearestOperation,
)
from m6_standalone.operations.ai_ops import (
    BasicVSRPlusPlusOperation,
    OpenCVNAFNetMotionDeblurOperation,
    RealESRGANX2PlusOperation,
    RealESRGANX4PlusOperation,
    RealESRGeneralX4V3Operation,
    RealESRNetX4PlusOperation,
    RestormerDefocusDeblurOperation,
    RestormerMotionDeblurOperation,
    SwinIRColorCAROperation,
    SwinIRLightweightX4Operation,
)


class M6OperationRegistry:
    def __init__(self) -> None:
        self._ops: Dict[str, M6Operation] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        ops: List[M6Operation] = [
            # 9.1 Sharpening (6)
            UnsharpMaskOperation(),
            HighBoostFilterOperation(),
            LaplacianSharpenOperation(),
            EdgeAwareSharpenOperation(),
            NoiseAwareSharpenOperation(),
            AdaptiveLocalSharpenOperation(),
            # 9.2 - 9.5 Classical Deblurring (4)
            WienerDeblurOperation(),
            RichardsonLucyDeblurOperation(),
            DefocusDeblurOperation(),
            MotionDeblurClassicalOperation(),
            # 10 Compression Restoration (4)
            H26xDeblockOperation(),
            DeringingSuppressOperation(),
            MosquitoNoiseReduceOperation(),
            QPAdaptiveCompressionCleanOperation(),
            # 12.1 Traditional Upscaling (4)
            UpscaleNearestOperation(),
            UpscaleBilinearOperation(),
            UpscaleBicubicOperation(),
            UpscaleLanczosOperation(),
            # 13 Multi-Frame Fusion & MAP Super-Resolution (2)
            MultiFrameFusionOperation(),
            MultiFrameMAPSuperResOperation(),
            # 11, 12.2, 12.3 & 14 AI Models (10: 3 Deblur, 1 CAR, 5 SR, 1 VSR)
            RestormerMotionDeblurOperation(),
            RestormerDefocusDeblurOperation(),
            OpenCVNAFNetMotionDeblurOperation(),
            SwinIRColorCAROperation(),
            SwinIRLightweightX4Operation(),
            RealESRNetX4PlusOperation(),
            RealESRGANX4PlusOperation(),
            RealESRGANX2PlusOperation(),
            RealESRGeneralX4V3Operation(),
            BasicVSRPlusPlusOperation(),
        ]
        for op in ops:
            self._ops[op.name] = op

    def register(self, op: M6Operation) -> None:
        self._ops[op.name] = op

    def has(self, name: str) -> bool:
        return name in self._ops

    def get(self, name: str) -> M6Operation:
        if name not in self._ops:
            raise KeyError(f"Unknown M6 operation '{name}'")
        return self._ops[name]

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
                "is_super_resolution": op.is_super_resolution,
                "requires_color": op.requires_color,
                "allowed_bit_depths": list(op.allowed_bit_depths),
                "param_schema": op.param_schema,
                "math_card": op.math_card,
            }
            for op in self._ops.values()
        ]


OPERATION_REGISTRY = M6OperationRegistry()
