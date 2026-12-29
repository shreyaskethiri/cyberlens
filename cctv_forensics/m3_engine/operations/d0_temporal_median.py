"""
M3: D0 Operation - Temporal Median Denoising.
Determinism: D0 (Bit-exact).
Tier: Evidentiary.
Takes temporal median across adjacent frames without spatial blurring.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.operations.base import BaseOperation


class TemporalMedianDenoiseOperation(BaseOperation):
    @property
    def name(self) -> str:
        return "temporal_median_denoise"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def determinism_class(self) -> DeterminismClass:
        return DeterminismClass.D0

    @property
    def default_tier(self) -> OperationalTier:
        return OperationalTier.EVIDENTIARY

    @property
    def math_card(self) -> Dict[str, Any]:
        return {
            "algorithm": "Temporal Sliding-Window Median Filter",
            "formula": "I_denoised(t, y, x) = median({I(t+k, y, x) | k in [-window, +window]})",
            "assumptions": "Camera is stationary or aligned; zero-mean independent sensor noise."
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        window_radius = params.get("window_radius", 1)
        if not isinstance(window_radius, int) or window_radius < 1 or window_radius > 10:
            raise ValueError("window_radius must be an integer between 1 and 10")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        radius = params.get("window_radius", 1)
        n_frames = len(input_frames)
        output = []

        for i in range(n_frames):
            start_idx = max(0, i - radius)
            end_idx = min(n_frames, i + radius + 1)
            stack = np.stack(input_frames[start_idx:end_idx], axis=0)
            med = np.median(stack, axis=0).astype(np.uint8)
            output.append(med)

        return output

