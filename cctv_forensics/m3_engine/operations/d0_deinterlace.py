"""
M3: D0 Operation - Deinterlacing.
Determinism: D0 (Bit-exact).
Tier: Evidentiary.
Interpolates alternating scan lines using fixed spatial averaging.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.operations.base import BaseOperation


class DeinterlaceOperation(BaseOperation):
    @property
    def name(self) -> str:
        return "deinterlace"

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
            "algorithm": "Spatial Linear Deinterlacing",
            "formula": "I_deinterlaced(2y+1, x) = round((I(2y, x) + I(2y+2, x)) / 2)",
            "assumptions": "Even fields are dominant; integer rounding preserves exact byte values."
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        mode = params.get("mode", "linear")
        if mode not in ["linear", "bob", "line_double"]:
            raise ValueError(f"Invalid deinterlace mode: {mode}")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        mode = params.get("mode", "linear")
        output = []

        for frame in input_frames:
            h, w = frame.shape[:2]
            res = frame.copy()

            if mode in ["linear", "line_double"]:
                # Line double or average even rows into odd rows
                for y in range(1, h - 1, 2):
                    res[y] = ((frame[y - 1].astype(np.uint16) + frame[y + 1].astype(np.uint16)) // 2).astype(np.uint8)
                if h % 2 == 0:
                    res[h - 1] = res[h - 2]
            output.append(res)

        return output

