"""
M3: D0 Operation - CLAHE & Gamma Photometric Correction.
Determinism: D0 (Bit-exact).
Tier: Evidentiary.
Expands shadow contrast without highlight saturation using a precomputed integer LUT.
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier
from cctv_forensics.m3_engine.operations.base import BaseOperation


class CLAHEGammaOperation(BaseOperation):
    @property
    def name(self) -> str:
        return "clahe_gamma"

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
            "algorithm": "Contrast-Limited Adaptive Histogram Equalization with Power-Law Gamma",
            "formula": "LUT[v] = round(255 * (v / 255) ** (1.0 / gamma)) on L channel of Lab",
            "assumptions": "Local contrast redistribution does not alter edge topology."
        }

    def validate_params(self, params: Dict[str, Any]) -> None:
        clip_limit = params.get("clip_limit", 2.0)
        gamma = params.get("gamma", 1.0)
        tile_size = params.get("tile_size", 8)
        if clip_limit <= 0 or gamma <= 0 or tile_size < 2:
            raise ValueError("Parameters out of valid range: clip_limit > 0, gamma > 0, tile_size >= 2")

    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        clip_limit = float(params.get("clip_limit", 2.0))
        gamma = float(params.get("gamma", 1.0))
        tile_size = int(params.get("tile_size", 8))

        # Precompute 256-element integer Gamma LUT for bit-exact reproducibility
        inv_gamma = 1.0 / gamma
        lut = np.array([np.clip(round(((i / 255.0) ** inv_gamma) * 255.0), 0, 255) for i in range(256)], dtype=np.uint8)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        output = []

        for frame in input_frames:
            # Convert to LAB
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE on L channel
            l_enhanced = clahe.apply(l)

            # Apply Gamma LUT
            l_gamma = cv2.LUT(l_enhanced, lut)

            merged = cv2.merge((l_gamma, a, b))
            bgr_out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
            output.append(bgr_out)

        return output

