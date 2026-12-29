"""M9 Restoration Package (Conservative Classical + Task-Matched M6 General Neural + GFPGANv1.4 + CodeFormer)."""

from m9_standalone.restoration.classical import run_conservative_face_restoration
from m9_standalone.restoration.neural import (
    GENERAL_NEURAL_TASK_SPECS,
    apply_lead_watermark,
    enforce_monochrome_if_ir,
    run_codeformer_restoration,
    run_general_neural_restoration,
    run_gfpgan_restoration,
)

__all__ = [
    "GENERAL_NEURAL_TASK_SPECS",
    "apply_lead_watermark",
    "enforce_monochrome_if_ir",
    "run_codeformer_restoration",
    "run_conservative_face_restoration",
    "run_general_neural_restoration",
    "run_gfpgan_restoration",
]
