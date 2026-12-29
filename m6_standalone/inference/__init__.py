"""Inference package for standalone M6."""

from m6_standalone.inference.manager import M6InferenceManager, get_inference_manager
from m6_standalone.inference.runners import run_single_image_ai_model, run_temporal_ai_vsr

__all__ = [
    "M6InferenceManager",
    "get_inference_manager",
    "run_single_image_ai_model",
    "run_temporal_ai_vsr",
]
