"""Shared M5 AI inference engine (reusable across M5 and downstream modules M6-M10)."""

from m5_standalone.inference.manager import InferenceEngineManager, get_inference_manager
from m5_standalone.inference.runners import register_ai_operations

__all__ = [
    "InferenceEngineManager",
    "get_inference_manager",
    "register_ai_operations",
]
