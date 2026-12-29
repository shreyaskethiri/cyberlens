"""Vehicle Re-ID model registry and genuine ONNX/OpenVINO extractors."""

from .extractor import VehicleReIDExtractor, unload_all_m10_models
from .registry import BUILTIN_M10_MODELS, M10VehicleModelSpec, get_m10_model_spec

__all__ = [
    "BUILTIN_M10_MODELS",
    "M10VehicleModelSpec",
    "VehicleReIDExtractor",
    "get_m10_model_spec",
    "unload_all_m10_models",
]
