"""Typed integration contracts and standalone adapter for future M1-M4 -> M5 -> M6 wiring."""

from m5_standalone.integration.adapter import (
    M5ExecutionConfig,
    M5FrameInput,
    M5OperationProvenance,
    M5RestorationResult,
    M5StandaloneAdapter,
    M5StreamInput,
)

__all__ = [
    "M5ExecutionConfig",
    "M5FrameInput",
    "M5OperationProvenance",
    "M5RestorationResult",
    "M5StandaloneAdapter",
    "M5StreamInput",
]
