"""M5 Core data structures and strict validation helpers."""

from m5_standalone.core.types import (
    ClippingReport,
    DeterminismClass,
    FrameContext,
    FrameFormatInfo,
    OperationalTier,
    OperationStepSpec,
    ParameterSource,
    PipelineRecipe,
    ProvenanceClass,
    StepExecutionRecord,
    validate_safe_identifier,
)
from m5_standalone.core.validation import (
    compute_clipping_report,
    infer_frame_format,
    validate_finite_float,
    validate_int_range,
    validate_supported_bit_depth,
)

__all__ = [
    "ClippingReport",
    "DeterminismClass",
    "FrameContext",
    "FrameFormatInfo",
    "OperationalTier",
    "OperationStepSpec",
    "ParameterSource",
    "PipelineRecipe",
    "ProvenanceClass",
    "StepExecutionRecord",
    "compute_clipping_report",
    "infer_frame_format",
    "validate_finite_float",
    "validate_int_range",
    "validate_safe_identifier",
    "validate_supported_bit_depth",
]
