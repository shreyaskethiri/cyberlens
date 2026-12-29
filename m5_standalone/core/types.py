"""Standalone M5 core type definitions aligned with M1-M3/M4 platform contracts."""

from __future__ import annotations

from enum import Enum
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, field_validator


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    """Reject empty, path-traversing, or malformed forensic identifiers."""
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"Invalid {field_name}: must be 1-128 chars matching [A-Za-z0-9][A-Za-z0-9._-] without '..'"
        )
    return value


class DeterminismClass(str, Enum):
    """D0 (bit-exact DSP), D1 (seeded/bounded), D2 (stochastic/unconstrained)."""
    D0 = "D0"
    D1 = "D1"
    D2 = "D2"


class OperationalTier(str, Enum):
    """EVIDENTIARY (deterministic, non-generative) vs LEAD (learned/AI enhancement)."""
    EVIDENTIARY = "evidentiary"
    LEAD = "lead"


class ParameterSource(str, Enum):
    AUTO_ESTIMATED = "auto_estimated"
    OPERATOR_SET = "operator_set"
    DEFAULT = "default"


class ProvenanceClass(str, Enum):
    ORIGINAL_OBSERVATION = "original_observation"
    TRADITIONAL_ENHANCEMENT = "traditional_enhancement"
    NEURAL_ENHANCEMENT = "neural_enhancement"
    INFERRED_OR_RECONSTRUCTED = "inferred_or_reconstructed"
    VIEWING_ONLY_DERIVATIVE = "viewing_only_derivative"


class ClippingReport(BaseModel):
    clipped_low_pixels: int = 0
    clipped_high_pixels: int = 0
    total_pixels: int = 0
    clipped_low_percent: float = 0.0
    clipped_high_percent: float = 0.0
    newly_clipped_low_percent: float = 0.0
    newly_clipped_high_percent: float = 0.0
    excessive_clipping_warning: bool = False
    message: Optional[str] = None


class FrameFormatInfo(BaseModel):
    color_space: Literal["BGR", "RGB", "GRAY"] = "BGR"
    dtype: str = "uint8"
    bit_depth: int = 8
    channels: int = 3
    width: int = 0
    height: int = 0
    pixel_format: str = "bgr24"
    is_ir_suspected: bool = False
    is_monochrome: bool = False
    color_primaries: Optional[str] = None
    color_transfer: Optional[str] = None
    color_matrix: Optional[str] = None
    color_range: Optional[str] = None


class FrameContext(BaseModel):
    frame_index: int
    pts: Optional[int] = None
    pts_seconds: Optional[float] = None
    source_sha256: Optional[str] = None
    scene_id: int = 0
    is_scene_cut: bool = False
    is_ir_mode: bool = False
    temporal_window_indices: List[int] = Field(default_factory=list)
    temporal_fallback_used: bool = False
    ghosting_detected: bool = False
    warnings: List[str] = Field(default_factory=list)
    extra: Dict[str, Any] = Field(default_factory=dict)


class OperationStepSpec(BaseModel):
    step_id: str
    operation: str
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)
    param_source: ParameterSource = ParameterSource.OPERATOR_SET
    operator_reason: Optional[str] = None
    roi: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    runtime: Optional[str] = None
    device: Optional[str] = None
    expected_model_sha256: Optional[str] = None
    seed: int = 42

    @field_validator("step_id")
    @classmethod
    def _validate_step_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "step_id")


class PipelineRecipe(BaseModel):
    recipe_id: str = "m5-default-recipe"
    name: str = "Custom M5 Restoration Recipe"
    steps: List[OperationStepSpec] = Field(default_factory=list)
    temporal_consistency_enabled: bool = True
    preserve_bit_depth: bool = True
    allow_lead_operations: bool = True
    watermark_lead_outputs: bool = False
    ir_policy: Literal[
        "exclude_and_warn",
        "refuse_all_color",
        "refuse_color_recovery",
        "allow_luminance_only",
    ] = "exclude_and_warn"

    @field_validator("recipe_id")
    @classmethod
    def _validate_recipe_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "recipe_id")


class StepExecutionRecord(BaseModel):
    step_id: str
    operation: str
    version: str
    tier: OperationalTier
    determinism_class: DeterminismClass
    provenance_class: ProvenanceClass
    param_source: ParameterSource
    params: Dict[str, Any] = Field(default_factory=dict)
    roi: Optional[Tuple[int, int, int, int]] = None
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    model_weights_sha256: Optional[str] = None
    runtime: Optional[str] = None
    device: Optional[str] = None
    input_bit_depth: int = 8
    output_bit_depth: int = 8
    input_shape: List[int] = Field(default_factory=list)
    output_shape: List[int] = Field(default_factory=list)
    clipping: Optional[ClippingReport] = None
    runtime_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)
    fallback_used: bool = False
    telemetry: Dict[str, Any] = Field(default_factory=dict)


_DET_ORDER = {
    DeterminismClass.D0: 0,
    DeterminismClass.D1: 1,
    DeterminismClass.D2: 2,
}


def escalate_tier(current: OperationalTier, candidate: OperationalTier) -> OperationalTier:
    """Monotonically escalate operational tier (`LEAD` taints downstream outputs)."""
    if current == OperationalTier.LEAD or candidate == OperationalTier.LEAD:
        return OperationalTier.LEAD
    return OperationalTier.EVIDENTIARY


def max_determinism(current: DeterminismClass, candidate: DeterminismClass) -> DeterminismClass:
    """Return the less deterministic class across ordered pipeline steps (`D2 > D1 > D0`)."""
    return current if _DET_ORDER[current] >= _DET_ORDER[candidate] else candidate
