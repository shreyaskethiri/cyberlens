"""Authoritative Pydantic v2 schemas for M6 Detail Restoration & Forensic Accountability."""

from __future__ import annotations

from enum import Enum
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, field_validator


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"Invalid {field_name}: must be 1-128 chars matching [A-Za-z0-9][A-Za-z0-9._-] without '..'"
        )
    return value


class DeterminismClass(str, Enum):
    D0 = "D0"  # Bit-exact deterministic DSP / MAP solver
    D1 = "D1"  # Seeded / fixed-runtime neural inference
    D2 = "D2"  # Unconstrained stochastic / generative


class OperationalTier(str, Enum):
    EVIDENTIARY = "evidentiary"
    LEAD = "lead"


class ParameterSource(str, Enum):
    AUTO_ESTIMATED = "auto_estimated"
    OPERATOR_SET = "operator_set"
    EXTERNAL_M4_M7 = "external_m4_m7"
    DEFAULT = "default"


class ProvenanceClass(str, Enum):
    ORIGINAL_OBSERVATION = "original_observation"
    TRADITIONAL_RESTORATION = "traditional_restoration"
    MULTIFRAME_OBSERVATION_FUSION = "multiframe_observation_fusion"
    NEURAL_RESTORATION = "neural_restoration"
    GENERATIVE_SR_LEAD = "generative_sr_lead"
    VIEWING_ONLY_DERIVATIVE = "viewing_only_derivative"


class ConsistencyVerdict(str, Enum):
    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"
    POSSIBLE_HALLUCINATION = "POSSIBLE_HALLUCINATION"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    NOT_EVALUATED = "NOT_EVALUATED"


class BlurKernelSpec(BaseModel):
    blur_type: Literal["gaussian", "motion", "defocus", "custom", "unknown"] = "gaussian"
    kernel_size: int = 15
    sigma: float = 1.6
    defocus_radius: float = 3.0
    motion_length: float = 9.0
    motion_angle_deg: float = 0.0
    estimation_method: str = "operator_manual"
    param_source: ParameterSource = ParameterSource.OPERATOR_SET
    confidence: float = 0.5
    assumptions: List[str] = Field(default_factory=list)
    rejection_reason: Optional[str] = None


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

    @property
    def max_value(self) -> int:
        return (1 << max(8, int(self.bit_depth))) - 1


class M6Context(BaseModel):
    frame_index: int = 0
    source_frame_id: Optional[str] = None
    pts_us: Optional[int] = None
    source_sha256: Optional[str] = None
    scene_id: int = 0
    is_scene_cut: bool = False
    is_ir_mode: bool = False
    is_ir_monochrome: bool = False
    gop_frame_type: Optional[Literal["I", "P", "B"]] = None
    qp_estimate: Optional[float] = None
    m4_reliability_score: Optional[float] = None
    m4_transforms: Optional[List[Dict[str, Any]]] = None
    m4_validity_masks: Optional[List[Any]] = None
    m7_velocity_vector: Optional[Tuple[float, float]] = None
    roi: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h in source coords
    upstream_metadata: Dict[str, Any] = Field(default_factory=dict)
    extra: Dict[str, Any] = Field(default_factory=dict)


class M6OperationStepSpec(BaseModel):
    step_id: str
    operation: str
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)
    param_source: ParameterSource = ParameterSource.OPERATOR_SET
    operator_reason: Optional[str] = None
    roi: Optional[Tuple[int, int, int, int]] = None
    blur_kernel: Optional[BlurKernelSpec] = None
    runtime: Optional[str] = None
    device: Optional[str] = None
    tile_size: Optional[int] = None
    expected_model_sha256: Optional[str] = None
    seed: int = 42

    @field_validator("step_id")
    @classmethod
    def _v_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "step_id")


class M6PipelineRecipe(BaseModel):
    recipe_id: str = "m6-default-recipe"
    name: str = "Custom M6 Detail Restoration"
    steps: List[M6OperationStepSpec] = Field(default_factory=list)
    scale_factor: float = 1.0
    allow_lead_operations: bool = True
    watermark_lead_outputs: bool = False
    ir_policy: Literal["exclude_color_hallucination", "refuse_lead_color"] = "exclude_color_hallucination"
    enforce_consistency_gate: bool = True
    consistency_rms_sigma_mult: float = 1.8

    @field_validator("recipe_id")
    @classmethod
    def _v_rid(cls, value: str) -> str:
        return validate_safe_identifier(value, "recipe_id")


class MultiFrameContributorRecord(BaseModel):
    frame_index: int
    pts_us: Optional[int] = None
    accepted: bool
    rejection_reason: Optional[str] = None
    sharpness_score: float = 0.0
    exposure_score: float = 0.0
    blocking_score: float = 0.0
    subpixel_shift_xy: Tuple[float, float] = (0.0, 0.0)
    registration_method: str = "phase_correlation"
    registration_confidence: float = 0.0
    registration_residual: float = 0.0
    fusion_weight: float = 0.0


class M6StepRecord(BaseModel):
    step_id: str
    operation: str
    version: str
    tier: OperationalTier
    determinism_class: DeterminismClass
    provenance_class: ProvenanceClass
    param_source: ParameterSource
    params: Dict[str, Any] = Field(default_factory=dict)
    roi: Optional[Tuple[int, int, int, int]] = None
    blur_kernel: Optional[BlurKernelSpec] = None
    native_scale: float = 1.0
    applied_scale: float = 1.0
    interpolation_applied: Optional[str] = None
    model_id: Optional[str] = None
    model_weights_sha256: Optional[str] = None
    runtime: Optional[str] = None
    device: Optional[str] = None
    input_bit_depth: int = 8
    output_bit_depth: int = 8
    input_shape: List[int] = Field(default_factory=list)
    output_shape: List[int] = Field(default_factory=list)
    runtime_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)
    contributors: List[MultiFrameContributorRecord] = Field(default_factory=list)
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class RestoredROIResult(BaseModel):
    """Spec 3.8 output contract carrying support, residual, bootstrap variance & verdict."""
    source_frame_index: int
    roi: Optional[Tuple[int, int, int, int]] = None
    scale_factor: float = 1.0
    effective_tier: OperationalTier = OperationalTier.EVIDENTIARY
    effective_determinism: DeterminismClass = DeterminismClass.D0
    effective_provenance: ProvenanceClass = ProvenanceClass.TRADITIONAL_RESTORATION
    consistency_verdict: ConsistencyVerdict = ConsistencyVerdict.NOT_EVALUATED
    mean_observation_residual: Optional[float] = None
    max_observation_residual: Optional[float] = None
    residual_autocorr: Optional[float] = None
    support_coverage_pct: Optional[float] = None
    bootstrap_mean_std: Optional[float] = None
    ambiguity_warning: Optional[str] = None
    contributors: List[MultiFrameContributorRecord] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    step_records: List[M6StepRecord] = Field(default_factory=list)


class ArtifactRecord(BaseModel):
    role: str
    path: str
    format_kind: Optional[str] = None
    size_bytes: int = 0
    sha256: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    scale_factor: Optional[float] = None


_DET_RANK = {DeterminismClass.D0: 0, DeterminismClass.D1: 1, DeterminismClass.D2: 2}


def escalate_tier(current: OperationalTier, candidate: OperationalTier) -> OperationalTier:
    if current == OperationalTier.LEAD or candidate == OperationalTier.LEAD:
        return OperationalTier.LEAD
    return OperationalTier.EVIDENTIARY


def max_determinism(current: DeterminismClass, candidate: DeterminismClass) -> DeterminismClass:
    return current if _DET_RANK[current] >= _DET_RANK[candidate] else candidate
