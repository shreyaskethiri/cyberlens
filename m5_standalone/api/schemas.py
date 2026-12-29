"""Pydantic request/response schemas for M5 standalone FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class OpenLocalVideoRequest(BaseModel):
    path: str


class StepSpecModel(BaseModel):
    step_id: str
    operation: str
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)
    param_source: str = "operator_set"
    operator_reason: Optional[str] = None
    roi: Optional[Tuple[int, int, int, int]] = None
    runtime: Optional[str] = None
    device: Optional[str] = None


class RecipeModel(BaseModel):
    recipe_id: str = "custom_recipe"
    name: str = "Custom M5 Pipeline"
    steps: List[StepSpecModel] = Field(default_factory=list)
    temporal_consistency_enabled: bool = True
    preserve_bit_depth: bool = True
    allow_lead_operations: bool = True
    watermark_lead_outputs: bool = False
    ir_policy: str = "exclude_and_warn"


class AnalyzeRequest(BaseModel):
    max_samples: int = Field(default=10, ge=1, le=32)
    allow_ai_recommendation: bool = True


class PreviewRequest(BaseModel):
    frame_index: int = Field(default=0, ge=0)
    roi: Optional[Tuple[int, int, int, int]] = None
    recipe: RecipeModel


class CreateJobRequest(BaseModel):
    video_id: str
    mode: str = Field(default="full_video")  # temporal_preview | range_process | full_video
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    export_png_frames: bool = False
    recipe: RecipeModel


class SavePresetRequest(BaseModel):
    recipe_id: str
    name: str
    description: str = ""
    temporal_consistency_enabled: bool = True
    allow_lead_operations: bool = True
    watermark_lead_outputs: bool = False
    ir_policy: str = "exclude_and_warn"
    steps: List[StepSpecModel] = Field(default_factory=list)


class ModelActionRequest(BaseModel):
    runtime: Optional[str] = None
    device: Optional[str] = None


class EngineConfigRequest(BaseModel):
    max_loaded_models: Optional[int] = Field(default=None, ge=1, le=10)
    cpu_threads: Optional[int] = Field(default=None, ge=1, le=32)
