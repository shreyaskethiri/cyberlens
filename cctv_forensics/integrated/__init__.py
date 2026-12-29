"""Unified PS-09 M1-M9 Integration Package (`cctv_forensics.integrated`).

Connects M1 (Ingest), M2 (Integrity), M3 (DAG/Taint/Provenance), M4 (Geometry),
M5 (Photometric), M6 (Detail), M7 (Detection/Tracking), M8 (ALPR), and M9 (Facial Restoration)
over immutable evidence artifacts without invoking out-of-scope M10-M13 modules.
"""

from cctv_forensics.integrated.contracts import (
    IntegratedWorkflowConfig,
    IntegratedWorkflowResult,
    SharedDerivedArtifactRef,
    SharedEvidenceRef,
    SharedFrameRef,
    SharedROIRef,
    SharedTransformRef,
    WorkflowId,
    escalate_tier,
    project_bbox_inverse_homography,
)
from cctv_forensics.integrated.foundation import (
    decode_working_frames,
    ingest_and_register_once,
    load_shared_evidence_ref,
    register_integrated_artifact,
)
from cctv_forensics.integrated.model_hub import (
    enforce_memory_budget,
    get_unified_model_catalog,
    unload_all_model_caches,
)
from cctv_forensics.integrated.orchestrator import execute_integrated_workflow

__all__ = [
    "IntegratedWorkflowConfig",
    "IntegratedWorkflowResult",
    "SharedDerivedArtifactRef",
    "SharedEvidenceRef",
    "SharedFrameRef",
    "SharedROIRef",
    "SharedTransformRef",
    "WorkflowId",
    "decode_working_frames",
    "enforce_memory_budget",
    "escalate_tier",
    "execute_integrated_workflow",
    "get_unified_model_catalog",
    "ingest_and_register_once",
    "load_shared_evidence_ref",
    "project_bbox_inverse_homography",
    "register_integrated_artifact",
    "unload_all_model_caches",
]
