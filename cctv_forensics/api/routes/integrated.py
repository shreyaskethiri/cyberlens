"""Unified M1-M9 Cross-Module Integrated FastAPI Routes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from cctv_forensics.api.auth import AuthenticatedUser
from cctv_forensics.api.deps import get_current_user, get_db, get_worm_storage, require_roles
from cctv_forensics.integrated.contracts import IntegratedWorkflowConfig, SharedEvidenceRef
from cctv_forensics.integrated.foundation import ingest_and_register_once, load_shared_evidence_ref
from cctv_forensics.integrated.model_hub import get_unified_model_catalog, unload_all_model_caches
from cctv_forensics.integrated.orchestrator import execute_integrated_workflow
from cctv_forensics.m2_integrity.storage import StorageBackend
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.types import UserRole, validate_safe_identifier


router = APIRouter(
    prefix="/integrated",
    tags=["M1-M9: Integrated End-to-End Pipeline"],
    dependencies=[Depends(get_current_user)],
)


class IntakeOnceRequest(BaseModel):
    case_id: str
    evidence_id: str
    source_path: str


class WorkflowRunRequest(BaseModel):
    evidence_id: str
    config: IntegratedWorkflowConfig = Field(default_factory=IntegratedWorkflowConfig)
    output_dir: Optional[str] = None


class UnloadModelsRequest(BaseModel):
    target_module: Optional[str] = None


@router.post("/evidence/intake-once", response_model=SharedEvidenceRef)
def intake_evidence_once(
    req: IntakeOnceRequest,
    current_user: AuthenticatedUser = Depends(
        require_roles(UserRole.ACQUIRER.value, UserRole.ANALYST.value, UserRole.ADMINISTRATOR.value)
    ),
    db: Session = Depends(get_db),
    worm_storage: StorageBackend = Depends(get_worm_storage),
):
    src = Path(req.source_path)
    if not src.is_file():
        raise HTTPException(status_code=404, detail=f"Source video file not found: {src}")
    try:
        return ingest_and_register_once(
            db,
            case_id=req.case_id,
            evidence_id=req.evidence_id,
            source_path=src,
            investigator_name=current_user.name,
            worm_storage=worm_storage,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/evidence/{evidence_id}", response_model=SharedEvidenceRef)
def get_integrated_evidence(
    evidence_id: str,
    db: Session = Depends(get_db),
):
    try:
        validate_safe_identifier(evidence_id, "evidence_id")
        return load_shared_evidence_ref(db, evidence_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/workflows/run")
def run_integrated_workflow_route(
    req: WorkflowRunRequest,
    current_user: AuthenticatedUser = Depends(
        require_roles(UserRole.ANALYST.value, UserRole.REVIEWER.value, UserRole.ADMINISTRATOR.value)
    ),
    db: Session = Depends(get_db),
):
    try:
        validate_safe_identifier(req.evidence_id, "evidence_id")
        ev_ref = load_shared_evidence_ref(db, req.evidence_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    out_root = Path(req.output_dir) if req.output_dir else (Path(settings.ARTIFACTS_DIR) / "integrated_runs")
    res = execute_integrated_workflow(
        db,
        ev_ref,
        req.config,
        out_root,
        operator=current_user.name,
    )
    return res.model_dump()


@router.get("/models")
def list_integrated_models(check_hash: bool = False):
    return get_unified_model_catalog(check_hash=check_hash)


@router.post("/models/unload")
def unload_integrated_models(req: UnloadModelsRequest):
    return unload_all_model_caches(target_module=req.target_module)
