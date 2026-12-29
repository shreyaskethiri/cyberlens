"""
API Endpoints: Recipe Execution & Replay Bundles.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from datetime import datetime, timezone
import base64
import hashlib
import json
from pathlib import Path
from typing import Dict, Any
import uuid
from collections import Counter
import cv2
import numpy as np

from cctv_forensics.database.session import get_db
from cctv_forensics.api.deps import get_execution_engine
from cctv_forensics.m3_engine.execution import ExecutionEngine
from cctv_forensics.m3_engine.schemas import RecipeDAG
from cctv_forensics.m3_engine.replay import ReplayEnvironmentError, ReplayManager
from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, is_s3_uri
from cctv_forensics.database.models import Recipe, EvidenceObject, DerivedArtifact, RecipeVersion, RunAttempt, ProcessingJob
from cctv_forensics.m3_engine.queue import JobQueueManager
from cctv_forensics.shared.types import UserRole
from cctv_forensics.api.deps import get_current_user, require_roles
from cctv_forensics.api.auth import AuthenticatedUser

router = APIRouter(prefix="/recipes", tags=["M3: Execution & Replay"], dependencies=[Depends(get_current_user)])
_OPERATOR_ROLES = (
    UserRole.ACQUIRER.value,
    UserRole.ANALYST.value,
    UserRole.REVIEWER.value,
    UserRole.ADMINISTRATOR.value,
)


@router.post("/{recipe_id}/run")
def run_recipe_endpoint(
    recipe_id: str,
    is_preview: bool = Query(False),
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
    engine: ExecutionEngine = Depends(get_execution_engine)
):
    """
    Execute recipe DAG:
    - If is_preview=True: Stamped 'PREVIEW - NOT FOR EVIDENCE'.
    - If final production run: Recipe must be sealed.
    - Registers derived artifacts into M2 Provenance Graph.
    """
    rec = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recipe not found")

    recipe_version = db.query(RecipeVersion).filter_by(
        recipe_id=recipe_id,
        version_number=rec.current_version_number,
    ).first()
    if not recipe_version:
        raise HTTPException(status_code=409, detail="Current recipe version record is missing")

    operator = f"{current_user.name} ({current_user.user_id})"
    attempt = RunAttempt(
        id=uuid.uuid4().hex,
        recipe_id=recipe_id,
        recipe_version_id=recipe_version.id,
        version_number=recipe_version.version_number,
        is_preview=is_preview,
        status="RUNNING",
        recipe_hash=recipe_version.recipe_hash,
        operator=operator,
    )
    db.add(attempt)
    db.commit()

    if not is_preview and (not rec.is_sealed or recipe_version.status != "SEALED"):
        attempt.status = "FAILED"
        attempt.error_message = "Final execution requires a sealed current recipe version"
        attempt.finished_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(
            status_code=400,
            detail="Final production execution requires the current recipe version to be cryptographically sealed. Use is_preview=true for drafts."
        )

    try:
        # Reconstruct the snapshotted DAG inside the attempt failure boundary so
        # malformed persisted JSON is recorded as a failed run, not left RUNNING.
        dag_dict = json.loads(recipe_version.dag_json)
        recipe_dag = RecipeDAG(**dag_dict)
        result = engine.execute_recipe(
            recipe_dag,
            operator=operator,
            is_preview=is_preview,
            run_attempt_id=attempt.id,
        )
        attempt.status = "SUCCEEDED"
        attempt.output_hash = result.get("final_output_hash")
        attempt.finished_at = datetime.now(timezone.utc)
        db.commit()
        return {
            "status": "SUCCESS",
            "message": "Recipe executed successfully and registered into M2 provenance graph.",
            "data": {
                **result,
                "run_attempt_id": attempt.id,
                "recipe_version_number": attempt.version_number,
            },
        }
    except Exception as e:
        db.rollback()
        failed_attempt = db.query(RunAttempt).filter_by(id=attempt.id).first()
        if failed_attempt:
            failed_attempt.status = "FAILED"
            failed_attempt.error_message = str(e)
            failed_attempt.finished_at = datetime.now(timezone.utc)
            db.commit()
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{recipe_id}/replay-bundle")
def get_replay_bundle_endpoint(recipe_id: str, db: Session = Depends(get_db)):
    """Export a replay bundle bound to final artifacts and a real image ID."""
    rec = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recipe not found")

    ev = db.query(EvidenceObject).filter(EvidenceObject.id == rec.evidence_id).first()
    if not ev:
        raise HTTPException(status_code=409, detail="Recipe evidence record is unavailable")
    try:
        EvidenceReader().verify_path(ev.storage_path, ev.sha256_hash)
    except OSError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Source evidence failed verify-on-read: {exc}",
        ) from exc
    dag_dict = json.loads(rec.dag_json)
    recipe_dag = RecipeDAG(**dag_dict)

    versions = db.query(RecipeVersion).filter_by(recipe_id=recipe_id).order_by(
        RecipeVersion.version_number.asc()
    ).all()
    attempts = db.query(RunAttempt).filter_by(recipe_id=recipe_id).order_by(
        RunAttempt.started_at.asc()
    ).all()
    latest_final_attempt = db.query(RunAttempt).filter_by(
        recipe_id=recipe_id,
        version_number=rec.current_version_number,
        is_preview=False,
        status="SUCCEEDED",
    ).order_by(RunAttempt.started_at.desc()).first()
    if not latest_final_attempt:
        raise HTTPException(
            status_code=409,
            detail="The current recipe version has no successful final run attempt",
        )

    final_artifacts = db.query(DerivedArtifact).filter(
        DerivedArtifact.recipe_id == recipe_id,
        DerivedArtifact.run_attempt_id == latest_final_attempt.id,
    ).order_by(DerivedArtifact.created_at.desc()).all()
    final_by_node = {}
    for artifact in final_artifacts:
        final_by_node.setdefault(artifact.node_id, artifact)

    expected_node_outputs = {}
    for node in recipe_dag.nodes:
        artifact = final_by_node.get(node.node_id)
        if not artifact:
            raise HTTPException(
                status_code=409,
                detail=f"No final output artifact exists for recipe node {node.node_id}",
            )
        try:
            artifact_bytes = Path(artifact.storage_path).read_bytes()
            artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
            if artifact_sha256 != artifact.sha256_hash:
                raise ValueError("stored artifact digest does not match its provenance record")
            frame = cv2.imdecode(
                np.frombuffer(artifact_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                raise ValueError("stored artifact is not a decodable image")
            pixel_sha256 = hash_decoded_frame(frame)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Final artifact for node {node.node_id} is unavailable or invalid: {exc}",
            ) from exc
        expected_node_outputs[node.node_id] = {
            "artifact_sha256": artifact_sha256,
            "pixel_sha256": pixel_sha256,
            "frame_png_b64": base64.b64encode(artifact_bytes).decode("ascii"),
        }

    attempt_counts = Counter(attempt.status for attempt in attempts)
    attempts_per_version = Counter(attempt.version_number for attempt in attempts)
    attempt_summary = {
        "total_attempts": len(attempts),
        "by_status": dict(attempt_counts),
        "versions": [
            {
                "version_number": version.version_number,
                "status": version.status,
                "attempt_count": attempts_per_version[version.version_number],
            }
            for version in versions
        ],
    }

    try:
        bundle = ReplayManager.generate_replay_bundle(
            recipe=recipe_dag,
            source_evidence_sha256=ev.sha256_hash,
            source_evidence_path=(
                str(ev.storage_path) if is_s3_uri(ev.storage_path)
                else str(Path(ev.storage_path).resolve())
            ),
            expected_node_outputs=expected_node_outputs,
            recipe_hash=rec.recipe_hash,
            attempt_summary=attempt_summary,
        )
    except ReplayEnvironmentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return bundle


def _serialize_job(job: ProcessingJob) -> Dict[str, Any]:
    return {
        "job_id": job.id,
        "recipe_id": job.recipe_id,
        "recipe_version_id": job.recipe_version_id,
        "version_number": job.version_number,
        "case_id": job.case_id,
        "evidence_id": job.evidence_id,
        "is_preview": job.is_preview,
        "status": job.status,
        "requested_by": job.requested_by,
        "worker_pid": job.worker_pid,
        "run_attempt_id": job.run_attempt_id,
        "result": json.loads(job.result_json) if job.result_json else None,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.post("/{recipe_id}/jobs")
def enqueue_recipe_job_endpoint(
    recipe_id: str,
    is_preview: bool = Query(False),
    dispatch_now: bool = Query(False),
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
):
    """Queue a recipe execution job for an isolated worker subprocess."""
    actor = f"{current_user.name} ({current_user.user_id})"
    try:
        job = JobQueueManager.enqueue_job(db, recipe_id, requested_by=actor, is_preview=is_preview)
        if dispatch_now:
            job = JobQueueManager.dispatch_job(db, job.id)
        return _serialize_job(job)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}")
def get_job_status_endpoint(job_id: str, db: Session = Depends(get_db)):
    """Retrieve status and result of a queued/executed M3 processing job."""
    job = db.query(ProcessingJob).filter_by(id=job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Processing job not found")
    return _serialize_job(job)


@router.post("/jobs/{job_id}/dispatch")
def dispatch_job_endpoint(
    job_id: str,
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
):
    """Execute a QUEUED processing job inside a fresh isolated worker subprocess."""
    try:
        job = JobQueueManager.dispatch_job(db, job_id)
        return _serialize_job(job)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel")
def cancel_job_endpoint(
    job_id: str,
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
):
    """Cancel a QUEUED job before worker dispatch."""
    actor = f"{current_user.name} ({current_user.user_id})"
    try:
        job = JobQueueManager.cancel_job(db, job_id, actor=actor)
        return _serialize_job(job)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

