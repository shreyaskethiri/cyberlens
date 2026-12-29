"""
M3 Persistent Job Queue & Isolated Subprocess Worker Dispatcher (E8).
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict
import uuid

from sqlalchemy.orm import Session

from cctv_forensics.database.models import ProcessingJob, Recipe, RecipeVersion, RunAttempt
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m3_engine.schemas import RecipeDAG
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.types import validate_safe_identifier


_ESSENTIAL_SYSTEM_ENV = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    "LD_LIBRARY_PATH",
    "SYSTEMDRIVE",
    "PROGRAMFILES",
)

_PLATFORM_ENV_PREFIXES = (
    "CCTV_",
    "MINIO_",
    "TSA_",
)

_PLATFORM_ENV_KEYS = (
    "DATABASE_URL",
    "BASE_STORAGE_DIR",
    "JWT_SECRET",
    "JWT_EDDSA_PUBLIC_KEY_FILE",
    "JWT_ALLOW_HS256",
    "AUTH_ALLOW_DETERMINISTIC_SIGNER_FALLBACK",
    "AUTH_ALLOW_JWT_EMBEDDED_SIGNING_KEY",
    "FORENSIC_SIGNER_KEYS_DIR",
    "FORENSIC_SIGNER_KEY_FILE",
    "CACHE_HMAC_KEY",
    "APP_ENV",
    "ENVIRONMENT",
    "STORAGE_BACKEND",
    "EVIDENCE_BUCKET",
    "PYTHONPATH",
)


def build_isolated_worker_env(workdir: Path) -> Dict[str, str]:
    """Construct a minimized, single-threaded, scratch-isolated worker environment."""
    env: Dict[str, str] = {}
    for key in _ESSENTIAL_SYSTEM_ENV:
        if key in os.environ:
            env[key] = os.environ[key]
    for key in _PLATFORM_ENV_KEYS:
        if key in os.environ:
            env[key] = os.environ[key]
    for key, value in os.environ.items():
        if key.startswith(_PLATFORM_ENV_PREFIXES):
            env[key] = value

    # Persist active configured paths explicitly so subprocess inherits exact test/runtime setup
    env["BASE_STORAGE_DIR"] = str(settings.BASE_STORAGE_DIR.resolve())
    env["DATABASE_URL"] = settings.DATABASE_URL
    env["JWT_SECRET"] = settings.JWT_SECRET

    # Enforce deterministic CPU single-threaded execution and isolated temp paths
    workdir_str = str(workdir.resolve())
    env["TMP"] = workdir_str
    env["TEMP"] = workdir_str
    env["TMPDIR"] = workdir_str
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CCTV_WORKER_ISOLATED"] = "1"
    return env


class JobQueueManager:
    @staticmethod
    def enqueue_job(
        db: Session,
        recipe_id: str,
        requested_by: str,
        is_preview: bool = False,
    ) -> ProcessingJob:
        validate_safe_identifier(recipe_id, "recipe_id")
        rec = db.query(Recipe).filter_by(id=recipe_id).first()
        if not rec:
            raise LookupError(f"Recipe '{recipe_id}' not found")
        version = db.query(RecipeVersion).filter_by(
            recipe_id=recipe_id,
            version_number=rec.current_version_number,
        ).first()
        if not version:
            raise RuntimeError("Current recipe version record is missing")

        if not is_preview and (not rec.is_sealed or version.status != "SEALED"):
            raise PermissionError(
                "Final production execution requires the current recipe version to be cryptographically sealed."
            )

        dag = RecipeDAG(**json.loads(version.dag_json))
        sorted_nodes = DAGPlanner.validate_and_sort(dag)
        for node in sorted_nodes:
            registry.get(node.operation)
        TaintEngine.apply_taint_and_validate(dag, sorted_nodes)

        job = ProcessingJob(
            id=f"JOB-{uuid.uuid4().hex[:16]}",
            recipe_id=rec.id,
            recipe_version_id=version.id,
            version_number=version.version_number,
            case_id=rec.case_id,
            evidence_id=rec.evidence_id,
            is_preview=bool(is_preview),
            status="QUEUED",
            requested_by=requested_by,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        ForensicAuditLogger(db, rec.case_id).log_event(
            action="JOB_QUEUED",
            actor=requested_by,
            details={
                "job_id": job.id,
                "recipe_id": rec.id,
                "version_number": version.version_number,
                "is_preview": bool(is_preview),
            },
        )
        return job

    @staticmethod
    def dispatch_job(
        db: Session,
        job_id: str,
        timeout_seconds: int = 120,
    ) -> ProcessingJob:
        validate_safe_identifier(job_id, "job_id")
        job = db.query(ProcessingJob).filter_by(id=job_id).first()
        if not job:
            raise LookupError(f"ProcessingJob '{job_id}' not found")
        if job.status != "QUEUED":
            raise ValueError(f"ProcessingJob '{job_id}' cannot be dispatched from status '{job.status}'")

        jobs_root = (settings.STAGING_DIR / "worker_jobs").resolve()
        jobs_root.mkdir(parents=True, exist_ok=True)
        workdir = (jobs_root / job.id).resolve()
        if workdir.parent != jobs_root:
            raise ValueError("Worker scratch directory escapes staging directory")
        workdir.mkdir(parents=True, exist_ok=True)

        job.status = "RUNNING"
        job.worker_workdir = str(workdir)
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        project_root = Path(__file__).resolve().parents[2]
        env = build_isolated_worker_env(workdir)

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cctv_forensics.m3_engine.worker",
                    "--job-id",
                    job.id,
                    "--workdir",
                    str(workdir),
                ],
                cwd=str(project_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            db.expire_all()
            updated = db.query(ProcessingJob).filter_by(id=job.id).first()
            if proc.returncode != 0 and updated and updated.status == "RUNNING":
                updated.status = "FAILED"
                updated.error_message = (proc.stderr or proc.stdout or f"Worker exited with code {proc.returncode}").strip()
                updated.finished_at = datetime.now(timezone.utc)
                if updated.run_attempt_id:
                    attempt = db.query(RunAttempt).filter_by(id=updated.run_attempt_id).first()
                    if attempt and attempt.status == "RUNNING":
                        attempt.status = "FAILED"
                        attempt.error_message = updated.error_message
                        attempt.finished_at = datetime.now(timezone.utc)
                db.commit()
            return db.query(ProcessingJob).filter_by(id=job.id).one()
        except subprocess.TimeoutExpired:
            db.expire_all()
            timed_out = db.query(ProcessingJob).filter_by(id=job.id).first()
            if timed_out:
                timed_out.status = "FAILED"
                timed_out.error_message = f"Isolated worker timed out after {timeout_seconds}s"
                timed_out.finished_at = datetime.now(timezone.utc)
                if timed_out.run_attempt_id:
                    attempt = db.query(RunAttempt).filter_by(id=timed_out.run_attempt_id).first()
                    if attempt and attempt.status == "RUNNING":
                        attempt.status = "FAILED"
                        attempt.error_message = timed_out.error_message
                        attempt.finished_at = datetime.now(timezone.utc)
                db.commit()
                ForensicAuditLogger(db, timed_out.case_id).log_event(
                    action="JOB_FAILED",
                    actor=timed_out.requested_by,
                    details={"job_id": timed_out.id, "error": timed_out.error_message},
                )
            return db.query(ProcessingJob).filter_by(id=job.id).one()
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def cancel_job(db: Session, job_id: str, actor: str) -> ProcessingJob:
        validate_safe_identifier(job_id, "job_id")
        job = db.query(ProcessingJob).filter_by(id=job_id).first()
        if not job:
            raise LookupError(f"ProcessingJob '{job_id}' not found")
        if job.status != "QUEUED":
            raise ValueError(f"Only QUEUED jobs can be cancelled (current status: '{job.status}')")
        job.status = "CANCELLED"
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
        ForensicAuditLogger(db, job.case_id).log_event(
            action="JOB_CANCELLED",
            actor=actor,
            details={"job_id": job.id, "recipe_id": job.recipe_id},
        )
        db.refresh(job)
        return job
