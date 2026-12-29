"""
M3 Isolated Worker Process (E8).
Executes one queued/running ProcessingJob inside a dedicated subprocess with:
- Restricted single-threaded CPU determinism environment
- Isolated per-job scratch directory
- Read-only evidence access mediated strictly through EvidenceReader
- Full RunAttempt & DerivedArtifact provenance registration or clean rollback
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
import uuid

from cctv_forensics.database.models import ProcessingJob, Recipe, RecipeVersion, RunAttempt
from cctv_forensics.database.session import SessionLocal, init_db
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m3_engine.execution import ExecutionEngine
from cctv_forensics.m3_engine.schemas import RecipeDAG
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.shared.types import validate_safe_identifier


def execute_job_in_process(job_id: str, workdir: Path) -> int:
    """Execute a ProcessingJob inside the current isolated worker process."""
    validate_safe_identifier(job_id, "job_id")
    init_db()
    db = SessionLocal()
    attempt_id = None
    try:
        job = db.query(ProcessingJob).filter_by(id=job_id).first()
        if not job:
            raise ValueError(f"ProcessingJob '{job_id}' not found")
        if job.status not in {"QUEUED", "RUNNING"}:
            raise ValueError(f"ProcessingJob '{job_id}' has non-runnable status '{job.status}'")

        rec = db.query(Recipe).filter_by(id=job.recipe_id).first()
        version = db.query(RecipeVersion).filter_by(id=job.recipe_version_id).first()
        if not rec or not version:
            raise ValueError("Recipe or RecipeVersion for queued job no longer exists")

        job.status = "RUNNING"
        job.worker_pid = os.getpid()
        job.worker_workdir = str(workdir.resolve())
        if job.started_at is None:
            job.started_at = datetime.now(timezone.utc)

        if not job.is_preview and (not rec.is_sealed or version.status != "SEALED"):
            raise PermissionError("Final production execution requires a sealed recipe version")

        attempt_id = uuid.uuid4().hex
        attempt = RunAttempt(
            id=attempt_id,
            recipe_id=job.recipe_id,
            recipe_version_id=job.recipe_version_id,
            version_number=job.version_number,
            is_preview=job.is_preview,
            status="RUNNING",
            recipe_hash=version.recipe_hash,
            operator=job.requested_by,
        )
        db.add(attempt)
        job.run_attempt_id = attempt_id
        db.commit()

        dag_dict = json.loads(version.dag_json)
        recipe_dag = RecipeDAG(**dag_dict)
        engine = ExecutionEngine(db)
        result = engine.execute_recipe(
            recipe_dag,
            operator=job.requested_by,
            is_preview=job.is_preview,
            run_attempt_id=attempt_id,
        )

        attempt_row = db.query(RunAttempt).filter_by(id=attempt_id).first()
        if attempt_row:
            attempt_row.status = "SUCCEEDED"
            attempt_row.output_hash = result.get("final_output_hash")
            attempt_row.finished_at = datetime.now(timezone.utc)

        job.status = "SUCCEEDED"
        job.result_json = canonical_json_dumps(result)
        job.finished_at = datetime.now(timezone.utc)
        db.commit()

        ForensicAuditLogger(db, job.case_id).log_event(
            action="JOB_COMPLETED",
            actor=job.requested_by,
            details={
                "job_id": job.id,
                "recipe_id": job.recipe_id,
                "run_attempt_id": attempt_id,
                "worker_pid": os.getpid(),
                "final_output_hash": result.get("final_output_hash"),
            },
        )
        return 0
    except Exception as exc:
        db.rollback()
        failed_job = db.query(ProcessingJob).filter_by(id=job_id).first()
        if failed_job:
            failed_job.status = "FAILED"
            failed_job.error_message = str(exc)
            failed_job.finished_at = datetime.now(timezone.utc)
        if attempt_id:
            failed_attempt = db.query(RunAttempt).filter_by(id=attempt_id).first()
            if failed_attempt:
                failed_attempt.status = "FAILED"
                failed_attempt.error_message = str(exc)
                failed_attempt.finished_at = datetime.now(timezone.utc)
        db.commit()
        if failed_job:
            try:
                ForensicAuditLogger(db, failed_job.case_id).log_event(
                    action="JOB_FAILED",
                    actor=failed_job.requested_by,
                    details={
                        "job_id": failed_job.id,
                        "recipe_id": failed_job.recipe_id,
                        "run_attempt_id": attempt_id,
                        "worker_pid": os.getpid(),
                        "error": str(exc),
                    },
                )
            except Exception:
                pass
        sys.stderr.write(f"Worker job '{job_id}' failed: {exc}\n")
        return 1
    finally:
        db.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Isolated M3 forensic processing worker")
    parser.add_argument("--job-id", required=True, help="ProcessingJob identifier")
    parser.add_argument("--workdir", required=True, help="Isolated scratch directory for this worker")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    return execute_job_in_process(args.job_id, workdir)


if __name__ == "__main__":
    raise SystemExit(main())
