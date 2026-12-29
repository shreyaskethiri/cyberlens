"""
API Endpoints: Evidence Intake & Manifest Retrieval.
Features:
- Streaming chunk-by-chunk hashing directly on arrival without extra temp-file buffering
- Role-based authorization (X-User-Role: Acquirer, Analyst, Reviewer, Auditor)
- Manifest signing with the acquiring user's key
"""

import hashlib
import logging
import re
import subprocess
import uuid
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Header
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from cctv_forensics.database.session import get_db
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.types import UserRole, validate_safe_identifier
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m2_integrity.signer import ForensicSigner, TSAUnavailable
from cctv_forensics.database.models import EvidenceObject, Case
from cctv_forensics.api.deps import require_roles, get_current_user
from cctv_forensics.api.deps import get_worm_storage
from cctv_forensics.m2_integrity.storage import StorageBackend
from cctv_forensics.api.auth import AuthenticatedUser
from cctv_forensics.m2_integrity.trust import enroll_signer

router = APIRouter(
    prefix="/evidence",
    tags=["M1 & M2: Evidence Intake & Integrity"],
    dependencies=[Depends(get_current_user)],
)
logger = logging.getLogger(__name__)


@router.post("/intake")
async def intake_evidence_endpoint(
    case_id: str = Form(...),
    evidence_id: str = Form(...),
    retention_days: Optional[int] = Form(None, ge=1),
    investigator_name: Optional[str] = Form(None),
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(require_roles(UserRole.ACQUIRER.value, UserRole.ADMINISTRATOR.value)),
    db: Session = Depends(get_db),
    worm_storage: StorageBackend = Depends(get_worm_storage),
):
    """
    Intake raw CCTV evidence:
    - Enforces authenticated JWT with Acquirer or Administrator role
    - Identity and audit actor derived from verified JWT (cannot be spoofed)
    - Hashes streaming chunks on-the-fly to disk temp file without buffering in memory
    - Locks file into WORM storage
    - Signs manifest with acquiring officer's verified keypair
    """
    officer_name = current_user.name
    officer_id = current_user.user_id

    try:
        validate_safe_identifier(case_id, "case_id")
        validate_safe_identifier(evidence_id, "evidence_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Reject duplicate identifiers before touching any upload bytes.
    if db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first():
        raise HTTPException(status_code=409, detail=f"Evidence ID '{evidence_id}' already exists")

    # 1. Ensure Case exists
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        case = Case(
            id=case_id,
            title=f"Investigation Case {case_id}",
            investigator_name=officer_name
        )
        db.add(case)
        db.commit()

    # 2. Stream chunks to a temporary file on disk while calculating streaming dual-hash (Memory bounded)
    raw_ext = Path(file.filename or "").suffix
    ext = raw_ext if re.fullmatch(r"\.[A-Za-z0-9]{1,16}", raw_ext) else ".mp4"
    settings.STAGING_DIR.mkdir(parents=True, exist_ok=True)
    temp_upload_path = (settings.STAGING_DIR.resolve() / f"{uuid.uuid4().hex}.upload{ext}").resolve()
    if temp_upload_path.parent != settings.STAGING_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload staging path")

    h_sha256 = hashlib.sha256()
    h_sha3_256 = hashlib.sha3_256()
    total_bytes = 0

    try:
        with open(temp_upload_path, "wb") as f_out:
            while chunk := await file.read(1024 * 1024):  # 1MB chunk
                h_sha256.update(chunk)
                h_sha3_256.update(chunk)
                f_out.write(chunk)
                total_bytes += len(chunk)

        if db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first():
            raise HTTPException(status_code=409, detail=f"Evidence ID '{evidence_id}' already exists")
    except OSError as e:
        if temp_upload_path.exists():
            temp_upload_path.unlink()
        logger.exception("Failed to stream upload %s to staging", evidence_id)
        raise HTTPException(status_code=500, detail=f"Failed to stream evidence to disk: {str(e)}")

    streaming_sha256 = h_sha256.hexdigest()
    streaming_sha3_256 = h_sha3_256.hexdigest()

    # 3. Create acquiring investigator's signer bound to the authenticated officer
    try:
        acquiring_signer = current_user.get_forensic_signer()
        enroll_signer(db, acquiring_signer.public_key_pem, current_user.user_id)
        intake_svc = IntakeService(db, worm_storage=worm_storage)
        result = intake_svc.process_evidence_intake(
            case_id=case_id,
            evidence_id=evidence_id,
            source_path=temp_upload_path,
            investigator_name=f"{officer_name} ({officer_id})",
            signer=acquiring_signer,
            precomputed_hashes=(streaming_sha256, streaming_sha3_256, total_bytes),
            consume_source=True,
            retention_days=retention_days,
        )
        result["streaming_sha256_verified"] = streaming_sha256
        if "storage_uri" not in result and "storage_path" in result:
            result["storage_uri"] = result["storage_path"]
        result["acquired_by_user_id"] = officer_id
        result["acquired_by_roles"] = current_user.roles
        return {
            "status": "SUCCESS",
            "message": "Evidence streamed, hashed on-the-fly, chained, signed, and locked into WORM storage.",
            "data": result
        }
    except TSAUnavailable as e:
        logger.exception("Trusted timestamp service unavailable for %s", evidence_id)
        raise HTTPException(status_code=503, detail=f"TSA_UNAVAILABLE: {e}") from e
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=f"Evidence ID '{evidence_id}' already exists") from e
    except NotImplementedError as e:
        # Known formats without an approved processing path are client-visible
        # unsupported-media outcomes, not successful intake and not server faults.
        raise HTTPException(status_code=415, detail=str(e)) from e
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except (ValueError, FileNotFoundError, OSError, subprocess.CalledProcessError, SQLAlchemyError) as e:
        logger.exception("Evidence intake failed for %s", evidence_id)
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if temp_upload_path.exists():
            temp_upload_path.unlink()


@router.get("/{evidence_id}")
def get_evidence_endpoint(evidence_id: str, db: Session = Depends(get_db)):
    """Retrieve evidence metadata and cryptographic integrity status."""
    ev = db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail=f"Evidence '{evidence_id}' not found")

    return {
        "evidence_id": ev.id,
        "case_id": ev.case_id,
        "filename": ev.original_filename,
        "media_type": ev.media_type,
        "file_size_bytes": ev.file_size_bytes,
        "sha256_hash": ev.sha256_hash,
        "sha3_256_hash": ev.sha3_256_hash,
        "storage_lock_status": ev.storage_lock_status,
        "created_at": ev.created_at.isoformat(),
        "has_manifest": ev.manifest is not None
    }
