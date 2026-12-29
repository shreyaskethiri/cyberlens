"""
API Endpoints: Timeline & Clock Drift Calibration.
"""

from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from typing import Dict, Any
from pydantic import BaseModel

from cctv_forensics.database.session import get_db
from cctv_forensics.m1_ingest.timeline import TimelineCalibrator
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.database.models import EvidenceObject
from cctv_forensics.api.deps import get_current_user, require_roles
from cctv_forensics.api.auth import AuthenticatedUser
from cctv_forensics.shared.types import UserRole, validate_safe_identifier

router = APIRouter(prefix="/evidence", tags=["M1: Timeline & Calibration"], dependencies=[Depends(get_current_user)])


class ClockReferenceRequest(BaseModel):
    reference_time_iso: str
    osd_time_iso: str
    osd_resolution_seconds: float
    reference_reading_uncertainty_seconds: float
    shutter_exposure_seconds: float


@router.post("/{evidence_id}/clock-reference")
def set_clock_reference_endpoint(
    evidence_id: str,
    payload: ClockReferenceRequest,
    current_user: AuthenticatedUser = Depends(
        require_roles(
            UserRole.ACQUIRER.value,
            UserRole.ANALYST.value,
            UserRole.REVIEWER.value,
            UserRole.ADMINISTRATOR.value,
        )
    ),
    db: Session = Depends(get_db)
):
    """
    Store non-destructive clock calibration offset Delta_T = T_ref - T_osd.
    Never alters original video timestamps.
    """
    try:
        validate_safe_identifier(evidence_id, "evidence_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ev = db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Evidence not found")

    offset_info = TimelineCalibrator.calculate_clock_offset(
        reference_time_iso=payload.reference_time_iso,
        osd_time_iso=payload.osd_time_iso,
        osd_resolution_seconds=payload.osd_resolution_seconds,
        reference_reading_uncertainty_seconds=payload.reference_reading_uncertainty_seconds,
        shutter_exposure_seconds=payload.shutter_exposure_seconds,
    )

    audit = ForensicAuditLogger(db, ev.case_id)
    audit.log_event(
        action="CLOCK_OFFSET_CALIBRATED",
        actor=f"{current_user.name} ({current_user.user_id})",
        details={
            "evidence_id": evidence_id,
            "calibration": offset_info
        }
    )

    return {
        "status": "SUCCESS",
        "evidence_id": evidence_id,
        "calibration": offset_info
    }

