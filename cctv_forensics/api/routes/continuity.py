"""
API Endpoints: Video Continuity Analyzer.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any

from cctv_forensics.database.session import get_db
from cctv_forensics.m1_ingest.continuity import ContinuityAnalyzer
from cctv_forensics.database.models import FrameHash, StreamMetadata
from cctv_forensics.api.deps import get_current_user

router = APIRouter(prefix="/evidence", tags=["M1: Continuity Analysis"], dependencies=[Depends(get_current_user)])


@router.get("/{evidence_id}/continuity")
def get_continuity_report_endpoint(evidence_id: str, db: Session = Depends(get_db)):
    """
    Evaluate continuity:
    Detects index gaps, dropped frames, duplicate PTS, and corrupted packets.
    """
    frames = (
        db.query(FrameHash)
        .filter(FrameHash.evidence_id == evidence_id)
        .order_by(FrameHash.frame_index.asc())
        .all()
    )
    if not frames:
        raise HTTPException(status_code=404, detail="No frames registered for evidence")

    meta = db.query(StreamMetadata).filter(StreamMetadata.evidence_id == evidence_id).first()
    expected_fps = meta.fps if meta else 25.0

    frame_dicts = [
        {
            "frame_index": f.frame_index,
            "pts": f.pts,
            "packet_size": f.packet_size,
            "packet_hash": f.packet_hash
        }
        for f in frames
    ]

    report = ContinuityAnalyzer.analyze_continuity(frame_dicts, expected_fps=expected_fps)
    return report

