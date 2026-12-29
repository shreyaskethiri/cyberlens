"""
API Endpoints: Stream Metadata & Frame Hashes.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Dict, Any, List

from cctv_forensics.database.session import get_db
from cctv_forensics.database.models import StreamMetadata, FrameHash
from cctv_forensics.api.deps import get_current_user

router = APIRouter(prefix="/evidence", tags=["M1: Streams & Frames"], dependencies=[Depends(get_current_user)])


@router.get("/{evidence_id}/streams")
def get_stream_metadata_endpoint(evidence_id: str, db: Session = Depends(get_db)):
    """Retrieve codec, GOP, FPS, and scan parameters."""
    meta = db.query(StreamMetadata).filter(StreamMetadata.evidence_id == evidence_id).first()
    if not meta:
        raise HTTPException(status_code=404, detail=f"Stream metadata for '{evidence_id}' not found")

    return {
        "evidence_id": meta.evidence_id,
        "codec_name": meta.codec_name,
        "width": meta.width,
        "height": meta.height,
        "fps": meta.fps,
        "total_frames": meta.total_frames,
        "duration_seconds": meta.duration_seconds,
        "scan_type": meta.scan_type,
        "color_space": meta.color_space,
        "bitrate": meta.bitrate
    }


@router.get("/{evidence_id}/frames")
def get_frame_hashes_endpoint(
    evidence_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db)
):
    """Retrieve paginated frame hash records."""
    hashes = (
        db.query(FrameHash)
        .filter(FrameHash.evidence_id == evidence_id)
        .order_by(FrameHash.frame_index.asc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return [
        {
            "frame_index": fh.frame_index,
            "pts": fh.pts,
            "dts": fh.dts,
            "packet_size": fh.packet_size,
            "packet_hash": fh.packet_hash,
            "decoded_hash": fh.decoded_hash,
            "chain_hash": fh.chain_hash
        }
        for fh in hashes
    ]

