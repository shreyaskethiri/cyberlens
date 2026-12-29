"""Common M1-M2-M3 Foundation Services Shared Across M4-M9 Integrated Workflows."""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import av
import numpy as np
from sqlalchemy.orm import Session

from cctv_forensics.database.models import (
    Case,
    EvidenceManifest,
    EvidenceObject,
    Recipe,
    StreamMetadata,
)
from cctv_forensics.integrated.contracts import SharedDerivedArtifactRef, SharedEvidenceRef
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader, is_s3_uri
from cctv_forensics.m2_integrity.provenance import ProvenanceTracker
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM, S3MinIOObjectLockStorage, StorageBackend
from cctv_forensics.shared.canonical_json import canonical_json_sha256
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.crypto import hash_file_dual_streaming
from cctv_forensics.shared.types import DeterminismClass, OperationalTier, validate_safe_identifier


def ingest_and_register_once(
    db: Session,
    *,
    case_id: str,
    evidence_id: str,
    source_path: Path,
    investigator_name: str = "Integrated Investigator",
    worm_storage: Optional[StorageBackend] = None,
    signer: Optional[ForensicSigner] = None,
) -> SharedEvidenceRef:
    """Ingest raw video once through M1+M2, returning reusable SharedEvidenceRef for M4-M9."""
    validate_safe_identifier(case_id, "case_id")
    validate_safe_identifier(evidence_id, "evidence_id")

    existing = db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first()
    if existing:
        if existing.case_id != case_id:
            raise ValueError("Evidence ID belongs to a different case")
        supplied_sha256, supplied_sha3 = hash_file_dual_streaming(source_path)
        if supplied_sha256 != existing.sha256_hash or supplied_sha3 != existing.sha3_256_hash:
            raise ValueError("Evidence ID refers to a different source")
        return load_shared_evidence_ref(db, evidence_id)

    case_row = db.query(Case).filter(Case.id == case_id).first()
    if not case_row:
        db.add(Case(id=case_id, title=f"Integrated Case {case_id}", investigator_name=investigator_name))
        db.commit()

    store = worm_storage or LocalSimulatedWORM()
    use_signer = signer or ForensicSigner()
    intake = IntakeService(db, store).process_evidence_intake(
        case_id=case_id,
        evidence_id=evidence_id,
        source_path=str(source_path),
        investigator_name=investigator_name,
        signer=use_signer,
    )
    ref = load_shared_evidence_ref(db, evidence_id)
    ref.metadata["intake_summary"] = {
        "frame_count": intake.get("frame_count"),
        "merkle_root": intake.get("merkle_root"),
        "working_copy_path": intake.get("working_copy_path"),
    }
    return ref


def load_shared_evidence_ref(db: Session, evidence_id: str) -> SharedEvidenceRef:
    ev = db.query(EvidenceObject).filter(EvidenceObject.id == evidence_id).first()
    if not ev:
        raise KeyError(f"Evidence '{evidence_id}' not found in M1/M2 database")
    sm = db.query(StreamMetadata).filter(StreamMetadata.evidence_id == evidence_id).first()
    man = db.query(EvidenceManifest).filter(EvidenceManifest.evidence_id == evidence_id).first()

    if not man or not man.snapshot_metadata_json:
        raise ValueError("Recorded manifest working-copy metadata is required")
    try:
        snap = json.loads(man.snapshot_metadata_json)
        wc_meta = snap["derived_working_copy"]
        working_path = Path(wc_meta["path"])
        expected_working_sha = wc_meta["sha256"]
        expected_working_sha3 = wc_meta["sha3_256"]
        expected_working_size = int(wc_meta["derived_size_bytes"])
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Recorded manifest working-copy metadata is invalid") from exc
    if not working_path.is_file() or working_path.stat().st_size != expected_working_size:
        raise ValueError("Working copy size or path differs from intake metadata")
    working_sha, working_sha3 = hash_file_dual_streaming(working_path)
    if working_sha != expected_working_sha or working_sha3 != expected_working_sha3:
        raise ValueError("Working copy hash differs from intake metadata")
    if is_s3_uri(ev.storage_path):
        EvidenceReader().verify_path(ev.storage_path, ev.sha256_hash)
    else:
        source_path = Path(ev.storage_path)
        if not source_path.is_file() or source_path.stat().st_size != ev.file_size_bytes:
            raise ValueError("Stored source size or path differs from intake metadata")
        source_sha, source_sha3 = hash_file_dual_streaming(source_path)
        if source_sha != ev.sha256_hash or source_sha3 != ev.sha3_256_hash:
            raise ValueError("Stored source hash differs from intake metadata")

    with av.open(str(working_path), mode="r") as cont:
        vstreams = [s for s in cont.streams if s.type == "video"]
        vs = vstreams[0]
        pf = str(vs.pix_fmt or "bgr24")
        bdepth = 10 if "10" in pf else (12 if "12" in pf else 8)
        cspace = "GRAY" if pf.startswith("gray") else "BGR"

    return SharedEvidenceRef(
        case_id=ev.case_id,
        evidence_id=ev.id,
        source_path=ev.storage_path,
        working_copy_path=str(working_path),
        source_sha256=ev.sha256_hash,
        working_sha256=working_sha,
        codec=sm.codec_name if sm else "h264",
        pix_fmt=pf,
        bit_depth=bdepth,
        color_space=cspace,
        width=int(sm.width if sm else vs.width),
        height=int(sm.height if sm else vs.height),
        fps=float(sm.fps if sm else 25.0),
        frame_count=int(sm.total_frames if sm else 0),
        duration_sec=float(sm.duration_seconds if sm else 0.0),
        timestamps_source="worm_storage_pts",
        custody_verdict="UNVERIFIED",
        is_local_simulation=not (
            is_s3_uri(ev.storage_path)
            and snap.get("storage_backend") == S3MinIOObjectLockStorage.BACKEND_TYPE
        ),
        metadata={
            "manifest_id": man.id if man else None,
            "chain_root": man.chain_root if man else None,
            "merkle_root": man.merkle_root if man else None,
        },
    )


def decode_working_frames(
    ev_ref: SharedEvidenceRef,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
) -> List[Tuple[int, Optional[int], np.ndarray]]:
    """Verify source/working digest and decode bounded BGR/native frames once via PyAV."""
    EvidenceReader().verify_path(ev_ref.source_path, ev_ref.source_sha256)
    wp = Path(ev_ref.working_copy_path)
    if not wp.is_file() or hash_file_dual_streaming(wp)[0] != ev_ref.working_sha256:
        raise ValueError("Working copy hash differs from intake metadata")
    out: List[Tuple[int, Optional[int], np.ndarray]] = []
    sf = max(0, int(start_frame))
    ef = int(end_frame) if end_frame is not None else max(0, ev_ref.frame_count - 1)

    with av.open(str(wp), mode="r") as cont:
        vs = [s for s in cont.streams if s.type == "video"][0]
        tb = vs.time_base or Fraction(1, 1000)
        for idx, fr in enumerate(cont.decode(video=0)):
            if idx < sf:
                continue
            if end_frame is not None and idx > ef:
                break
            if (idx - sf) % max(1, int(sample_stride)) != 0:
                continue
            pts_us = int(round(float(fr.pts * tb) * 1_000_000)) if fr.pts is not None else int(round(idx * (1_000_000.0 / max(1.0, ev_ref.fps))))
            arr = fr.to_ndarray(format="gray16le" if (ev_ref.bit_depth > 8 and ev_ref.color_space == "GRAY") else ("bgr48le" if ev_ref.bit_depth > 8 else "bgr24"))
            out.append((idx, pts_us, arr))
    return out


def encode_frames_mp4(
    frames_bgr: List[np.ndarray],
    pts_list: List[Optional[int]],
    out_path: Path,
    *,
    fps: float = 25.0,
    codec_kind: str = "h264_mp4",
) -> Path:
    """Write deterministic MP4 playback derivative using libx264 or libx265."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_bgr:
        raise ValueError("Cannot encode empty frame list")
    h, w = frames_bgr[0].shape[:2]
    ew, eh = max(2, w - (w % 2)), max(2, h - (h % 2))
    with av.open(str(out_path), mode="w", format="mp4") as cont:
        cname = "libx265" if "265" in codec_kind else "libx264"
        st = cont.add_stream(cname, rate=Fraction(fps if fps > 0 else 25.0).limit_denominator(1000))
        st.width = ew
        st.height = eh
        st.pix_fmt = "yuv420p"
        st.options = {"crf": "18", "preset": "fast", **({"x265-params": "pools=none:frame-threads=1:log-level=error"} if cname == "libx265" else {})}
        st.time_base = Fraction(1, 1_000_000)
        for i, fr in enumerate(frames_bgr):
            crop = fr[:eh, :ew]
            if crop.dtype == np.uint16:
                crop = np.clip(np.rint(crop.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
            if crop.ndim == 2:
                crop = np.stack([crop, crop, crop], axis=-1)
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(crop), format="bgr24")
            vf.pts = pts_list[i] if (i < len(pts_list) and pts_list[i] is not None) else int(round(i * (1_000_000.0 / max(1.0, fps))))
            vf.time_base = Fraction(1, 1_000_000)
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return out_path


def register_integrated_artifact(
    db: Optional[Session],
    *,
    evidence_ref: SharedEvidenceRef,
    run_id: str,
    role: str,
    module: str,
    stage: str,
    file_path: Path,
    format_kind: str,
    tier: str,
    determinism_class: str,
    provenance_class: str,
    parent_sha256: Optional[str] = None,
    model_id: Optional[str] = None,
    model_sha256: Optional[str] = None,
    watermarked: bool = False,
    warnings: Optional[List[str]] = None,
    operator: str = "Integrated Pipeline",
) -> SharedDerivedArtifactRef:
    """Compute SHA-256 and register artifact into M2 DerivedArtifact & AuditLog when DB is provided."""
    sha256, _ = hash_file_dual_streaming(file_path)
    art_id = f"ART-{run_id[:16]}-{uuid.uuid4().hex[:8]}"

    if db is not None:
        recipe_id = f"INT-{run_id[:20]}"
        existing_r = db.query(Recipe).filter(Recipe.id == recipe_id).first()
        if not existing_r:
            dag_stub = {"recipe_id": recipe_id, "evidence_id": evidence_ref.evidence_id, "case_id": evidence_ref.case_id, "nodes": []}
            db.add(
                Recipe(
                    id=recipe_id,
                    case_id=evidence_ref.case_id,
                    evidence_id=evidence_ref.evidence_id,
                    name=f"Integrated Workflow {run_id}",
                    tier=tier,
                    determinism_class=determinism_class,
                    is_sealed=False,
                    recipe_hash=canonical_json_sha256(dag_stub),
                    dag_json=json.dumps(dag_stub),
                )
            )
            db.commit()

        tier_enum = OperationalTier.LEAD if str(tier).lower() == "lead" else OperationalTier.EVIDENTIARY
        det_enum = (
            DeterminismClass.D2
            if determinism_class == "D2"
            else (DeterminismClass.D1 if determinism_class == "D1" else DeterminismClass.D0)
        )
        ProvenanceTracker(db).register_artifact(
            artifact_id=art_id,
            evidence_id=evidence_ref.evidence_id,
            recipe_id=recipe_id,
            node_id=stage[:60],
            artifact_type=format_kind[:60],
            tier=tier_enum,
            determinism_class=det_enum,
            storage_path=file_path,
            operator=operator,
            parent_hash=parent_sha256 or evidence_ref.source_sha256,
            output_hash=sha256,
        )
        ForensicAuditLogger(db, evidence_ref.case_id).log_event(
            action="INTEGRATED_ARTIFACT_REGISTERED",
            actor=operator,
            details={"artifact_id": art_id, "module": module, "role": role, "tier": tier, "sha256": sha256},
        )

    return SharedDerivedArtifactRef(
        artifact_id=art_id,
        role=role,
        module=module,
        stage=stage,
        storage_path=str(file_path),
        sha256=sha256,
        format_kind=format_kind,
        tier=tier,
        determinism_class=determinism_class,
        provenance_class=provenance_class,
        parent_sha256=parent_sha256 or evidence_ref.source_sha256,
        model_id=model_id,
        model_sha256=model_sha256,
        watermarked=watermarked,
        warnings=list(warnings or []),
    )
