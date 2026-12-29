"""Isolated M1 Evidence Ingestion Adapter using read-only calls and disposable workspace SQLite/WORM."""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List

from forensic_workbench.adapters.media_proxy import sha256_file
from forensic_workbench.backend.config import WORKSPACE_DIR


os.environ.setdefault("JWT_SECRET", "workbench-readonly-dev-secret-minimum-32-chars")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")


def run_m1_inspection(
    file_path: Path,
    *,
    run_disposable_intake: bool = False,
    max_timeline_frames: int = 120,
) -> Dict[str, Any]:
    """Run real M1 classification, stream probe, bounded demux, continuity, and optional disposable IntakeService."""
    from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
    from cctv_forensics.m1_ingest.format_probe import detect_magic_signature, probe_video_stream
    from cctv_forensics.m1_ingest.demuxer import extract_packet_info, timestamp_provenance
    from cctv_forensics.m1_ingest.continuity import ContinuityAnalyzer
    from cctv_forensics.m1_ingest.timeline import TimelineCalibrator

    p = Path(file_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Evidence file not found: {file_path}")

    source_sha256_before = sha256_file(p)
    logs: List[str] = [f"Source verified before M1: {p.name} ({source_sha256_before[:16]}...)"]
    warnings: List[str] = []

    assessment = classify_evidence_format(p, expected_sha256=source_sha256_before)
    logs.append(f"classify_evidence_format -> {assessment['status']} ({assessment['format_id']})")

    magic_sig = None
    probe_meta = None
    packets_preview: List[Dict[str, Any]] = []
    continuity_report = None
    timeline_points: List[Dict[str, Any]] = []
    rejection_reason = None
    intake_result = None

    if assessment["status"] != "SUPPORTED_CANDIDATE":
        rejection_reason = f"{assessment['status']}: {assessment['format_id']} — {assessment['reason']}"
        logs.append(f"Fail-closed rejection: {rejection_reason}")
        return {
            "source_sha256_before": source_sha256_before,
            "source_sha256_after": sha256_file(p),
            "accepted": False,
            "verdict": assessment["status"],
            "rejection_reason": rejection_reason,
            "format_assessment": assessment,
            "magic_signature": None,
            "stream_probe": None,
            "packets_preview": [],
            "timeline_points": [],
            "continuity": None,
            "disposable_intake": None,
            "logs": logs,
            "warnings": warnings,
        }

    try:
        magic_sig = detect_magic_signature(p, expected_sha256=source_sha256_before)
        probe_meta = probe_video_stream(p, expected_sha256=source_sha256_before)
        logs.append(
            f"probe_video_stream -> codec={probe_meta.get('codec_name')}, "
            f"res={probe_meta.get('width')}x{probe_meta.get('height')}, frames={probe_meta.get('total_frames')}"
        )
    except Exception as exc:
        rejection_reason = f"MALFORMED_OR_CORRUPT: {exc}"
        logs.append(f"Probe failed closed: {rejection_reason}")

    if probe_meta and not rejection_reason:
        raw_streams = probe_meta.get("raw_metadata", {}).get("streams", [])
        v_streams = [s for s in raw_streams if s.get("codec_type") == "video"]
        if not v_streams:
            rejection_reason = "MALFORMED_OR_CORRUPT: No video stream present."
        elif len(v_streams) > 1:
            rejection_reason = "RECOGNIZED_NOT_SUPPORTED: Multiple video streams are NOT_SUPPORTED."
        elif assessment["format_id"] == "RAW_H264" and int(v_streams[0].get("has_b_frames", 0) or 0) > 0:
            rejection_reason = "RECOGNIZED_NOT_SUPPORTED: Raw H.264 with B-frames requires Tier B timestamp reconstruction (NOT_SUPPORTED)."

    if probe_meta and not rejection_reason:
        try:
            packets = extract_packet_info(p, expected_sha256=source_sha256_before)
            prov = timestamp_provenance("synthetic_frame_ordinal" if assessment["format_id"] == "RAW_H264" else "container")
            frames_meta = []
            for idx, pkt in enumerate(packets):
                pts_val = int(pkt.get("pts", idx) or idx)
                frames_meta.append({
                    "frame_index": idx,
                    "pts": pts_val,
                    "packet_size": int(pkt.get("size", 0) or 0),
                })
                if idx < max_timeline_frames:
                    timeline_points.append({
                        "frame_index": idx,
                        "pts": pts_val,
                        "dts": pkt.get("dts"),
                        "size": int(pkt.get("size", 0) or 0),
                        "flags": pkt.get("flags", ""),
                        **prov,
                    })
            packets_preview = timeline_points[:50]
            continuity_report = ContinuityAnalyzer.analyze_continuity(
                frames_meta,
                expected_fps=float(probe_meta.get("fps") or 25.0),
            )
            logs.append(
                f"ContinuityAnalyzer -> packets={len(packets)}, gaps={len(continuity_report.get('gaps', []))}, "
                f"duplicates={len(continuity_report.get('duplicates', []))}, corrupt={len(continuity_report.get('corrupt_packets', []))}"
            )
            if prov["classification"] != "observed":
                warnings.append(f"Timing provenance is {prov['classification']} ({prov['unit']}), NOT recorded wall-clock time.")
        except Exception as exc:
            warnings.append(f"Packet extraction/continuity warning: {exc}")

    # Optional isolated disposable IntakeService execution inside workbench workspace (never touches core forensics.db)
    if run_disposable_intake:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from cctv_forensics.database.models import Base
        from cctv_forensics.m1_ingest.intake import IntakeService
        from cctv_forensics.m2_integrity.signer import ForensicSigner
        from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM

        run_dir = WORKSPACE_DIR / "m1_disposable" / f"run_{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        db_file = run_dir / "disposable_m1.db"
        worm_dir = run_dir / "worm"
        engine = create_engine(f"sqlite:///{db_file}")
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(bind=engine)
        db = SessionLocal()
        try:
            signer = ForensicSigner()
            worm = LocalSimulatedWORM(evidence_dir=worm_dir)
            svc = IntakeService(db, worm_storage=worm)
            suffix_id = uuid.uuid4().hex[:8].upper()
            res = svc.process_evidence_intake(
                case_id=f"WB-DEMO-{suffix_id}",
                evidence_id=f"WB-EVID-{suffix_id}",
                source_path=str(p),
                investigator_name="Workbench Demo Operator",
                signer=signer,
            )
            intake_result = {
                **res,
                "disposable_db": str(db_file),
                "disposable_worm_dir": str(worm_dir),
                "signer_note": "LOCAL DEVELOPMENT TEST SIGNER & SIMULATED WORM (IN WORKBENCH WORKSPACE)",
            }
            logs.append(
                f"Disposable IntakeService -> PASS; chain_root={res['chain_root'][:16]}..., merkle_root={res['merkle_root'][:16]}..."
            )
        except Exception as exc:
            rejection_reason = str(exc)
            logs.append(f"Disposable IntakeService failed closed: {exc}")
        finally:
            db.close()
            engine.dispose()

    source_sha256_after = sha256_file(p)
    accepted = rejection_reason is None
    return {
        "source_sha256_before": source_sha256_before,
        "source_sha256_after": source_sha256_after,
        "source_preserved": source_sha256_before == source_sha256_after,
        "accepted": accepted,
        "verdict": "SUPPORTED" if accepted else ("RECOGNIZED_NOT_SUPPORTED" if "NOT_SUPPORTED" in (rejection_reason or "") else "REJECTED"),
        "rejection_reason": rejection_reason,
        "format_assessment": assessment,
        "magic_signature": magic_sig,
        "stream_probe": probe_meta,
        "packets_preview": packets_preview,
        "timeline_points": timeline_points,
        "continuity": continuity_report,
        "disposable_intake": intake_result,
        "logs": logs,
        "warnings": warnings,
    }
