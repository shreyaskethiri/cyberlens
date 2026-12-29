"""Single-user Windows workbench jobs for verified complete MP4 derivatives."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cctv_forensics.database.models import Base, Case
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.m4_mp4 import bundle_from_database
from cctv_forensics.m4_video_pipeline import (
    ProcessingCancelled, run_verified_mp4_enhancement, verify_derived_package,
)
from cctv_forensics.verifier.standalone_verifier import verify_ed25519_sig
from m4_standalone.p4_data import image_sha
from forensic_workbench.adapters.media_proxy import sha256_file
from forensic_workbench.backend.config import WORKSPACE_DIR


_JOBS = WORKSPACE_DIR / "full_video_jobs"
_JOBS.mkdir(parents=True, exist_ok=True)
_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ps09-full-video")
_FUTURES = {}
_CANCEL = {}
_LOCK = threading.Lock()


def _write_status(job_dir: Path, status: dict) -> None:
    temporary = job_dir / ("status." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(status, stream, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    # A Windows reader can briefly deny replacing status.json while polling.
    # Retry only that transient sharing/access error; never silently drop state.
    for attempt in range(40):
        try:
            temporary.replace(job_dir / "status.json")
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.025)


def _run_job(job_dir: Path, source: Path, expected_sha256: str, codec: str,
             clahe_gamma: bool, infer_foreground: bool, osd_roi: tuple[int, int, int, int] | None,
             allow_high_bit_depth_downconversion: bool,
             subject_roi: tuple[int, int, int, int] | None,
             lens_calibration: dict | None, rolling_shutter_calibration: dict | None,
             interlace_mode: str, interpolated_view_filter: str | None,
             cancel_event: threading.Event) -> None:
    job_id = job_dir.name
    start = datetime.now(timezone.utc).isoformat()
    if cancel_event.is_set():
        _write_status(job_dir, {"job_id": job_id, "status": "CANCELLED", "started_utc": start})
        return
    _write_status(job_dir, {"job_id": job_id, "status": "RUNNING", "started_utc": start,
                            "stage": "INGEST_SOURCE", "processed_frames": 0})
    engine = None
    last_progress = 0.0

    def update_progress(stage: str, processed: int, total: int) -> None:
        nonlocal last_progress
        now = time.monotonic()
        if cancel_event.is_set():
            return
        if processed == 0 or processed == total or now - last_progress >= 1.0:
            pct = round((processed / max(1, total)) * 100.0, 2) if total > 0 else 0.0
            _write_status(job_dir, {"job_id": job_id, "status": "RUNNING",
                                    "started_utc": start, "stage": stage,
                                    "processed_frames": processed,
                                    "total_frames": total,
                                    "progress_percent": pct})
            last_progress = now

    try:
        if os.getenv("TSA_PROVIDER", "SIMULATED").upper() != "SIMULATED":
            raise ValueError("Local workbench job requires explicit SIMULATED timestamp mode")
        if sha256_file(source) != expected_sha256:
            raise ValueError("Imported source hash changed before ingestion")
        if cancel_event.is_set():
            raise ProcessingCancelled("Operator cancelled the derived job")
        engine = create_engine(f"sqlite:///{(job_dir / 'intake.sqlite').as_posix()}")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        signer = ForensicSigner()
        fingerprint = hashlib.sha256(signer.public_key_pem.strip().encode()).hexdigest()
        try:
            case_id = "WB-" + job_id.upper()
            evidence_id = case_id + "-MP4"
            db.add(Case(id=case_id, title="Local full-video prototype",
                        description="Isolated workbench processing job", investigator_name="Local operator"))
            db.commit()
            intake = IntakeService(db, LocalSimulatedWORM(
                evidence_dir=job_dir / "source_store"
            )).process_evidence_intake(
                case_id=case_id, evidence_id=evidence_id, source_path=str(source),
                investigator_name="Local operator", signer=signer,
            )
            bundle, stored_path = bundle_from_database(db, evidence_id)
            if cancel_event.is_set():
                raise ProcessingCancelled("Operator cancelled the derived job")
            output = run_verified_mp4_enhancement(
                bundle, stored_path, job_dir / "derived",
                trusted_fingerprint=fingerprint,
                allow_non_independent_timestamp=True, playback_codec=codec,
                photometric_params={} if clahe_gamma else None, signer=signer,
                infer_foreground=infer_foreground, osd_roi=osd_roi,
                osd_roi_source="WORKBENCH_MANUAL_USER_ENTRY" if osd_roi else None,
                allow_high_bit_depth_downconversion=allow_high_bit_depth_downconversion,
                subject_roi=subject_roi,
                lens_calibration=lens_calibration,
                rolling_shutter_calibration=rolling_shutter_calibration,
                interlace_mode=interlace_mode,
                interpolated_view_filter=interpolated_view_filter,
                progress_callback=update_progress,
                cancel_requested=cancel_event.is_set,
            )
            result = verify_derived_package(
                output, trusted_public_key_pem=signer.public_key_pem,
                source_bundle=bundle, source_path=stored_path,
                trusted_fingerprint=fingerprint,
            )
            (job_dir / "signer_public.pem").write_text(signer.public_key_pem, encoding="utf-8")
            if sha256_file(source) != expected_sha256:
                raise ValueError("Imported source hash changed during processing")
            report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
            _write_status(job_dir, {
                "job_id": job_id, "status": "COMPLETE", "started_utc": start,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": expected_sha256,
                "source_evidence_id": evidence_id,
                "verification": result,
                "timestamp_verdict": report["timestamp_verdict"],
                "source_storage": "LOCAL_SIMULATED_WORM_NOT_OBJECT_LOCK",
                "signer": "EPHEMERAL_LOCAL_TEST_SIGNER_NOT_EXTERNAL_TRUST_ANCHOR",
                "frame_count": report["frame_count"],
                "playback_file": report["playback"]["file"],
                "playback_sha256": report["playback"]["sha256"],
                "lossless_sha256": report["lossless"]["sha256"],
                "subject_lock": report.get("subject_lock"),
                "common_valid_crop": report.get("common_valid_crop"),
                "interlace": report.get("interlace"),
                "calibrated_geometry": report.get("calibrated_geometry"),
                "stage_elapsed_seconds": report.get("stage_elapsed_seconds"),
                "process_peak_working_set_bytes": report.get("process_peak_working_set_bytes"),
            })
        finally:
            db.close()
    except ProcessingCancelled:
        _write_status(job_dir, {
            "job_id": job_id, "status": "CANCELLED", "started_utc": start,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "reason": "Operator cancelled the derived job; partial staging was retained",
        })
    except Exception as exc:
        _write_status(job_dir, {
            "job_id": job_id, "status": "FAILED", "started_utc": start,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "reason_type": type(exc).__name__,
            "reason": str(exc) if isinstance(exc, ValueError) else "Processing failed; inspect retained job artifacts",
        })
    finally:
        if engine is not None:
            engine.dispose()


def start_full_video_job(source: Path, expected_sha256: str, *, codec: str,
                         clahe_gamma: bool, infer_foreground: bool = False,
                         osd_roi: list[int] | None = None,
                         allow_high_bit_depth_downconversion: bool = False,
                         subject_roi: list[int] | None = None,
                         lens_calibration: dict | None = None,
                         rolling_shutter_calibration: dict | None = None,
                         interlace_mode: str = "auto",
                         interpolated_view_filter: str | None = None) -> dict:
    if codec not in {"h264", "h265"}:
        raise ValueError("Playback codec must be H.264 or H.265")
    if interlace_mode not in {"auto", "reject"}:
        raise ValueError("Interlace mode must be auto or reject")
    if interpolated_view_filter not in {None, "yadif", "bwdif"}:
        raise ValueError("Viewing deinterlace filter must be yadif, bwdif or disabled")
    if (type(infer_foreground) is not bool or type(clahe_gamma) is not bool or
            type(allow_high_bit_depth_downconversion) is not bool):
        raise ValueError("Processing options must be booleans")
    if osd_roi is not None and (len(osd_roi) != 4 or any(type(v) is not int for v in osd_roi)
                                or min(osd_roi) < 0 or min(osd_roi[2:]) == 0):
        raise ValueError("Manual OSD ROI must be nonnegative x,y and positive width,height")
    if subject_roi is not None and (len(subject_roi) != 4
                                    or any(type(v) is not int for v in subject_roi)
                                    or min(subject_roi[:2]) < 0
                                    or min(subject_roi[2:]) < 16):
        raise ValueError("Manual subject ROI must contain x,y,width,height with at least 16px size")
    if not source.is_file() or sha256_file(source) != expected_sha256:
        raise ValueError("Imported source is unavailable or has changed")
    job_id = uuid.uuid4().hex
    job_dir = _JOBS / job_id
    job_dir.mkdir(exist_ok=False)
    status = {"job_id": job_id, "status": "QUEUED"}
    _write_status(job_dir, status)
    with _LOCK:
        cancel_event = threading.Event()
        _CANCEL[job_id] = cancel_event
        _FUTURES[job_id] = _POOL.submit(
            _run_job, job_dir, source, expected_sha256, codec, clahe_gamma,
            infer_foreground, tuple(osd_roi) if osd_roi is not None else None,
            allow_high_bit_depth_downconversion,
            tuple(subject_roi) if subject_roi is not None else None,
            lens_calibration, rolling_shutter_calibration,
            interlace_mode,
            interpolated_view_filter,
            cancel_event,
        )
    return status


def get_full_video_job(job_id: str) -> dict:
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise KeyError("Unknown full-video job")
    job_dir = _JOBS / job_id
    for attempt in range(5):
        try:
            status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
            break
        except (PermissionError, FileNotFoundError) as exc:
            if attempt == 4:
                raise KeyError("Unknown full-video job") from exc
            time.sleep(.02)
        except (OSError, ValueError) as exc:
            raise KeyError("Unknown full-video job") from exc
    with _LOCK:
        future = _FUTURES.get(job_id)
    if status["status"] in {"QUEUED", "RUNNING", "CANCEL_REQUESTED"} and (future is None or future.done()):
        return {**status, "status": "INTERRUPTED",
                "reason": "Job ended before a complete status was recorded; start a new job to retry"}
    if status["status"] == "COMPLETE":
        base = f"/api/workbench/files/full_video_jobs/{job_id}"
        status["playback_url"] = f"{base}/derived/{status['playback_file']}"
        status["lossless_url"] = f"{base}/derived/processing_lossless_ffv1.mkv"
        status["provenance_url"] = f"{base}/derived/provenance.json"
        status["frame_ledger_url"] = f"{base}/derived/frames.jsonl"
        status["source_bundle_url"] = f"{base}/derived/source_bundle.json"
        status["signer_public_url"] = f"{base}/signer_public.pem"
        if status.get("subject_lock") is not None:
            status["subject_lock_lossless_url"] = f"{base}/derived/subject_locked_ffv1.mkv"
            status["subject_lock_ledger_url"] = f"{base}/derived/subject_frames.jsonl"
        view = (status.get("interlace") or {}).get("interpolated_view")
        if view is not None:
            status["interpolated_view_url"] = f"{base}/derived/{view['file']}"
    return status


def list_full_video_jobs(limit: int = 50) -> list[dict]:
    """Bounded local history, newest jobs first; retained artifacts are untouched."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("History limit must be between 1 and 100")
    directories = sorted((item for item in _JOBS.iterdir() if item.is_dir()),
                         key=lambda item: item.stat().st_mtime, reverse=True)
    results = []
    for directory in directories:
        if len(results) >= limit:
            break
        try:
            status = get_full_video_job(directory.name)
        except KeyError:
            continue
        results.append({key: status.get(key) for key in (
            "job_id", "status", "started_utc", "completed_utc", "frame_count",
            "source_sha256", "timestamp_verdict", "reason",
        )})
    return results


def inspect_full_video_frame(job_id: str, index: int) -> tuple[dict, bytes]:
    """Return a recorded transform decision and its signed-ledger validity mask."""
    status = get_full_video_job(job_id)
    if status["status"] != "COMPLETE" or type(index) is not int or not 0 <= index < status["frame_count"]:
        raise ValueError("Frame inspection requires a completed job and valid frame index")
    root = _JOBS / job_id / "derived"
    report = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    signature = report.pop("provenance_signature_hex", None)
    public_key = (_JOBS / job_id / "signer_public.pem").read_text(encoding="utf-8")
    if (not signature
            or hashlib.sha256(public_key.strip().encode()).hexdigest()
            != report.get("provenance_signer_fingerprint_sha256")
            or not verify_ed25519_sig(public_key, signature,
                                      canonical_json_dumps(report).encode("utf-8"))
            or sha256_file(root / "frames.jsonl") != report.get("frames_jsonl_sha256")):
        raise ValueError("Recorded frame provenance is invalid")
    mask_metadata = report.get("valid_masks")
    if (not isinstance(mask_metadata, dict) or mask_metadata.get("file") != "valid_masks.bin"
            or mask_metadata.get("encoding") != "PACKBITS_BIG_ENDIAN_ROW_MAJOR"):
        raise ValueError("This job has no recorded frame masks")
    width, height = report["width"], report["height"]
    mask_size = (width * height + 7) // 8
    if mask_metadata.get("bytes_per_frame") != mask_size or not 0 < mask_size <= 32 * 1024 * 1024:
        raise ValueError("Recorded frame-mask dimensions are invalid")
    with (root / "frames.jsonl").open("r", encoding="utf-8") as ledger:
        for _ in range(index):
            if not ledger.readline():
                raise ValueError("Frame ledger is incomplete")
        line = ledger.readline(1_000_001)
        if not line or len(line) > 1_000_000:
            raise ValueError("Frame ledger row is missing or oversized")
    row = json.loads(line)
    if row["index"] != index:
        raise ValueError("Frame ledger index differs from requested frame")
    with (root / "valid_masks.bin").open("rb") as stream:
        stream.seek(index * mask_size)
        packed = stream.read(mask_size)
    if len(packed) != mask_size:
        raise ValueError("Frame mask is incomplete")
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=width * height)
    mask = mask.reshape(height, width).astype(bool)
    if image_sha(mask) != row["valid_mask_sha256"]:
        raise ValueError("Frame mask differs from recorded hash")
    success, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not success:
        raise ValueError("Frame mask could not be rendered")
    return row, png.tobytes()


def cancel_full_video_job(job_id: str) -> dict:
    """Request cooperative cancellation; never delete a retained artifact."""
    status = get_full_video_job(job_id)
    if status["status"] not in {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}:
        return status
    with _LOCK:
        event = _CANCEL.get(job_id)
        future = _FUTURES.get(job_id)
        if event is None or future is None:
            raise KeyError("Unknown active full-video job")
        event.set()
        queued_cancelled = future.cancel()
    job_dir = _JOBS / job_id
    updated = {"job_id": job_id, "status": "CANCELLED" if queued_cancelled else "CANCEL_REQUESTED",
               "reason": "Operator requested cancellation; partial staging is retained"}
    _write_status(job_dir, updated)
    return updated
