"""Persistent Backend Job Manager & Resource-Aware Multitasking Scheduler for M1-M9 Workbench."""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import psutil

from forensic_workbench.backend.results_store import (
    OPERATION_META,
    build_canonical_spec,
    evaluate_config,
    register_result,
)
from forensic_workbench.backend.state import append_history_entry, get_evidence


_JOBS_DB_PATH: Optional[Path] = None


def _jobs_db_path() -> Path:
    from forensic_workbench.backend.config import WORKSPACE_DIR
    global _JOBS_DB_PATH
    if _JOBS_DB_PATH is None:
        _JOBS_DB_PATH = WORKSPACE_DIR / "workbench_jobs.db"
    return _JOBS_DB_PATH


_DB_LOCK = threading.RLock()
_SCHED_LOCK = threading.Condition()

_MAX_LIGHT_CONCURRENT = 2
_MAX_HEAVY_CONCURRENT = 1
_MIN_FREE_RAM_MB = 384.0

_ACTIVE_STATES = ("QUEUED", "PREPARING", "PROCESSING", "FINALIZING")
_RUNNING_STATES = ("PREPARING", "PROCESSING", "FINALIZING")

# In-memory live handles only for jobs running in THIS process
_LIVE_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_LIVE_WORKERS: Dict[str, threading.Thread] = {}
_LIVE_STAGE_STEPS: Dict[str, List[Dict[str, Any]]] = {}
_ACTIVE_MODULE_REFS: Dict[str, int] = {}
_DISPATCH_STARTED = False
_SCHED_STOP = threading.Event()
_SCHED_THREAD: Optional[threading.Thread] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_conn() -> sqlite3.Connection:
    p = _jobs_db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _init_jobs_db() -> None:
    with _DB_LOCK:
        with _get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workbench_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    input_artifact_id TEXT,
                    input_sha256 TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    input_label TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    module TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    scope_summary TEXT NOT NULL,
                    frame_range_json TEXT NOT NULL,
                    roi_json TEXT,
                    selected_track TEXT,
                    model_id TEXT,
                    model_weight_hash TEXT,
                    runtime TEXT,
                    version_tag TEXT NOT NULL,
                    seed INTEGER,
                    determinism_mode TEXT NOT NULL,
                    normalized_params_json TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress_pct REAL NOT NULL,
                    frames_processed INTEGER NOT NULL,
                    frames_accepted INTEGER NOT NULL,
                    frames_rejected INTEGER NOT NULL,
                    frames_failed INTEGER NOT NULL,
                    frames_total INTEGER NOT NULL,
                    elapsed_sec REAL NOT NULL,
                    fps REAL,
                    eta_sec REAL,
                    rss_mb REAL,
                    concurrency_class TEXT NOT NULL,
                    queue_reason TEXT NOT NULL,
                    worker_mode TEXT NOT NULL,
                    result_id TEXT,
                    error_message TEXT,
                    cancel_requested INTEGER NOT NULL,
                    created_utc TEXT NOT NULL,
                    started_utc TEXT,
                    completed_utc TEXT,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wb_jobs_status "
                "ON workbench_jobs (status, created_utc ASC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wb_jobs_fp "
                "ON workbench_jobs (evidence_id, config_fingerprint)"
            )
            conn.commit()


def _row_to_job(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    return {
        "job_id": d["job_id"],
        "session_id": d["session_id"],
        "evidence_id": d["evidence_id"],
        "source_sha256": d["source_sha256"],
        "input_artifact_id": d["input_artifact_id"],
        "input_sha256": d["input_sha256"],
        "input_path": d["input_path"],
        "input_label": d["input_label"],
        "config_fingerprint": d["config_fingerprint"],
        "module": d["module"],
        "operation": d["operation"],
        "display_name": d["display_name"],
        "scope": d["scope"],
        "scope_summary": d["scope_summary"],
        "frame_range": json.loads(d["frame_range_json"]),
        "roi": json.loads(d["roi_json"]) if d["roi_json"] else None,
        "selected_track": d["selected_track"],
        "model_id": d["model_id"],
        "model_weight_hash": d["model_weight_hash"],
        "runtime": d["runtime"],
        "version_tag": d["version_tag"],
        "seed": d["seed"],
        "determinism_mode": d["determinism_mode"],
        "normalized_params": json.loads(d["normalized_params_json"]),
        "status": d["status"],
        "stage": d["stage"],
        "progress_pct": round(float(d["progress_pct"]), 1),
        "frames_processed": int(d["frames_processed"]),
        "frames_accepted": int(d["frames_accepted"]),
        "frames_rejected": int(d["frames_rejected"]),
        "frames_failed": int(d["frames_failed"]),
        "frames_total": int(d["frames_total"]),
        "elapsed_sec": round(float(d["elapsed_sec"]), 2),
        "fps": round(float(d["fps"]), 2) if d["fps"] is not None else None,
        "eta_sec": round(float(d["eta_sec"]), 1) if d["eta_sec"] is not None else None,
        "rss_mb": round(float(d["rss_mb"]), 1) if d["rss_mb"] is not None else None,
        "concurrency_class": d["concurrency_class"],
        "queue_reason": d["queue_reason"],
        "worker_mode": d["worker_mode"],
        "result_id": d["result_id"],
        "error_message": d["error_message"],
        "cancel_requested": bool(d["cancel_requested"]),
        "created_utc": d["created_utc"],
        "started_utc": d["started_utc"],
        "completed_utc": d["completed_utc"],
        "updated_utc": d["updated_utc"],
        "stage_steps": list(_LIVE_STAGE_STEPS.get(d["job_id"]) or []),
    }


def recover_orphaned_jobs() -> int:
    """Mark any active DB jobs whose workers died on server restart as INTERRUPTED."""
    now = _utc_now()
    count = 0
    with _DB_LOCK:
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT job_id, status FROM workbench_jobs WHERE status IN ('QUEUED','PREPARING','PROCESSING','FINALIZING')"
            ).fetchall()
            for r in rows:
                jid = r["job_id"]
                if jid not in _LIVE_WORKERS:
                    conn.execute(
                        """
                        UPDATE workbench_jobs
                        SET status = 'INTERRUPTED',
                            stage = 'Interrupted (server restarted before completion)',
                            queue_reason = '',
                            error_message = 'Background worker exited during server restart before completion; ready to retry.',
                            completed_utc = ?,
                            updated_utc = ?
                        WHERE job_id = ?
                        """,
                        (now, now, jid),
                    )
                    count += 1
            conn.commit()
    return count


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute("SELECT * FROM workbench_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return _row_to_job(row) if row is not None else None


def list_jobs(
    *,
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    args: List[Any] = []
    if session_id:
        clauses.append("session_id = ?")
        args.append(session_id)
    if evidence_id:
        clauses.append("evidence_id = ?")
        args.append(evidence_id)
    if status:
        clauses.append("status = ?")
        args.append(status.upper())
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM workbench_jobs {where} ORDER BY created_utc DESC LIMIT ?"
    args.append(limit)
    with _DB_LOCK:
        with _get_conn() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
            return [_row_to_job(r) for r in rows]


def find_active_job_by_fingerprint(evidence_id: str, config_fingerprint: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM workbench_jobs "
                "WHERE evidence_id = ? AND config_fingerprint = ? "
                "AND status IN ('QUEUED','PREPARING','PROCESSING','FINALIZING') "
                "ORDER BY created_utc DESC LIMIT 1",
                (evidence_id, config_fingerprint),
            ).fetchone()
            return _row_to_job(row) if row is not None else None


def get_active_module_refs() -> Dict[str, int]:
    with _SCHED_LOCK:
        return {k: v for k, v in _ACTIVE_MODULE_REFS.items() if v > 0}


def safe_unload_models(target_module: Optional[str] = None) -> Dict[str, Any]:
    """Unload model caches safely while protecting models in use by active running jobs."""
    from forensic_workbench.adapters.m5_m9_adapter import unload_workbench_models

    refs = get_active_module_refs()
    target_up = target_module.upper() if target_module else None

    if target_up:
        if refs.get(target_up, 0) > 0:
            return {
                "status": "DEFERRED_ACTIVE_JOB",
                "target_module": target_up,
                "active_refs": refs,
                "message": f"Deferred model unload for {target_up}: {refs[target_up]} active job(s) using it.",
            }
        res = unload_workbench_models(target_module=target_module)
        return {"status": "UNLOADED", "active_refs": refs, "details": res}

    # Unload all idle modules only
    unloaded = {}
    deferred = {}
    for mod_code in ("M5", "M6", "M7", "M8", "M9", "M10"):
        if refs.get(mod_code, 0) > 0:
            deferred[mod_code] = refs[mod_code]
        else:
            unloaded[mod_code] = unload_workbench_models(target_module=mod_code.lower())
    return {
        "status": "PARTIAL" if deferred else "UNLOADED",
        "unloaded": unloaded,
        "deferred_active_modules": deferred,
    }


def _update_job_fields(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    with _DB_LOCK:
        with _get_conn() as conn:
            cur_row = conn.execute("SELECT status, progress_pct FROM workbench_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if cur_row is None:
                return
            # Enforce strictly monotonic progress unless resetting to 0
            if "progress_pct" in fields and fields["progress_pct"] is not None:
                new_p = float(fields["progress_pct"])
                old_p = float(cur_row["progress_pct"])
                if new_p < old_p and fields.get("status") not in ("FAILED", "CANCELLED", "INTERRUPTED"):
                    fields["progress_pct"] = old_p
            fields["updated_utc"] = _utc_now()
            cols = ", ".join(f"{k} = ?" for k in fields.keys())
            vals = list(fields.values()) + [job_id]
            conn.execute(f"UPDATE workbench_jobs SET {cols} WHERE job_id = ?", tuple(vals))
            conn.commit()


def _is_cancel_requested(job_id: str, cancel_event: threading.Event) -> bool:
    if cancel_event.is_set():
        return True
    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute("SELECT cancel_requested FROM workbench_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row and int(row["cancel_requested"]) == 1:
                cancel_event.set()
                return True
    return False


# ---------------------------------------------------------------------------
# Operation Dispatcher & Monotonic Progress Execution
# ---------------------------------------------------------------------------

def _execute_spec_job(job_id: str, spec: Dict[str, Any], cancel_event: threading.Event) -> Dict[str, Any]:
    """Execute one canonical workbench operation with real frame/stage progress callbacks."""
    op = spec["operation"]
    sid = spec["session_id"]
    eid = spec["evidence_id"]
    params = dict(spec["normalized_params"])
    src_path = spec["input_path"]
    is_derived = bool(spec.get("input_artifact_id"))
    override = src_path if is_derived else None
    t0 = time.perf_counter()

    proc = psutil.Process(os.getpid())
    state_track = {"last_write_t": 0.0, "last_pct": 4.0, "last_written_pct": 4.0}

    def _emit_progress(info: Dict[str, Any]) -> None:
        now_t = time.perf_counter()
        raw_pct = info.get("progress_pct")
        if raw_pct is None:
            raw_pct = info.get("percent")
        fdone = int(info.get("frames_done") or info.get("processed_frames") or info.get("frames_processed") or 0)
        ftotal = int(info.get("frames_total") or info.get("total_frames") or 0)
        facc = int(info.get("frames_accepted") if info.get("frames_accepted") is not None else fdone)
        frej = int(info.get("frames_rejected") or 0)
        ffail = int(info.get("frames_failed") or 0)

        if raw_pct is not None:
            # Map runner [0..100] safely into [5.0..95.0] so 100% waits for artifact finalization
            scaled_pct = 5.0 + (min(99.5, max(0.0, float(raw_pct))) / 100.0) * 90.0
        elif ftotal > 0:
            scaled_pct = 5.0 + (min(1.0, fdone / float(ftotal)) * 90.0)
        else:
            scaled_pct = state_track["last_pct"]

        scaled_pct = round(max(state_track["last_pct"], min(95.0, scaled_pct)), 1)
        state_track["last_pct"] = scaled_pct

        # Always flush first update, end frame, or >= 5% advance; otherwise throttle at ~6 Hz
        pct_delta = abs(scaled_pct - state_track["last_written_pct"])
        if (
            state_track["last_write_t"] > 0.0
            and (now_t - state_track["last_write_t"]) < 0.16
            and pct_delta < 5.0
            and (ftotal == 0 or fdone != ftotal)
        ):
            return
        state_track["last_write_t"] = now_t
        state_track["last_written_pct"] = scaled_pct

        el = float(info.get("elapsed_sec") or (now_t - t0))
        fps_v = float(info["fps"]) if info.get("fps") is not None else (fdone / el if (fdone > 0 and el > 0.05) else None)
        eta_v = float(info["eta_sec"]) if info.get("eta_sec") is not None else (((ftotal - fdone) / fps_v) if (ftotal > fdone and fps_v and fps_v > 0.01) else None)
        rss_v = float(info.get("rss_mb") or (proc.memory_info().rss / (1024 ** 2)))
        if isinstance(info.get("stage_steps"), list):
            _LIVE_STAGE_STEPS[job_id] = [dict(s) for s in info["stage_steps"]]
        stage_lbl = str(info.get("stage") or f"Processing {spec['display_name']}")
        if ftotal > 0 and "frame" not in stage_lbl.lower():
            stage_lbl = f"{stage_lbl} ({fdone}/{ftotal})"

        _update_job_fields(
            job_id,
            status="PROCESSING",
            stage=stage_lbl,
            progress_pct=scaled_pct,
            frames_processed=fdone,
            frames_accepted=facc,
            frames_rejected=frej,
            frames_failed=ffail,
            frames_total=ftotal,
            elapsed_sec=round(el, 2),
            fps=round(fps_v, 2) if fps_v is not None else None,
            eta_sec=round(eta_v, 1) if eta_v is not None else None,
            rss_mb=round(rss_v, 1),
        )

    _update_job_fields(
        job_id,
        status="PREPARING",
        stage=f"Preparing {spec['display_name']}",
        progress_pct=3.0,
        started_utc=_utc_now(),
        queue_reason="",
    )

    if _is_cancel_requested(job_id, cancel_event):
        raise RuntimeError("Job cancelled before execution")

    # Execute actual module runner cleanly
    payload: Dict[str, Any]
    if op == "m1_format_check":
        from forensic_workbench.adapters.m1_adapter import run_m1_inspection
        _emit_progress({"stage": "Running M1 format & demux inspection", "progress_pct": 25.0, "frames_done": 1, "frames_total": 2})
        payload = run_m1_inspection(
            Path(src_path),
            run_disposable_intake=bool(params.get("run_disposable_intake", False)),
            max_timeline_frames=int(params.get("max_timeline_frames", 120)),
        )
        _emit_progress({"stage": "M1 container analysis ready", "progress_pct": 90.0, "frames_done": 2, "frames_total": 2})

    elif op == "m2_custody_verify":
        from forensic_workbench.adapters.m2_adapter import generate_and_verify_disposable_bundle, verify_existing_bundle
        _emit_progress({"stage": "Verifying SHA-256 & Ed25519 custody signatures", "progress_pct": 35.0})
        if params.get("bundle_path"):
            payload = verify_existing_bundle(
                Path(params["bundle_path"]),
                raw_video_path=Path(params["raw_video_path"]) if params.get("raw_video_path") else None,
                tsa_ca_file=Path(params["tsa_ca_file"]) if params.get("tsa_ca_file") else None,
            )
        else:
            payload = generate_and_verify_disposable_bundle(Path(src_path))
        _emit_progress({"stage": "Custody verification complete", "progress_pct": 90.0})

    elif op == "m3_single":
        from forensic_workbench.adapters.m3_adapter import execute_m3_single_operation
        payload = execute_m3_single_operation(
            Path(src_path),
            operation=str(params["operation"]),
            params=dict(params.get("params") or {}),
            tier=str(params.get("tier") or "evidentiary"),
            start_frame=int(params.get("start_frame") or 0),
            max_frames=params.get("max_frames"),
            seed=int(params.get("seed") or 42),
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
        )

    elif op == "m3_pipeline":
        from forensic_workbench.adapters.m3_adapter import execute_m3_pipeline
        payload = execute_m3_pipeline(
            Path(src_path),
            tier=str(params.get("tier") or "evidentiary"),
            nodes_spec=list(params.get("nodes") or []),
            start_frame=int(params.get("start_frame") or 0),
            max_frames=params.get("max_frames"),
            seed=int(params.get("seed") or 42),
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
        )

    elif op == "m4_p1_transform":
        from forensic_workbench.adapters.m4_adapter import run_p1_reference_demo
        _emit_progress({"stage": "Computing M4 P1 transform warp & residuals", "progress_pct": 40.0})
        payload = run_p1_reference_demo(
            video_path=None if params.get("use_synthetic") else Path(src_path),
            frame_index=int(params.get("frame_index") or 0),
            use_synthetic=bool(params.get("use_synthetic", True)),
            synthetic_seed=int(params.get("synthetic_seed") or 20261120),
            tx=float(params.get("tx") or 12.0),
            ty=float(params.get("ty") or -6.0),
            angle_deg=float(params.get("angle_deg") or 2.5),
            scale_x=float(params.get("scale_x") or 1.0),
            scale_y=float(params.get("scale_y") or 1.0),
            resize_factor=params.get("resize_factor"),
        )

    elif op == "m4_p2_register":
        from forensic_workbench.adapters.m4_adapter import run_p2_registration_demo
        _emit_progress({"stage": "Running SIFT/ORB feature registration", "progress_pct": 45.0})
        payload = run_p2_registration_demo(
            video_path=None if params.get("use_synthetic") else Path(src_path),
            ref_frame_index=int(params.get("ref_frame_index") or 0),
            target_frame_index=int(params.get("target_frame_index") or 1),
            use_synthetic=bool(params.get("use_synthetic", False)),
            synthetic_seed=int(params.get("synthetic_seed") or 1001),
            synthetic_kind=str(params.get("synthetic_kind") or "affine"),
            synthetic_noise=float(params.get("synthetic_noise") or 0.0),
            partial_overlap=bool(params.get("partial_overlap", False)),
            detector=str(params.get("detector") or "sift"),
            estimator=str(params.get("estimator") or "RANSAC"),
            ratio_threshold=float(params.get("ratio_threshold") or 0.8),
            mutual_nearest=bool(params.get("mutual_nearest", False)),
            reproj_threshold_px=float(params.get("reproj_threshold_px") or 3.0),
        )

    elif op == "m4_p4_evaluate":
        from forensic_workbench.adapters.m4_adapter import run_p4_reliability_demo
        _emit_progress({"stage": "Evaluating P4 registration reliability gate", "progress_pct": 45.0})
        payload = run_p4_reliability_demo(
            video_path=None if params.get("use_synthetic") else Path(src_path),
            ref_frame_index=int(params.get("ref_frame_index") or 0),
            target_frame_index=int(params.get("target_frame_index") or 1),
            use_synthetic=bool(params.get("use_synthetic", False)),
            synthetic_seed=int(params.get("synthetic_seed") or 1001),
            synthetic_kind=str(params.get("synthetic_kind") or "affine"),
            detector=str(params.get("detector") or "sift"),
            force_wrong_estimate=bool(params.get("force_wrong_estimate", False)),
        )

    elif op == "m4_p5_temporal":
        from forensic_workbench.adapters.m4_adapter import run_p5_temporal_demo
        _emit_progress({"stage": "Analyzing temporal continuity & motion masks", "progress_pct": 45.0})
        payload = run_p5_temporal_demo(
            Path(src_path),
            start_frame=int(params.get("start_frame") or 0),
            max_frames=int(params.get("max_frames") or 24),
            osd_roi=params.get("osd_roi"),
            duplicate_tolerance=int(params.get("duplicate_tolerance") or 0),
            cut_mean_difference=float(params.get("cut_mean_difference") or 30.0),
            gap_factor=float(params.get("gap_factor") or 1.5),
            moving_threshold=int(params.get("moving_threshold") or 50),
        )

    elif op == "m4_p6_stabilize":
        from forensic_workbench.adapters.m4_adapter import run_p6_stabilization_demo
        _emit_progress({"stage": "Stabilizing frame window preview", "progress_pct": 40.0})
        payload = run_p6_stabilization_demo(
            Path(src_path),
            start_frame=int(params.get("start_frame") or 0),
            max_frames=int(params.get("max_frames") or 24),
            reference_index=int(params.get("reference_index") or 0),
            detector=str(params.get("detector") or "sift"),
        )

    elif op == "m4_p7_interlace":
        from forensic_workbench.adapters.m4_adapter import run_p7_interlace_demo
        _emit_progress({"stage": "Separating odd/even scanline fields", "progress_pct": 50.0})
        payload = run_p7_interlace_demo(
            Path(src_path),
            frame_index=int(params.get("frame_index") or 0),
            declared_order=str(params.get("declared_order") or "tff"),
        )

    elif op == "m4_full_video":
        from forensic_workbench.adapters.full_video_adapter import (
            cancel_full_video_job,
            get_full_video_job,
            start_full_video_job,
        )
        m4_st = start_full_video_job(
            Path(src_path),
            spec["input_sha256"],
            codec=str(params.get("playback_codec") or "h264"),
            clahe_gamma=bool(params.get("clahe_gamma", False)),
            infer_foreground=bool(params.get("infer_foreground", False)),
            allow_high_bit_depth_downconversion=bool(params.get("allow_high_bit_depth_downconversion", False)),
            osd_roi=params.get("osd_roi"),
            subject_roi=params.get("subject_roi"),
            lens_calibration=params.get("lens_calibration"),
            rolling_shutter_calibration=params.get("rolling_shutter_calibration"),
            interlace_mode=str(params.get("interlace_mode") or "auto"),
            interpolated_view_filter=(
                params.get("interpolated_view_filter")
                if params.get("interpolated_view_filter") in ("yadif", "bwdif")
                else None
            ),
        )
        m4_jid = m4_st["job_id"]
        while True:
            if _is_cancel_requested(job_id, cancel_event):
                try:
                    cancel_full_video_job(m4_jid)
                except Exception:
                    pass
                raise RuntimeError("Job cancelled by operator")
            cur = get_full_video_job(m4_jid)
            st = cur.get("status")
            cur_tot = int(cur.get("total_frames") or cur.get("frame_count") or 0)
            cur_done = int(cur.get("processed_frames") or (cur_tot if st == "COMPLETE" else 0))
            cur_pct = cur.get("progress_percent")
            if cur_pct is None:
                cur_pct = 100.0 if st == "COMPLETE" else (((cur_done / float(cur_tot)) * 100.0) if cur_tot > 0 else 0.0)
            if st != "COMPLETE":
                _emit_progress({
                    "stage": cur.get("stage") or "M4 full video stabilization",
                    "progress_pct": cur_pct,
                    "frames_done": cur_done,
                    "frames_accepted": cur.get("accepted_frames") if cur.get("accepted_frames") is not None else cur_done,
                    "frames_rejected": cur.get("rejected_frames") or 0,
                    "frames_failed": cur.get("failed_frames") or 0,
                    "frames_total": cur_tot,
                })
            if st == "COMPLETE":
                payload = {**cur, "m4_job_id": m4_jid}
                arts = []
                for key, role in (
                    ("playback_url", "PRIMARY_PLAYBACK"),
                    ("lossless_url", "LOSSLESS_FFV1"),
                    ("provenance_url", "PROVENANCE_JSON"),
                    ("frame_ledger_url", "FRAME_LEDGER"),
                    ("source_bundle_url", "SOURCE_BUNDLE"),
                ):
                    if cur.get(key):
                        arts.append({"role": role, "url": cur[key]})
                payload["artifacts"] = arts
                payload["video_url"] = cur.get("playback_url")
                break
            elif st in ("CANCELLED", "INTERRUPTED"):
                raise RuntimeError(cur.get("reason") or f"M4 job ended with status {st}")
            elif st == "FAILED":
                raise RuntimeError(cur.get("error") or cur.get("reason") or "M4 full video processing failed")
            time.sleep(0.35)

    elif op == "m5_analyze":
        from forensic_workbench.adapters.m5_m9_adapter import run_m5_analyze_evidence
        payload = run_m5_analyze_evidence(
            sid, eid, allow_ai=bool(params.get("allow_ai", True)),
            source_path_override=override, progress_cb=_emit_progress,
        )

    elif op == "m5_preview":
        from forensic_workbench.adapters.m5_m9_adapter import run_m5_preview_evidence
        payload = run_m5_preview_evidence(
            sid, eid,
            frame_index=int(params.get("frame_index") or 0),
            steps=params.get("steps"),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
        )

    elif op == "m5_video":
        from forensic_workbench.adapters.m5_m9_adapter import run_m5_video_evidence
        payload = run_m5_video_evidence(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            steps=params.get("steps"),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
            export_formats=params.get("export_formats"),
        )

    elif op == "m6_preview":
        from forensic_workbench.adapters.m5_m9_adapter import run_m6_preview_evidence
        payload = run_m6_preview_evidence(
            sid, eid,
            frame_index=int(params.get("frame_index") or 0),
            steps=params.get("steps"),
            enable_multiframe=bool(params.get("enable_multiframe", False)),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
        )

    elif op == "m6_video":
        from forensic_workbench.adapters.m5_m9_adapter import run_m6_video_evidence
        payload = run_m6_video_evidence(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            steps=params.get("steps"),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
            export_formats=params.get("export_formats"),
        )

    elif op == "auto_preprocess":
        from forensic_workbench.adapters.m5_m9_adapter import run_auto_preprocess_evidence
        payload = run_auto_preprocess_evidence(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            apply_detail_cleanup=bool(params.get("apply_detail_cleanup", False)),
            enable_stabilization=bool(params.get("enable_stabilization", False)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
            export_formats=params.get("export_formats"),
        )

    elif op == "manual_preprocess":
        from forensic_workbench.adapters.m5_m9_adapter import run_manual_preprocess_evidence
        payload = run_manual_preprocess_evidence(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            steps=params.get("steps"),
            allow_lead=bool(params.get("allow_lead", False)),
            watermark_lead=bool(params.get("watermark_lead", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
            export_formats=params.get("export_formats"),
        )

    elif op == "m7_analyze":
        from forensic_workbench.adapters.m5_m9_adapter import run_m7_analysis_evidence
        payload = run_m7_analysis_evidence(
            sid, eid,
            model_id=str(params.get("model_id") or "yolox_nano"),
            runtime=str(params.get("runtime") or "onnxruntime"),
            target_group=str(params.get("target_group") or "all"),
            custom_classes=params.get("custom_classes"),
            tracker_type=str(params.get("tracker_type") or "bytetrack"),
            motion_method=str(params.get("motion_method") or "none"),
            flow_method=str(params.get("flow_method") or "lucas_kanade"),
            conf_threshold=float(params.get("conf_threshold") or 0.25),
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
            export_formats=params.get("export_formats"),
        )

    elif op == "m8_alpr":
        from forensic_workbench.adapters.m5_m9_adapter import run_m8_alpr_evidence
        payload = run_m8_alpr_evidence(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            restoration_mode=str(params.get("restoration_mode") or "compare_all"),
            ocr_engine=str(params.get("ocr_engine") or "ppocr_v4_rec"),
            manual_bbox_xyxy=params.get("manual_bbox_xyxy"),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_event=cancel_event,
            export_formats=params.get("export_formats"),
        )

    elif op == "m8_find_plates":
        from forensic_workbench.adapters.goal_adaptive_engine import run_m8_find_plates_goal
        payload = run_m8_find_plates_goal(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            roi_xyxy=params.get("roi_xyxy"),
            retry_policy=str(params.get("retry_policy") or "adaptive"),
            retry_budget_intervals=int(params.get("retry_budget_intervals") or 12),
            retry_budget_crops=int(params.get("retry_budget_crops") or 36),
            retry_budget_ocr_calls=int(params.get("retry_budget_ocr_calls") or 96),
            primary_detector_id=str(params.get("primary_detector_id") or "yolov9_t384_plate"),
            strong_detector_id=str(params.get("strong_detector_id") or "yolov9_s608_plate"),
            primary_ocr_engine=str(params.get("primary_ocr_engine") or "ppocr_v4_rec"),
            secondary_ocr_engine=str(params.get("secondary_ocr_engine") or "parseq_base"),
            use_conditional_second_ocr=bool(params.get("use_conditional_second_ocr", True)),
            enable_double_line_split=bool(params.get("enable_double_line_split", True)),
            allowed_indian_formats=params.get("allowed_indian_formats"),
            allow_ai_lead_crop=bool(params.get("allow_ai_lead_crop", False)),
            enable_m4_check=bool(params.get("enable_m4_check", True)),
            enable_m7_guidance=bool(params.get("enable_m7_guidance", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
        )

    elif op == "m9_find_faces":
        from forensic_workbench.adapters.goal_adaptive_engine import run_m9_find_faces_goal
        payload = run_m9_find_faces_goal(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            roi_xyxy=params.get("roi_xyxy"),
            retry_policy=str(params.get("retry_policy") or "adaptive"),
            retry_budget_intervals=int(params.get("retry_budget_intervals") or 12),
            retry_budget_crops=int(params.get("retry_budget_crops") or 24),
            primary_detector_id=str(params.get("primary_detector_id") or "yunet_2023mar"),
            fallback_detector_id=str(params.get("fallback_detector_id") or "scrfd_500m_bn"),
            enable_m7_person_guidance=bool(params.get("enable_m7_person_guidance", True)),
            enable_m4_check=bool(params.get("enable_m4_check", True)),
            restoration_mode=str(params.get("restoration_mode") or "conservative"),
            enable_gfpgan=bool(params.get("enable_gfpgan", False)),
            gfpgan_blend=float(params.get("gfpgan_blend") or 0.80),
            enable_codeformer=bool(params.get("enable_codeformer", False)),
            codeformer_fidelity=float(params.get("codeformer_fidelity") or 0.75),
            enable_multiframe_fusion=bool(params.get("enable_multiframe_fusion", True)),
            watermark_lead_outputs=bool(params.get("watermark_lead_outputs", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
        )

    elif op == "unified_goal":
        from forensic_workbench.adapters.unified_goal_coordinator import run_unified_goal_analysis
        payload = run_unified_goal_analysis(
            sid, eid,
            objectives=params.get("objectives"),
            mode=str(params.get("mode") or "automatic"),
            manual_steps=params.get("manual_steps"),
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            roi_xyxy=params.get("roi_xyxy"),
            settings=params,
            source_path_override=override,
            input_artifact_id=spec.get("input_artifact_id"),
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
            cancel_event=cancel_event,
        )

    elif op == "m8_m9_find_faces_and_plates":
        from forensic_workbench.adapters.goal_adaptive_engine import run_m8_m9_find_faces_and_plates_goal
        payload = run_m8_m9_find_faces_and_plates_goal(
            sid, eid,
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            sample_stride=int(params.get("sample_stride") or 1),
            roi_xyxy=params.get("roi_xyxy"),
            m8_settings=params.get("m8"),
            m9_settings=params.get("m9"),
            adaptive_quiet_schedule=bool(params.get("adaptive_quiet_schedule", True)),
            pass2_sparse_seek=bool(params.get("pass2_sparse_seek", True)),
            ocr_early_stop=bool(params.get("ocr_early_stop", True)),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
        )

    elif op == "m9_restore":
        from forensic_workbench.adapters.m5_m9_adapter import run_m9_face_evidence
        payload = run_m9_face_evidence(
            sid, eid,
            frame_index=int(params.get("frame_index") or 0),
            start_frame=int(params.get("start_frame") or 0),
            end_frame=params.get("end_frame"),
            restoration_mode=str(params.get("restoration_mode") or "conservative"),
            detector_id=str(params.get("detector_id") or "yunet_2023mar"),
            enable_gfpgan=bool(params.get("enable_gfpgan", False)),
            gfpgan_blend=float(params.get("gfpgan_blend") or 0.80),
            enable_codeformer=bool(params.get("enable_codeformer", False)),
            codeformer_fidelity=float(params.get("codeformer_fidelity") or 0.75),
            enable_multiframe=bool(params.get("enable_multiframe", True)),
            manual_bbox_xyxy=params.get("manual_bbox_xyxy"),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
            export_formats=params.get("export_formats"),
        )

    elif op == "workflow_run":
        from cctv_forensics.integrated.contracts import IntegratedWorkflowConfig, WorkflowId
        from forensic_workbench.adapters.m5_m9_adapter import run_integrated_workbench_workflow

        cfg_kwargs: Dict[str, Any] = {
            "workflow": WorkflowId(params.get("workflow") or "workflow_a_restoration"),
            "start_frame": int(params.get("start_frame") or 0),
            "end_frame": params.get("end_frame"),
            "sample_stride": int(params.get("sample_stride") or 1),
            "m4_detector": str(params.get("m4_detector") or "sift"),
            "m5_allow_lead": bool(params.get("m5_allow_lead", False)),
            "m6_allow_lead": bool(params.get("m6_allow_lead", False)),
            "m6_enable_multiframe": bool(params.get("m6_enable_multiframe", False)),
            "m7_model_id": str(params.get("m7_model_id") or "yolox_nano"),
            "m7_conf_threshold": float(params.get("m7_conf_threshold") or 0.25),
            "m8_restoration_mode": str(params.get("m8_restoration_mode") or "conservative"),
            "m8_manual_roi_xyxy": params.get("m8_manual_roi_xyxy"),
            "m9_restoration_mode": str(params.get("m9_restoration_mode") or "conservative"),
            "m9_enable_gfpgan": bool(params.get("m9_enable_gfpgan", False)),
            "m9_enable_codeformer": bool(params.get("m9_enable_codeformer", False)),
            "m9_enable_multiframe": bool(params.get("m9_enable_multiframe", True)),
            "m9_manual_roi_xyxy": params.get("m9_manual_roi_xyxy"),
            "export_formats": list(params.get("export_formats") or ["h264_mp4"]),
            "watermark_lead_outputs": bool(params.get("watermark_lead_outputs", True)),
            "unload_after_stage": bool(params.get("unload_after_stage", False)),
        }
        for fname in ("enable_m4", "enable_m5", "enable_m6", "enable_m7", "enable_m8", "enable_m9"):
            if params.get(fname) is not None:
                cfg_kwargs[fname] = bool(params[fname])

        payload = run_integrated_workbench_workflow(
            sid, eid,
            IntegratedWorkflowConfig(**cfg_kwargs),
            source_path_override=override,
            progress_cb=_emit_progress,
            cancel_check=lambda: _is_cancel_requested(job_id, cancel_event),
        )
    else:
        raise ValueError(f"Unsupported workbench job operation '{op}'")

    if _is_cancel_requested(job_id, cancel_event):
        raise RuntimeError("Job cancelled by operator")

    return payload


def _worker_main(job_id: str, spec: Dict[str, Any], cancel_event: threading.Event) -> None:
    t0 = time.perf_counter()
    mod = spec["module"]
    try:
        payload = _execute_spec_job(job_id, spec, cancel_event)
        if _is_cancel_requested(job_id, cancel_event):
            raise RuntimeError("Job cancelled by operator")

        # Stage: FINALIZING (outputs ready -> verify & record provenance BEFORE hitting 100%)
        _update_job_fields(
            job_id,
            status="FINALIZING",
            stage="Finalizing output artifacts & SHA-256 provenance",
            progress_pct=97.5,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        is_partial = bool(
            (spec["operation"] == "m8_m9_find_faces_and_plates" and payload.get("combined_status") == "PARTIAL_FAILURE")
            or (spec["operation"] == "unified_goal" and payload.get("unified_status") == "PARTIAL_FAILURE")
        )
        reg_status = "PARTIAL_FAILURE" if is_partial else "COMPLETED"
        reg_note = str(payload.get("partial_failure_reason") or "One branch failed while sibling completed") if is_partial else ""
        result_rec = register_result(
            spec=spec,
            payload=payload,
            job_id=job_id,
            duration_ms=duration_ms,
            status=reg_status,
            availability_note=reg_note,
        )
        append_history_entry(
            module=mod,
            operation=spec["display_name"],
            status="PARTIAL_FAILURE" if is_partial else "PASS",
            session_id=spec["session_id"],
            evidence_id=spec["evidence_id"],
            duration_ms=duration_ms,
            parameters=spec["normalized_params"],
            inputs={"source_sha256": spec["source_sha256"], "input_sha256": spec["input_sha256"], "input_label": spec["input_label"]},
            outputs={"result_id": result_rec["result_id"], "version": result_rec["version_label"], "config_fingerprint": spec["config_fingerprint"]},
            artifacts=result_rec.get("output_artifacts", []),
            warnings=result_rec.get("warnings", []),
            logs=[f"Background job {job_id} finished ({reg_status}) -> {result_rec['version_label']} ({spec['scope_summary']})"],
        )
        cur_job = get_job(job_id) or {}
        ft = int(cur_job.get("frames_total") or payload.get("frames_processed") or payload.get("frames_total") or payload.get("frame_count") or 1)
        fp = int(cur_job.get("frames_processed") or payload.get("frames_processed") or payload.get("frame_count") or ft)
        _update_job_fields(
            job_id,
            status="PARTIAL_FAILURE" if is_partial else "SUCCEEDED",
            stage="Completed with partial branch failure" if is_partial else "Complete",
            error_message=reg_note if is_partial else None,
            progress_pct=100.0,
            frames_processed=max(fp, int(cur_job.get("frames_processed") or 0)),
            frames_accepted=max(int(cur_job.get("frames_accepted") or 0), fp - int(cur_job.get("frames_rejected") or 0)),
            frames_total=max(ft, fp),
            elapsed_sec=round((time.perf_counter() - t0), 3),
            eta_sec=0.0,
            result_id=result_rec["result_id"],
            completed_utc=_utc_now(),
        )
    except Exception as exc:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        was_cancelled = _is_cancel_requested(job_id, cancel_event) or ("cancel" in str(exc).lower())
        final_status = "CANCELLED" if was_cancelled else "FAILED"
        final_stage = "Cancelled by operator" if was_cancelled else "Failed"
        _update_job_fields(
            job_id,
            status=final_status,
            stage=final_stage,
            error_message=str(exc),
            elapsed_sec=round(duration_ms / 1000.0, 2),
            eta_sec=None,
            completed_utc=_utc_now(),
        )
        append_history_entry(
            module=mod,
            operation=spec["display_name"],
            status="CANCELLED" if was_cancelled else "ERROR",
            session_id=spec["session_id"],
            evidence_id=spec["evidence_id"],
            duration_ms=duration_ms,
            parameters=spec["normalized_params"],
            logs=[f"Job {job_id} {final_status.lower()}: {exc}"],
        )
    finally:
        with _SCHED_LOCK:
            _LIVE_WORKERS.pop(job_id, None)
            _LIVE_CANCEL_EVENTS.pop(job_id, None)
            if _ACTIVE_MODULE_REFS.get(mod, 0) > 0:
                _ACTIVE_MODULE_REFS[mod] -= 1
            _SCHED_LOCK.notify_all()


def _scheduler_loop() -> None:
    while not _SCHED_STOP.is_set():
        try:
            with _SCHED_LOCK:
                if _SCHED_STOP.is_set():
                    return
                queued_jobs = list_jobs(status="QUEUED", limit=50)
                if not queued_jobs:
                    _SCHED_LOCK.wait(timeout=0.35)
                    continue

                # Process oldest queued job first (FIFO)
                queued_jobs.sort(key=lambda x: x["created_utc"])
                active_heavy = 0
                active_light = 0
                with _DB_LOCK:
                    with _get_conn() as conn:
                        rrows = conn.execute(
                            "SELECT concurrency_class FROM workbench_jobs WHERE status IN ('PREPARING','PROCESSING','FINALIZING')"
                        ).fetchall()
                        for rr in rrows:
                            if rr["concurrency_class"] == "heavy":
                                active_heavy += 1
                            else:
                                active_light += 1

                avail_mb = psutil.virtual_memory().available / (1024 ** 2)
                dispatched_any = False

                for qj in queued_jobs:
                    jid = qj["job_id"]
                    if jid in _LIVE_WORKERS:
                        continue
                    cclass = qj["concurrency_class"]

                    if avail_mb < _MIN_FREE_RAM_MB and (active_heavy > 0 or active_light > 0):
                        _update_job_fields(
                            jid,
                            queue_reason=f"Waiting for available RAM ({avail_mb:.0f} MB free; requires {_MIN_FREE_RAM_MB:.0f} MB while concurrent task runs)",
                        )
                        continue
                    elif avail_mb < _MIN_FREE_RAM_MB:
                        try:
                            safe_unload_models()
                        except Exception:
                            pass

                    if cclass == "heavy":
                        if active_heavy >= _MAX_HEAVY_CONCURRENT:
                            _update_job_fields(
                                jid,
                                queue_reason=f"Queued behind active heavy task ({active_heavy}/{_MAX_HEAVY_CONCURRENT} heavy slot in use)",
                            )
                            continue
                    else:
                        if active_light >= _MAX_LIGHT_CONCURRENT:
                            _update_job_fields(
                                jid,
                                queue_reason=f"Queued behind light inspection pool ({active_light}/{_MAX_LIGHT_CONCURRENT} slots in use)",
                            )
                            continue

                    # Fetch full spec to dispatch
                    with _DB_LOCK:
                        with _get_conn() as conn:
                            raw = conn.execute("SELECT spec_json FROM workbench_jobs WHERE job_id = ?", (jid,)).fetchone()
                    if raw is None:
                        continue
                    spec = json.loads(raw["spec_json"])
                    cancel_ev = threading.Event()
                    _LIVE_CANCEL_EVENTS[jid] = cancel_ev
                    mod = spec["module"]
                    _ACTIVE_MODULE_REFS[mod] = _ACTIVE_MODULE_REFS.get(mod, 0) + 1
                    worker = threading.Thread(
                        target=_worker_main,
                        args=(jid, spec, cancel_ev),
                        daemon=True,
                        name=f"wb_job_{jid}",
                    )
                    _LIVE_WORKERS[jid] = worker
                    _update_job_fields(jid, status="PREPARING", stage="Starting background worker", queue_reason="")
                    worker.start()
                    if cclass == "heavy":
                        active_heavy += 1
                    else:
                        active_light += 1
                    dispatched_any = True

                if not dispatched_any:
                    _SCHED_LOCK.wait(timeout=0.35)
        except Exception:
            time.sleep(0.5)


def ensure_job_manager_started() -> None:
    global _DISPATCH_STARTED, _SCHED_THREAD
    _init_jobs_db()
    with _SCHED_LOCK:
        if not _DISPATCH_STARTED:
            _SCHED_STOP.clear()
            recover_orphaned_jobs()
            t = threading.Thread(target=_scheduler_loop, daemon=True, name="wb_job_scheduler")
            t.start()
            _SCHED_THREAD = t
            _DISPATCH_STARTED = True


def shutdown_job_manager(timeout_s: float = 2.5) -> None:
    """Stop scheduler loop and wait briefly for active daemon threads before process exit."""
    global _DISPATCH_STARTED, _SCHED_THREAD
    _SCHED_STOP.set()
    with _SCHED_LOCK:
        for ev in list(_LIVE_CANCEL_EVENTS.values()):
            ev.set()
        workers = list(_LIVE_WORKERS.values())
        sched_t = _SCHED_THREAD
        _SCHED_THREAD = None
        _DISPATCH_STARTED = False
        _SCHED_LOCK.notify_all()
    deadline = time.monotonic() + max(0.2, float(timeout_s))
    for w in workers:
        rem = max(0.05, deadline - time.monotonic())
        if w.is_alive():
            w.join(timeout=min(0.5, rem))
    if sched_t is not None and sched_t.is_alive():
        sched_t.join(timeout=max(0.1, deadline - time.monotonic()))
    # Release native inference sessions/OpenVINO cores in deterministic Python order
    # before CRT DLL_PROCESS_DETACH begins during interpreter shutdown.
    try:
        from cctv_forensics.integrated.model_hub import unload_all_model_caches
        unload_all_model_caches()
    except Exception:
        pass


atexit.register(shutdown_job_manager)


# ---------------------------------------------------------------------------
# Public API for FastAPI Endpoints & Legacy Sync Bridges
# ---------------------------------------------------------------------------

def submit_job(
    session_id: str,
    evidence_id: str,
    operation: str,
    raw_params: Optional[Dict[str, Any]] = None,
    *,
    scope_mode: Optional[str] = None,
    input_artifact_id: Optional[str] = None,
    selected_track: Optional[str] = None,
    force_reprocess: bool = False,
) -> Dict[str, Any]:
    ensure_job_manager_started()
    spec = build_canonical_spec(
        session_id,
        evidence_id,
        operation,
        raw_params,
        scope_mode=scope_mode,
        input_artifact_id=input_artifact_id,
        selected_track=selected_track,
    )
    fp = spec["config_fingerprint"]

    # 1. Deduplicate concurrent identical requests cleanly
    existing_active = find_active_job_by_fingerprint(evidence_id, fp)
    if existing_active is not None:
        return {
            "submission_status": "ATTACHED_EXISTING_JOB",
            "reused": False,
            "deduplicated": True,
            "job": existing_active,
            "result": None,
            "spec": {k: v for k, v in spec.items() if k != "evidence"},
        }

    # 2. Check persistent verified result reuse unless explicit force_reprocess=True
    if not force_reprocess:
        ev_eval = evaluate_config(
            session_id,
            evidence_id,
            operation,
            raw_params,
            scope_mode=scope_mode,
            input_artifact_id=input_artifact_id,
            selected_track=selected_track,
            active_job_lookup=find_active_job_by_fingerprint,
        )
        if ev_eval["match_status"] == "ALREADY_PROCESSED":
            return {
                "submission_status": "ALREADY_PROCESSED",
                "reused": True,
                "deduplicated": False,
                "result": ev_eval["matching_result"],
                "job": None,
                "spec": ev_eval["spec"],
            }

    # 3. Enqueue fresh background job
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    now = _utc_now()
    spec_to_store = {k: v for k, v in spec.items() if k != "evidence"}

    with _DB_LOCK:
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT INTO workbench_jobs (
                    job_id, session_id, evidence_id, source_sha256,
                    input_artifact_id, input_sha256, input_path, input_label,
                    config_fingerprint, module, operation, display_name,
                    scope, scope_summary, frame_range_json, roi_json, selected_track,
                    model_id, model_weight_hash, runtime, version_tag, seed, determinism_mode,
                    normalized_params_json, spec_json,
                    status, stage, progress_pct,
                    frames_processed, frames_accepted, frames_rejected, frames_failed, frames_total,
                    elapsed_sec, fps, eta_sec, rss_mb,
                    concurrency_class, queue_reason, worker_mode,
                    result_id, error_message, cancel_requested,
                    created_utc, started_utc, completed_utc, updated_utc
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    job_id, session_id, evidence_id, spec["source_sha256"],
                    spec["input_artifact_id"], spec["input_sha256"], spec["input_path"], spec["input_label"],
                    fp, spec["module"], spec["operation"], spec["display_name"],
                    spec["scope"], spec["scope_summary"],
                    json.dumps(spec["frame_range"]),
                    json.dumps(spec["roi"]) if spec["roi"] else None,
                    spec["selected_track"],
                    spec["model_id"], spec["model_weight_hash"], spec["runtime"],
                    spec["version_tag"], spec["seed"], spec["determinism_mode"],
                    json.dumps(spec["normalized_params"]),
                    json.dumps(spec_to_store),
                    "QUEUED", "Queued in backend scheduler", 0.0,
                    0, 0, 0, 0, 0,
                    0.0, None, None, None,
                    spec["concurrency_class"], "", "backend_thread_pool",
                    None, None, 0,
                    now, None, None, now,
                ),
            )
            conn.commit()

    with _SCHED_LOCK:
        _SCHED_LOCK.notify_all()

    return {
        "submission_status": "QUEUED",
        "reused": False,
        "deduplicated": False,
        "job": get_job(job_id),
        "result": None,
        "spec": spec_to_store,
    }


def cancel_job(job_id: str) -> Dict[str, Any]:
    ensure_job_manager_started()
    job = get_job(job_id)
    if job is None:
        raise KeyError(f"Unknown job '{job_id}'")

    if job["status"] == "QUEUED":
        _update_job_fields(
            job_id,
            status="CANCELLED",
            stage="Cancelled while queued",
            queue_reason="",
            cancel_requested=1,
            error_message="Cancelled by operator before starting",
            completed_utc=_utc_now(),
        )
        return get_job(job_id)  # type: ignore[return-value]

    if job["status"] in ("PREPARING", "PROCESSING", "FINALIZING"):
        _update_job_fields(
            job_id,
            cancel_requested=1,
            stage="Cancellation requested — stopping cleanly",
        )
        ev = _LIVE_CANCEL_EVENTS.get(job_id)
        if ev is not None:
            ev.set()
        return get_job(job_id)  # type: ignore[return-value]

    return job


def retry_job(job_id: str) -> Dict[str, Any]:
    ensure_job_manager_started()
    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute("SELECT * FROM workbench_jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        raise KeyError(f"Unknown job '{job_id}'")
    spec = json.loads(row["spec_json"])
    return submit_job(
        spec["session_id"],
        spec["evidence_id"],
        spec["operation"],
        spec["normalized_params"],
        scope_mode=spec["scope"],
        input_artifact_id=spec.get("input_artifact_id"),
        selected_track=spec.get("selected_track"),
        force_reprocess=True,
    )


def record_sync_result(
    session_id: str,
    evidence_id: str,
    operation: str,
    raw_params: Dict[str, Any],
    payload: Dict[str, Any],
    duration_ms: float,
) -> Optional[Dict[str, Any]]:
    """Best-effort bridge so legacy synchronous API endpoints populate results_store too."""
    try:
        spec = build_canonical_spec(session_id, evidence_id, operation, raw_params)
        return register_result(spec=spec, payload=payload, job_id=None, duration_ms=duration_ms)
    except Exception:
        return None


def format_goal_job_status(job: Dict[str, Any], *, result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build structured frontend-ready goal job status with measured counts, coverage & failure/cancel metadata."""
    fr = job.get("frame_range") or {}
    payload = (result or {}).get("payload") or {}
    cov = payload.get("coverage") or {
        "requested_range": [fr.get("start_frame", 0), fr.get("end_frame")],
        "sample_stride": fr.get("sample_stride", 1),
        "decoded_frame_count": job.get("frames_processed", 0),
        "frames_total": job.get("frames_total", 0),
        "time_domain": "presentation_pts_relative",
    }
    st = job.get("status", "UNKNOWN")
    fail_or_cancel = None
    if st in ("CANCELLED", "FAILED", "INTERRUPTED", "PARTIAL_FAILURE"):
        fail_or_cancel = {
            "terminal_state": st,
            "reason": job.get("error_message") or job.get("stage"),
            "partial_result_preserved": bool(st == "PARTIAL_FAILURE" and job.get("result_id")),
            "partial_artifacts_note": (
                "One branch failed while the completed branch result was preserved as PARTIAL_FAILURE (never promoted to COMPLETED or reused as ALREADY_PROCESSED)."
                if st == "PARTIAL_FAILURE"
                else "No full completed result was promoted to COMPLETED; partial search files remain separate from final verified results."
            ),
        }
    goal_name = (
        "find_plates" if job.get("operation") == "m8_find_plates"
        else ("find_faces" if job.get("operation") == "m9_find_faces"
              else ("find_faces_and_plates" if job.get("operation") == "m8_m9_find_faces_and_plates" else job.get("operation")))
    )
    out_dict = {
        "job_id": job["job_id"],
        "session_id": job["session_id"],
        "evidence_id": job["evidence_id"],
        "goal": goal_name,
        "operation": job.get("operation"),
        "state": st,
        "stage": job.get("stage"),
        "progress_pct": job.get("progress_pct", 0.0),
        "progress_basis": "estimated_weighted",
        "overall_progress": job.get("progress_pct", 0.0),
        "overall_progress_basis": "estimated_weighted",
        # A frame counter may cover only one scan within a multi-stage goal;
        # it cannot truthfully describe progress through the current stage.
        "stage_progress": None,
        "stage_progress_basis": "indeterminate",
        "completed_units": int(job.get("frames_processed") or 0),
        "total_units": int(job.get("frames_total") or 0) or None,
        "unit": "frames",
        "counts": {
            "frames_processed": job.get("frames_processed", 0),
            "frames_accepted": job.get("frames_accepted", 0),
            "frames_rejected": job.get("frames_rejected", 0),
            "frames_failed": job.get("frames_failed", 0),
            "frames_total": job.get("frames_total", 0),
        },
        "coverage": cov,
        "elapsed_sec": job.get("elapsed_sec", 0.0),
        "eta_sec": job.get("eta_sec"),
        "stage_steps": payload.get("stage_steps") or job.get("stage_steps") or [],
        "rss_mb": job.get("rss_mb"),
        "config_fingerprint": job.get("config_fingerprint"),
        "result_id": job.get("result_id"),
        "failure_or_cancellation": fail_or_cancel,
        "result": result,
    }
    if job.get("operation") == "m8_m9_find_faces_and_plates" and payload:
        out_dict["combined_status"] = payload.get("combined_status")
        out_dict["branch_statuses"] = payload.get("branch_statuses")
        out_dict["shared_execution"] = payload.get("shared_execution")
    return out_dict


# Ensure database initialized and any stale jobs from prior crash recovered immediately on import
ensure_job_manager_started()
