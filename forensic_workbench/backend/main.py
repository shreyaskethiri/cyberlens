"""Local FastAPI server for PS-09 Forensic Workbench (bound strictly to 127.0.0.1)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

# Preload PyTorch before PyAV/FFmpeg adapters so Windows CRT unloads torch after av cleanly
import torch  # noqa: F401,E402
import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from forensic_workbench.adapters.capabilities import (
    get_m4_roadmap_and_artifacts,
    get_module_dashboard_overview,
)
from forensic_workbench.adapters.m0_adapter import collect_m0_environment
from forensic_workbench.adapters.m1_adapter import run_m1_inspection
from forensic_workbench.adapters.full_video_adapter import (
    start_full_video_job, get_full_video_job, cancel_full_video_job,
    list_full_video_jobs, inspect_full_video_frame,
)
from forensic_workbench.adapters.m2_adapter import (
    generate_and_verify_disposable_bundle,
    verify_existing_bundle,
)
from forensic_workbench.adapters.m3_adapter import (
    execute_m3_pipeline,
    execute_m3_single_operation,
    list_m3_operations,
)
from forensic_workbench.adapters.m4_adapter import (
    get_p3_songdo_artifacts,
    run_p1_reference_demo,
    run_p2_registration_demo,
    run_p4_reliability_demo,
    run_p5_temporal_demo,
    run_p6_stabilization_demo,
    run_p7_interlace_demo,
)
from forensic_workbench.adapters.m5_m9_adapter import (
    get_m5_m9_capabilities,
    get_workbench_model_hub,
    run_integrated_workbench_workflow,
    run_m5_analyze_evidence,
    run_m5_preview_evidence,
    run_m5_video_evidence,
    run_m6_preview_evidence,
    run_m6_video_evidence,
    run_m7_analysis_evidence,
    run_m8_alpr_evidence,
    run_m9_face_evidence,
    unload_workbench_models,
)
from forensic_workbench.adapters.media_proxy import (
    artifact_url,
    compute_pixel_diff,
    ensure_viewing_proxy,
    extract_single_frame_png,
    generate_synthetic_workbench_clip,
    inspect_media_readonly,
    sha256_file,
    url_to_workspace_path,
)
from forensic_workbench.adapters.reports_adapter import (
    list_verification_reports,
    read_report_content,
    verify_protected_preservation,
)
from forensic_workbench.adapters.case_summary_adapter import (
    build_consolidated_case_summary,
    write_and_register_case_summary,
)
from forensic_workbench.backend.config import (
    ARTIFACTS_DIR,
    FRONTEND_DIST_DIR,
    PROJECT_ROOT,
    SUGGESTED_SPECIMEN_DIRS,
    WORKSPACE_DIR,
)
from forensic_workbench.backend.m10_routes import router as m10_router
from forensic_workbench.backend.models import (
    CreateSessionRequest,
    ExportSnapshotRequest,
    FrameAnnotationRequest,
    GenerateSyntheticVideoRequest,
    ImportVideoRequest,
    M1AnalyzeRequest,
    M2VerifyBundleRequest,
    M3ExecuteRequest,
    M3PipelineRequest,
    M4P1TransformRequest,
    M4P2RegistrationRequest,
    M4P4ReliabilityRequest,
    M4P5TemporalRequest,
    M4P6StabilizeRequest,
    M4P7InterlaceRequest,
    FullVideoEnhancementRequest,
    IntegratedWorkflowWorkbenchRequest,
    M5AnalyzeRequest,
    M5PreviewRequest,
    M5ProcessVideoRequest,
    M6PreviewRequest,
    M6ProcessVideoRequest,
    M7AnalyzeRequest,
    M8AlprRequest,
    M9FaceRestoreRequest,
    PixelDiffRequest,
    PreprocessPreviewRequest,
    SubmitWorkbenchJobRequest,
    EvaluateConfigRequest,
    GoalSubmitRequest,
    UnloadModelsWorkbenchRequest,
)
from forensic_workbench.backend.job_manager import (
    cancel_job,
    ensure_job_manager_started,
    find_active_job_by_fingerprint,
    format_goal_job_status,
    get_active_module_refs,
    get_job,
    list_jobs,
    record_sync_result,
    recover_orphaned_jobs,
    retry_job,
    safe_unload_models,
    shutdown_job_manager,
    submit_job,
)
from forensic_workbench.backend.results_store import (
    OPERATION_META,
    build_lineage_graph,
    evaluate_config,
    extract_result_frame_png,
    get_evidence_status_summary,
    get_result,
    list_results,
    verify_result_artifacts,
)
from forensic_workbench.backend.state import (
    add_annotation,
    add_evidence_to_session,
    append_history_entry,
    create_session,
    delete_annotation,
    get_context,
    get_evidence,
    list_annotations,
    load_state,
    save_state,
    select_active_evidence,
    update_context,
)

@asynccontextmanager
async def _workbench_lifespan(_app: FastAPI):
    ensure_job_manager_started()
    recover_orphaned_jobs()
    try:
        yield
    finally:
        shutdown_job_manager(timeout_s=2.5)


app = FastAPI(
    title="PS-09 Forensic Workbench API",
    description="Isolated visualization and execution layer over PS-09 M0-M4 modules.",
    version="1.0.0",
    lifespan=_workbench_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8765",
        "http://127.0.0.1:8765",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.get("/api/workbench/health")
def workbench_health():
    ensure_job_manager_started()
    vm = psutil.virtual_memory()
    return {
        "status": "HEALTHY",
        "service": "PS-09 Forensic Workbench",
        "disclaimer": "LOCAL PROTOTYPE - NOT FORENSICALLY CERTIFIED",
        "workspace_dir": str(WORKSPACE_DIR),
        "ram_available_mb": round(vm.available / (1024 ** 2), 1),
        "ram_total_mb": round(vm.total / (1024 ** 2), 1),
        "active_module_refs": get_active_module_refs(),
    }


@app.get("/api/workbench/overview")
def workbench_overview():
    return get_module_dashboard_overview()


@app.get("/api/workbench/state")
def get_workbench_state():
    return load_state()


@app.post("/api/workbench/preferences")
def update_preferences(prefs: Dict[str, Any]):
    state = load_state()
    state["preferences"].update(prefs)
    save_state(state)
    return {"preferences": state["preferences"]}


@app.post("/api/workbench/sessions")
def create_demo_session(req: CreateSessionRequest):
    return create_session(req.session_name, req.case_label, req.notes or "")


@app.get("/api/workbench/specimens")
def list_available_specimens():
    """Browse read-only authorized specimen directories & Downloads paths when accessible."""
    catalog: List[Dict[str, Any]] = []
    exts = {".mp4", ".avi", ".mkv", ".dav", ".h264", ".h265", ".264", ".265", ".hevc", ".ts", ".dxa", ".vgz", ".vvf", ".ajp", ".bin", ".mpg", ".mov", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    for entry in SUGGESTED_SPECIMEN_DIRS:
        p = Path(entry["path"])
        files: List[Dict[str, Any]] = []
        accessible = False
        error_msg = None
        try:
            if p.exists() and p.is_dir():
                accessible = True
                for f in sorted(p.rglob("*")):
                    if f.is_file() and (f.suffix.lower() in exts or "dynacolor" in f.name.lower()):
                        files.append({
                            "name": f.name,
                            "path": str(f),
                            "size_bytes": f.stat().st_size,
                        })
                    if len(files) >= 50:
                        break
        except Exception as exc:
            error_msg = str(exc)
        catalog.append({
            **entry,
            "accessible": accessible,
            "error": error_msg,
            "files": files,
        })
    return {"catalog": catalog}


@app.post("/api/workbench/evidence/import")
def import_evidence(req: ImportVideoRequest):
    t0 = time.perf_counter()
    raw_in = req.file_path.strip()
    if raw_in.startswith("& "):
        raw_in = raw_in[2:].strip()
    cleaned = os.path.expandvars(raw_in.strip('"').strip("'").strip())
    p = Path(cleaned)
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Video file not found: {cleaned}")
    meta = inspect_media_readonly(p)
    proxy = ensure_viewing_proxy(p, meta["sha256"])

    # Determine honest default provenance classification
    lower_str = str(p).lower()
    prov = req.provenance_label
    if not prov:
        if "fixtures" in lower_str or "synthetic" in lower_str:
            prov = "SYNTHETIC_FIXTURE"
        elif "_h264.avi" in lower_str or "converted" in lower_str:
            prov = "CONVERTED_SPECIMEN"
        elif "vendor_samples" in lower_str:
            prov = "AUTHORIZED_RESEARCH_SAMPLE"
        else:
            prov = "IMPORTED_LOCAL_UNCERTIFIED"

    ev_record = {
        "evidence_id": f"WB-EV-{uuid.uuid4().hex[:8].upper()}",
        **meta,
        "provenance_classification": prov,
        "verification_status": "UNVERIFIED_IMPORT",
        "proxy": proxy,
        "notes": req.notes or "",
    }
    saved = add_evidence_to_session(req.session_id, ev_record)
    append_history_entry(
        module="Explorer",
        operation="Import Video Reference (Read-Only)",
        status="SUCCESS",
        session_id=req.session_id,
        evidence_id=saved["evidence_id"],
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        inputs={"source_path": saved["source_path"]},
        outputs={"sha256": saved["sha256"], "codec": saved.get("video_codec"), "proxy_label": proxy.get("label")},
        logs=[f"Imported {saved['filename']} read-only; SHA-256={saved['sha256']}"],
    )
    return saved


@app.post("/api/workbench/evidence/upload")
def upload_evidence(session_id: str = Form(...), file: UploadFile = File(...)):
    t0 = time.perf_counter()
    uploads_dir = WORKSPACE_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "uploaded_video.mp4").name.replace("..", "_")
    dest = uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    try:
        with dest.open("wb") as out_fp:
            shutil.copyfileobj(file.file, out_fp)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed saving uploaded file: {exc}")

    if not dest.is_file() or dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    meta = inspect_media_readonly(dest)
    proxy = ensure_viewing_proxy(dest, meta["sha256"])
    ev_record = {
        "evidence_id": f"WB-EV-{uuid.uuid4().hex[:8].upper()}",
        **meta,
        "provenance_classification": "UPLOADED_LOCAL_COPY",
        "verification_status": "UNVERIFIED_IMPORT",
        "proxy": proxy,
        "notes": f"Uploaded via browser picker ({safe_name}) into isolated workspace/uploads/",
    }
    saved = add_evidence_to_session(session_id, ev_record)
    append_history_entry(
        module="Explorer",
        operation="Upload Local Video File",
        status="SUCCESS",
        session_id=session_id,
        evidence_id=saved["evidence_id"],
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        inputs={"filename": safe_name},
        outputs={"sha256": saved["sha256"], "codec": saved.get("video_codec"), "proxy_label": proxy.get("label")},
        logs=[f"Uploaded {safe_name} cleanly; SHA-256={saved['sha256']}"],
    )
    return saved


@app.post("/api/workbench/evidence/generate-synthetic")
def generate_demo_evidence(req: GenerateSyntheticVideoRequest):
    t0 = time.perf_counter()
    out_path = generate_synthetic_workbench_clip(req.scenario, req.num_frames, req.fps)
    meta = inspect_media_readonly(out_path)
    proxy = ensure_viewing_proxy(out_path, meta["sha256"])
    ev_record = {
        "evidence_id": f"WB-EV-{uuid.uuid4().hex[:8].upper()}",
        **meta,
        "provenance_classification": "WORKBENCH_SYNTHETIC_DEMO",
        "verification_status": "SYNTHETIC_ILLUSTRATION_NOT_EVIDENCE",
        "proxy": proxy,
        "notes": f"Generated synthetic scenario={req.scenario} inside workspace/synthetic/",
    }
    saved = add_evidence_to_session(req.session_id, ev_record)
    append_history_entry(
        module="Explorer",
        operation=f"Generate Synthetic Clip ({req.scenario})",
        status="SUCCESS",
        session_id=req.session_id,
        evidence_id=saved["evidence_id"],
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        outputs={"sha256": saved["sha256"], "path": saved["source_path"]},
        logs=[f"Created synthetic workbench video {saved['filename']} ({req.num_frames} frames)"],
    )
    return saved


@app.post("/api/workbench/sessions/{session_id}/select/{evidence_id}")
def select_evidence(session_id: str, evidence_id: str):
    try:
        return select_active_evidence(session_id, evidence_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/workbench/evidence/{session_id}/{evidence_id}/frame/{frame_index}")
def get_frame_png(session_id: str, evidence_id: str, frame_index: int):
    try:
        ev = get_evidence(session_id, evidence_id)
        return extract_single_frame_png(Path(ev["source_path"]), ev["sha256"], frame_index)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/tools/pixel-diff")
def pixel_diff_endpoint(req: PixelDiffRequest):
    try:
        return compute_pixel_diff(req.image_a_url, req.image_b_url, req.amplify)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/tools/export-snapshot")
def export_snapshot_endpoint(req: ExportSnapshotRequest):
    try:
        src = url_to_workspace_path(req.source_image_url)
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in req.label)[:40] or "snapshot"
        out_name = f"DERIVED_SNAPSHOT_{safe_label}_{uuid.uuid4().hex[:8]}.png"
        dst = ARTIFACTS_DIR / out_name
        shutil.copy2(src, dst)
        info = {
            "filename": out_name,
            "path": str(dst),
            "url": artifact_url(dst),
            "sha256": sha256_file(dst),
            "label": "DERIVED_WORKBENCH_SNAPSHOT_NOT_ORIGINAL_EVIDENCE",
            "frame_index": req.frame_index,
        }
        append_history_entry(
            module="Viewer",
            operation="Export Labeled Snapshot",
            status="SUCCESS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            artifacts=[info],
            logs=[f"Saved derived snapshot {out_name}"],
        )
        return info
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workbench/annotations")
def list_annotations_endpoint(
    session_id: Optional[str] = Query(default=None),
    evidence_id: Optional[str] = Query(default=None),
):
    return {"annotations": list_annotations(session_id=session_id, evidence_id=evidence_id)}


@app.post("/api/workbench/annotations")
def create_annotation(req: FrameAnnotationRequest):
    return add_annotation(
        session_id=req.session_id,
        evidence_id=req.evidence_id,
        frame_index=req.frame_index,
        note=req.note,
        author=req.author,
    )


@app.delete("/api/workbench/annotations/{annotation_id}")
def delete_annotation_endpoint(annotation_id: str):
    if not delete_annotation(annotation_id):
        raise HTTPException(status_code=404, detail=f"Annotation '{annotation_id}' not found")
    return {"deleted": annotation_id}


@app.get("/api/workbench/sessions/{session_id}/summary")
def get_consolidated_session_summary(session_id: str):
    try:
        return build_consolidated_case_summary(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/workbench/sessions/{session_id}/export-summary")
def export_consolidated_session_summary(session_id: str, fmt: str = Query(default="json")):
    try:
        out = write_and_register_case_summary(session_id, fmt=fmt)
        append_history_entry(
            module="CaseReport",
            operation=f"Export Consolidated Case Summary ({fmt.upper()})",
            status="PASS",
            session_id=session_id,
            outputs={"filename": out["filename"], "sha256": out["sha256"], "official_bsa_sec_63_certificate": False},
            logs=[f"Exported non-Sec-63 technical case summary {out['filename']}"],
        )
        return FileResponse(str(out["path"]), filename=out["filename"], media_type=out["media_type"])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/files/{file_path:path}")
def serve_workspace_file(file_path: str):
    target = (WORKSPACE_DIR / file_path).resolve()
    root = WORKSPACE_DIR.resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Workspace file not found")
    mtype = "video/mp4" if target.suffix.lower() == ".mp4" else None
    return FileResponse(target, media_type=mtype)


@app.post("/api/workbench/m4/full-video/jobs")
def start_m4_full_video(req: FullVideoEnhancementRequest):
    try:
        evidence = get_evidence(req.session_id, req.evidence_id)
        return start_full_video_job(
            Path(evidence["source_path"]), evidence["sha256"],
            codec=req.playback_codec, clahe_gamma=req.clahe_gamma,
            infer_foreground=req.infer_foreground,
            allow_high_bit_depth_downconversion=req.allow_high_bit_depth_downconversion,
            osd_roi=req.osd_roi,
            subject_roi=req.subject_roi,
            lens_calibration=req.lens_calibration,
            rolling_shutter_calibration=req.rolling_shutter_calibration,
            interlace_mode=req.interlace_mode,
            interpolated_view_filter=req.interpolated_view_filter,
        )
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/m4/full-video/jobs")
def list_m4_full_video():
    return {"jobs": list_full_video_jobs()}


@app.get("/api/workbench/m4/full-video/jobs/{job_id}")
def read_m4_full_video(job_id: str):
    try:
        return get_full_video_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/workbench/m4/full-video/jobs/{job_id}/frames/{frame_index}")
def inspect_m4_full_video_frame(job_id: str, frame_index: int):
    try:
        row, _ = inspect_full_video_frame(job_id, frame_index)
        return {"frame": row, "mask_url":
                f"/api/workbench/m4/full-video/jobs/{job_id}/frames/{frame_index}/mask.png"}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/m4/full-video/jobs/{job_id}/frames/{frame_index}/mask.png")
def inspect_m4_full_video_mask(job_id: str, frame_index: int):
    try:
        _, png = inspect_full_video_frame(job_id, frame_index)
        return Response(content=png, media_type="image/png")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/workbench/m4/full-video/jobs/{job_id}/cancel")
def cancel_m4_full_video(job_id: str):
    try:
        return cancel_full_video_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ── M0 Foundation ────────────────────────────────────────────────────────────
@app.get("/api/workbench/m0/environment")
def m0_environment():
    return collect_m0_environment()


# ── M1 Evidence Ingestion ────────────────────────────────────────────────────
@app.post("/api/workbench/m1/analyze")
def m1_analyze(req: M1AnalyzeRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = run_m1_inspection(
            Path(ev["source_path"]),
            run_disposable_intake=req.run_disposable_intake,
            max_timeline_frames=req.max_timeline_frames,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id,
            req.evidence_id,
            "m1_format_check",
            {"run_disposable_intake": req.run_disposable_intake, "max_timeline_frames": req.max_timeline_frames},
            res,
            dur,
        )
        append_history_entry(
            module="M1",
            operation="Format Triage & Ingestion Analysis" + (" (+Disposable Intake)" if req.run_disposable_intake else ""),
            status="PASS" if res["accepted"] else "REJECTED",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            parameters={"run_disposable_intake": req.run_disposable_intake},
            inputs={"file": ev["filename"], "sha256": ev["sha256"]},
            outputs={"verdict": res["verdict"], "accepted": res["accepted"], "rejection_reason": res.get("rejection_reason")},
            warnings=res.get("warnings", []),
            logs=res.get("logs", []),
        )
        return res
    except Exception as exc:
        append_history_entry(
            module="M1",
            operation="Format Triage & Ingestion Analysis",
            status="ERROR",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            stderr=str(exc),
            exit_code=1,
        )
        raise HTTPException(status_code=400, detail=str(exc))


# ── M2 Integrity & Provenance ────────────────────────────────────────────────
@app.post("/api/workbench/m2/verify-bundle")
def m2_verify_bundle(req: M2VerifyBundleRequest):
    t0 = time.perf_counter()
    try:
        if req.bundle_path:
            res = verify_existing_bundle(req.bundle_path, req.raw_video_path, req.tsa_ca_file)
            op_name = "Verify Existing Custody Bundle"
            ev_id = req.evidence_id
        elif req.session_id and req.evidence_id:
            ev = get_evidence(req.session_id, req.evidence_id)
            res = generate_and_verify_disposable_bundle(Path(ev["source_path"]), case_id=req.session_id, evidence_id=req.evidence_id)
            op_name = "Create & Verify Disposable Dev Custody Bundle"
            ev_id = req.evidence_id
        else:
            raise ValueError("Provide either bundle_path or session_id + evidence_id")

        verdict = res["verifier_result"]["verdict"]
        dur = (time.perf_counter() - t0) * 1000.0
        if req.session_id and ev_id:
            record_sync_result(
                req.session_id,
                ev_id,
                "m2_custody_verify",
                {"bundle_path": req.bundle_path, "raw_video_path": req.raw_video_path, "tsa_ca_file": req.tsa_ca_file},
                res,
                dur,
            )
        append_history_entry(
            module="M2",
            operation=op_name,
            status=verdict,
            session_id=req.session_id,
            evidence_id=ev_id,
            duration_ms=dur,
            outputs={"verdict": verdict, "chain_root": res.get("chain_root"), "merkle_root": res.get("merkle_root")},
            warnings=[res["custody_disclaimer"]],
            logs=[f"M2 standalone_verifier verdict={verdict}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── M3 Enhancement Engine ────────────────────────────────────────────────────
@app.get("/api/workbench/m3/operations")
def m3_operations():
    return {"operations": list_m3_operations()}


@app.post("/api/workbench/m3/execute")
def m3_execute(req: M3ExecuteRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = execute_m3_single_operation(
            Path(ev["source_path"]),
            operation=req.operation,
            params=req.params,
            tier=req.tier,
            start_frame=req.start_frame,
            max_frames=req.max_frames,
            seed=req.seed,
        )
        append_history_entry(
            module="M3",
            operation=f"Execute {req.operation}",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            parameters={"operation": req.operation, "params": req.params, "tier": req.tier},
            outputs={"effective_tier": res["effective_tier"], "processed_pixel_sha256": res["processed_pixel_sha256"]},
            artifacts=[res["original_image"], res["processed_image"]],
            logs=[f"M3 {req.operation} ({res['determinism_class']}, {res['effective_tier']}) -> {res['frames_processed']} frames"],
        )
        return res
    except Exception as exc:
        append_history_entry(
            module="M3",
            operation=f"Execute {req.operation}",
            status="REJECTED",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            stderr=str(exc),
            exit_code=1,
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m3/pipeline")
def m3_pipeline(req: M3PipelineRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = execute_m3_pipeline(
            Path(ev["source_path"]),
            tier=req.tier,
            nodes_spec=[n.model_dump() for n in req.nodes],
            start_frame=req.start_frame,
            max_frames=req.max_frames,
            seed=req.seed,
        )
        append_history_entry(
            module="M3",
            operation=f"Pipeline ({len(req.nodes)} nodes)",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            outputs={"recipe_hash": res["recipe_hash"], "effective_tier": res["effective_tier"]},
            artifacts=[s["artifact"] for s in res["steps"]],
            logs=[f"Pipeline {res['recipe_id']} completed ({len(res['steps'])} nodes)"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── M4 Standalone Geometric Restoration ──────────────────────────────────────
@app.get("/api/workbench/m4/roadmap")
def m4_roadmap():
    return get_m4_roadmap_and_artifacts()


@app.post("/api/workbench/m4/p1/transform")
def m4_p1_transform(req: M4P1TransformRequest):
    t0 = time.perf_counter()
    try:
        vpath = None
        if not req.use_synthetic and req.session_id and req.evidence_id:
            ev = get_evidence(req.session_id, req.evidence_id)
            vpath = Path(ev["source_path"])
        res = run_p1_reference_demo(
            tx=req.tx,
            ty=req.ty,
            angle_deg=req.angle_deg,
            scale_x=req.scale_x,
            scale_y=req.scale_y,
            resize_factor=req.resize_factor,
            use_synthetic=req.use_synthetic,
            synthetic_seed=req.synthetic_seed,
            video_path=vpath,
            frame_index=req.frame_index,
        )
        append_history_entry(
            module="M4-P1",
            operation="Reference Geometry Transform Demo",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            parameters={"tx": req.tx, "ty": req.ty, "angle_deg": req.angle_deg, "scale_x": req.scale_x, "scale_y": req.scale_y},
            outputs={"round_trip_max_error_px": res["round_trip_max_error_px"], "replay_sha256": res["replay_result_sha256"]},
            artifacts=[res["rendered_combined"], res["validity_mask_image"]],
            logs=[f"P1 reference render valid_fraction={res['valid_fraction']} round_trip={res['round_trip_max_error_px']} px"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m4/p2/register")
def m4_p2_register(req: M4P2RegistrationRequest):
    t0 = time.perf_counter()
    try:
        vpath = None
        if not req.use_synthetic and req.session_id and req.evidence_id:
            ev = get_evidence(req.session_id, req.evidence_id)
            vpath = Path(ev["source_path"])
        res = run_p2_registration_demo(
            use_synthetic=req.use_synthetic,
            synthetic_seed=req.synthetic_seed,
            synthetic_kind=req.synthetic_kind,
            synthetic_noise=req.synthetic_noise,
            partial_overlap=req.partial_overlap,
            video_path=vpath,
            ref_frame_index=req.ref_frame_index,
            target_frame_index=req.target_frame_index,
            detector=req.detector,
            estimator=req.estimator,
            ratio_threshold=req.ratio_threshold,
            mutual_nearest=req.mutual_nearest,
            reproj_threshold_px=req.reproj_threshold_px,
        )
        append_history_entry(
            module="M4-P2",
            operation=f"Registration ({req.detector.upper()} / {req.estimator})",
            status=res["status"],
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            parameters={"detector": req.detector, "estimator": req.estimator},
            outputs={"inlier_count": res["inlier_count"], "match_count": res["match_count"], "rmse_px": res["rmse_inlier_residual_px"]},
            artifacts=[a for a in (res["matches_visualization"], res.get("aligned_image"), res.get("difference_image")) if a],
            warnings=[res["detector_policy_status"]],
            logs=[f"P2 {req.detector.upper()} -> {res['status']} ({res['inlier_count']}/{res['match_count']} inliers)"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workbench/m4/p3/songdo")
def m4_p3_songdo():
    return get_p3_songdo_artifacts()


@app.post("/api/workbench/m4/p4/evaluate")
def m4_p4_evaluate(req: M4P4ReliabilityRequest):
    t0 = time.perf_counter()
    try:
        vpath = None
        if not req.use_synthetic and req.session_id and req.evidence_id:
            ev = get_evidence(req.session_id, req.evidence_id)
            vpath = Path(ev["source_path"])
        res = run_p4_reliability_demo(
            use_synthetic=req.use_synthetic,
            synthetic_seed=req.synthetic_seed,
            synthetic_kind=req.synthetic_kind,
            video_path=vpath,
            ref_frame_index=req.ref_frame_index,
            target_frame_index=req.target_frame_index,
            detector=req.detector,
            force_wrong_estimate=req.force_wrong_estimate,
        )
        append_history_entry(
            module="M4-P4",
            operation="Reliability Classification",
            status=res["decision_status"],
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            outputs={"decision": res["decision_status"], "codes": res["codes"], "raw": res["raw_diagnostics"]},
            logs=[f"P4 -> {res['decision_status']} codes={res['codes']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m4/p5/temporal")
def m4_p5_temporal(req: M4P5TemporalRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = run_p5_temporal_demo(
            Path(ev["source_path"]),
            start_frame=req.start_frame,
            max_frames=req.max_frames,
            osd_roi=req.osd_roi,
            duplicate_tolerance=req.duplicate_tolerance,
            cut_mean_difference=req.cut_mean_difference,
            gap_factor=req.gap_factor,
            moving_threshold=req.moving_threshold,
        )
        append_history_entry(
            module="M4-P5",
            operation="Masks & Temporal Events",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            artifacts=[res["sample_mask_overlay"]],
            logs=[f"P5 analyzed {res['frames_analyzed']} frames; included={res['included_region_fraction']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m4/p6/stabilize")
def m4_p6_stabilize(req: M4P6StabilizeRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = run_p6_stabilization_demo(
            Path(ev["source_path"]),
            start_frame=req.start_frame,
            max_frames=req.max_frames,
            reference_index=req.reference_index,
            detector=req.detector,
        )
        append_history_entry(
            module="M4-P6",
            operation=f"Static Stabilization ({req.detector.upper()})",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            outputs={"accepted": res["accepted_count"], "rejected": res["rejected_count"], "total": res["frames_total"]},
            artifacts=[res["sample_original"], res["sample_stabilized"], res["sample_mask"]],
            logs=[f"P6 stabilized {res['accepted_count']}/{res['frames_total']} accepted frames ({res['rejected_count']} NO_WARP_EXCLUDE_FUSION)"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m4/p7/interlace")
def m4_p7_interlace(req: M4P7InterlaceRequest):
    t0 = time.perf_counter()
    try:
        ev = get_evidence(req.session_id, req.evidence_id)
        res = run_p7_interlace_demo(
            Path(ev["source_path"]),
            frame_index=req.frame_index,
            declared_order=req.declared_order,
        )
        append_history_entry(
            module="M4-P7",
            operation="Field Separation & Comb Score",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            outputs={"comb_score": res["comb_score"], "order_status": res["order_status"]},
            artifacts=[a for a in (res.get("top_field_image"), res.get("bottom_field_image")) if a],
            warnings=[res["chronology_warning"]],
            logs=[f"P7 frame {req.frame_index} comb_score={res['comb_score']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── Verification Reports & System Diagnostics ────────────────────────────────
@app.get("/api/workbench/reports")
def reports_list():
    return {"reports": list_verification_reports()}


@app.get("/api/workbench/reports/read")
def reports_read(path: str = Query(...)):
    try:
        return read_report_content(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/workbench/diagnostics/preservation")
def diagnostics_preservation():
    return verify_protected_preservation()


# ── Unified M5-M9 Modules, Model Hub & Workflows A-F ────────────────────────
@app.get("/api/workbench/m5_m9/capabilities")
def workbench_m5_m9_capabilities():
    return get_m5_m9_capabilities()


@app.get("/api/workbench/models")
def workbench_models_catalog(check_hash: bool = False):
    return get_workbench_model_hub(check_hash=check_hash)


@app.post("/api/workbench/models/unload")
def workbench_models_unload(req: UnloadModelsWorkbenchRequest):
    return safe_unload_models(target_module=req.target_module)


@app.post("/api/workbench/preprocess/preview")
def workbench_preprocess_preview(req: PreprocessPreviewRequest):
    from forensic_workbench.adapters.m5_m9_adapter import run_preprocess_preview_evidence
    from forensic_workbench.backend.results_store import resolve_input_source
    try:
        src_info = resolve_input_source(req.session_id, req.evidence_id, req.input_artifact_id)
        override = src_info["input_path"] if src_info.get("input_artifact_id") else None
        return run_preprocess_preview_evidence(
            req.session_id,
            req.evidence_id,
            frame_index=req.frame_index,
            mode=req.mode,
            steps=req.steps,
            allow_lead=req.allow_lead,
            watermark_lead=req.watermark_lead,
            apply_detail_cleanup=req.apply_detail_cleanup,
            source_path_override=override,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m5/analyze")
def workbench_m5_analyze(req: M5AnalyzeRequest):
    t0 = time.perf_counter()
    try:
        res = run_m5_analyze_evidence(req.session_id, req.evidence_id, allow_ai=req.allow_ai)
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(req.session_id, req.evidence_id, "m5_analyze", {"allow_ai": req.allow_ai}, res, dur)
        append_history_entry(
            module="M5",
            operation="Photometric Degradation Analysis",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"is_ir": res.get("summary", {}).get("is_ir_monochrome"), "reasons": res.get("recommendations", {}).get("reasons", [])},
            logs=["Analyzed footage degradation profile for M5 photometric restoration."],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m5/preview")
def workbench_m5_preview(req: M5PreviewRequest):
    t0 = time.perf_counter()
    try:
        res = run_m5_preview_evidence(
            req.session_id,
            req.evidence_id,
            frame_index=req.frame_index,
            steps=req.steps,
            allow_lead=req.allow_lead,
            watermark_lead=req.watermark_lead,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m5_preview",
            {"frame_index": req.frame_index, "steps": req.steps, "allow_lead": req.allow_lead, "watermark_lead": req.watermark_lead},
            res, dur,
        )
        append_history_entry(
            module="M5",
            operation="Photometric Frame Preview",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"tier": res["effective_tier"], "is_ir": res["is_ir_input"]},
            warnings=res.get("warnings", []),
            logs=[f"M5 preview frame {req.frame_index} tier={res['effective_tier']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m5/video")
def workbench_m5_video(req: M5ProcessVideoRequest):
    t0 = time.perf_counter()
    try:
        res = run_m5_video_evidence(
            req.session_id,
            req.evidence_id,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            steps=req.steps,
            allow_lead=req.allow_lead,
            watermark_lead=req.watermark_lead,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m5_video",
            {"start_frame": req.start_frame, "end_frame": req.end_frame, "steps": req.steps, "allow_lead": req.allow_lead, "watermark_lead": req.watermark_lead},
            res, dur,
        )
        append_history_entry(
            module="M5",
            operation="Full Video Photometric Restoration",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"frames": res["frames_processed"], "tier": res["effective_tier"], "video_url": res["video_url"]},
            warnings=res.get("warnings", []),
            logs=[f"M5 full video processed {res['frames_processed']} frames -> {res['video_url']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m6/preview")
def workbench_m6_preview(req: M6PreviewRequest):
    t0 = time.perf_counter()
    try:
        res = run_m6_preview_evidence(
            req.session_id,
            req.evidence_id,
            frame_index=req.frame_index,
            steps=req.steps,
            enable_multiframe=req.enable_multiframe,
            allow_lead=req.allow_lead,
            watermark_lead=req.watermark_lead,
        )
        append_history_entry(
            module="M6",
            operation="Detail Restoration Preview",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            outputs={"scale": res["scale_factor"], "tier": res["effective_tier"], "verdict": (res.get("consistency") or {}).get("verdict")},
            warnings=res.get("warnings", []),
            logs=[f"M6 preview frame {req.frame_index} scale={res['scale_factor']}x"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m6/video")
def workbench_m6_video(req: M6ProcessVideoRequest):
    t0 = time.perf_counter()
    try:
        res = run_m6_video_evidence(
            req.session_id,
            req.evidence_id,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            steps=req.steps,
            allow_lead=req.allow_lead,
            watermark_lead=req.watermark_lead,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m6_video",
            {"start_frame": req.start_frame, "end_frame": req.end_frame, "steps": req.steps, "allow_lead": req.allow_lead, "watermark_lead": req.watermark_lead},
            res, dur,
        )
        append_history_entry(
            module="M6",
            operation="Full Video Detail Restoration",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"frames": res["frames_processed"], "tier": res["effective_tier"], "video_url": res["video_url"]},
            warnings=res.get("warnings", []),
            logs=[f"M6 full video processed {res['frames_processed']} frames -> {res['video_url']}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m7/analyze")
def workbench_m7_analyze(req: M7AnalyzeRequest):
    t0 = time.perf_counter()
    try:
        res = run_m7_analysis_evidence(
            req.session_id,
            req.evidence_id,
            model_id=req.model_id,
            tracker_type=req.tracker_type,
            motion_method=req.motion_method,
            flow_method=req.flow_method,
            conf_threshold=req.conf_threshold,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            sample_stride=req.sample_stride,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m7_analyze",
            {
                "model_id": req.model_id, "tracker_type": req.tracker_type, "motion_method": req.motion_method,
                "flow_method": req.flow_method, "conf_threshold": req.conf_threshold,
                "start_frame": req.start_frame, "end_frame": req.end_frame, "sample_stride": req.sample_stride,
            },
            res, dur,
        )
        append_history_entry(
            module="M7",
            operation="Object Detection & Tracking",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"detections": res["detection_count"], "tracks": res["track_count"]},
            logs=[f"M7 detected {res['detection_count']} objects, {res['track_count']} tracks."],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m8/alpr")
def workbench_m8_alpr(req: M8AlprRequest):
    t0 = time.perf_counter()
    try:
        res = run_m8_alpr_evidence(
            req.session_id,
            req.evidence_id,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            sample_stride=req.sample_stride,
            restoration_mode=req.restoration_mode,
            ocr_engine=req.ocr_engine,
            manual_bbox_xyxy=req.manual_bbox_xyxy,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m8_alpr",
            {
                "start_frame": req.start_frame, "end_frame": req.end_frame, "sample_stride": req.sample_stride,
                "restoration_mode": req.restoration_mode, "ocr_engine": req.ocr_engine, "manual_bbox_xyxy": req.manual_bbox_xyxy,
            },
            res, dur,
        )
        append_history_entry(
            module="M8",
            operation="Automatic License Plate Recognition",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"observations": len(res.get("observations", []))},
            logs=[f"M8 ALPR produced {len(res.get('observations', []))} plate observations."],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/m9/restore")
def workbench_m9_restore(req: M9FaceRestoreRequest):
    t0 = time.perf_counter()
    try:
        res = run_m9_face_evidence(
            req.session_id,
            req.evidence_id,
            frame_index=req.frame_index,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            restoration_mode=req.restoration_mode,
            detector_id=req.detector_id,
            enable_gfpgan=req.enable_gfpgan,
            gfpgan_blend=req.gfpgan_blend,
            enable_codeformer=req.enable_codeformer,
            codeformer_fidelity=req.codeformer_fidelity,
            enable_multiframe=req.enable_multiframe,
            manual_bbox_xyxy=req.manual_bbox_xyxy,
        )
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(
            req.session_id, req.evidence_id, "m9_restore",
            {
                "frame_index": req.frame_index, "start_frame": req.start_frame, "end_frame": req.end_frame,
                "restoration_mode": req.restoration_mode, "detector_id": req.detector_id,
                "enable_gfpgan": req.enable_gfpgan, "gfpgan_blend": req.gfpgan_blend,
                "enable_codeformer": req.enable_codeformer, "codeformer_fidelity": req.codeformer_fidelity,
                "enable_multiframe": req.enable_multiframe, "manual_bbox_xyxy": req.manual_bbox_xyxy,
            },
            res, dur,
        )
        append_history_entry(
            module="M9",
            operation="Facial Region Restoration (No Biometrics)",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"observations": len(res.get("observations", [])), "biometric_identity_enabled": False},
            logs=[f"M9 facial region restoration finished ({len(res.get('observations', []))} regions, biometric=false)."],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workbench/workflows/run")
def workbench_workflows_run(req: IntegratedWorkflowWorkbenchRequest):
    t0 = time.perf_counter()
    try:
        from cctv_forensics.integrated.contracts import IntegratedWorkflowConfig, WorkflowId

        cfg_kwargs: Dict[str, Any] = {
            "workflow": WorkflowId(req.workflow),
            "start_frame": req.start_frame,
            "end_frame": req.end_frame,
            "sample_stride": req.sample_stride,
            "m4_detector": req.m4_detector,
            "m5_allow_lead": req.m5_allow_lead,
            "m6_allow_lead": req.m6_allow_lead,
            "m6_enable_multiframe": req.m6_enable_multiframe,
            "m7_model_id": req.m7_model_id,
            "m7_conf_threshold": req.m7_conf_threshold,
            "m8_restoration_mode": req.m8_restoration_mode,
            "m8_manual_roi_xyxy": req.m8_manual_roi_xyxy,
            "m9_restoration_mode": req.m9_restoration_mode,
            "m9_enable_gfpgan": req.m9_enable_gfpgan,
            "m9_enable_codeformer": req.m9_enable_codeformer,
            "m9_enable_multiframe": req.m9_enable_multiframe,
            "m9_manual_roi_xyxy": req.m9_manual_roi_xyxy,
            "export_formats": req.export_formats,
            "watermark_lead_outputs": req.watermark_lead_outputs,
            "unload_after_stage": req.unload_after_stage,
        }
        for fname in ("enable_m4", "enable_m5", "enable_m6", "enable_m7", "enable_m8", "enable_m9"):
            val = getattr(req, fname)
            if val is not None:
                cfg_kwargs[fname] = val

        cfg = IntegratedWorkflowConfig(**cfg_kwargs)
        res = run_integrated_workbench_workflow(req.session_id, req.evidence_id, cfg)
        dur = (time.perf_counter() - t0) * 1000.0
        record_sync_result(req.session_id, req.evidence_id, "workflow_run", req.model_dump(), res, dur)
        append_history_entry(
            module="M1-M9",
            operation=f"Workflow: {req.workflow}",
            status="PASS",
            session_id=req.session_id,
            evidence_id=req.evidence_id,
            duration_ms=dur,
            outputs={"stages": res["stages_executed"], "tier": res["effective_tier"], "rss_mb": res["peak_rss_mb"]},
            warnings=res.get("warnings", []),
            logs=[f"Executed {req.workflow} across stages {' -> '.join(res['stages_executed'])}"],
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── Unified Persistent Workbench Context, Results & Background Jobs ───────────
@app.get("/api/workbench/context")
def workbench_get_context():
    return get_context()


@app.post("/api/workbench/context")
def workbench_update_context(patch: Dict[str, Any]):
    return update_context(patch)


@app.get("/api/workbench/operations")
def workbench_operation_catalog():
    return {"operations": OPERATION_META}


@app.post("/api/workbench/results/check-config")
def workbench_check_config(req: EvaluateConfigRequest):
    try:
        return evaluate_config(
            req.session_id,
            req.evidence_id,
            req.operation,
            req.params,
            scope_mode=req.scope_mode,
            input_artifact_id=req.input_artifact_id,
            selected_track=req.selected_track,
            active_job_lookup=find_active_job_by_fingerprint,
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/results")
def workbench_list_results(
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    operation: Optional[str] = None,
    verify_disk: bool = True,
    limit: int = Query(default=200, ge=1, le=500),
):
    return {
        "results": list_results(
            session_id=session_id,
            evidence_id=evidence_id,
            operation=operation,
            verify_disk=verify_disk,
            limit=limit,
        )
    }


@app.get("/api/workbench/results/{result_id}")
def workbench_get_result(result_id: str, verify_disk: bool = True):
    res = get_result(result_id, verify_disk=verify_disk)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found")
    return res


@app.get("/api/workbench/results/{result_id}/verify")
def workbench_verify_result(result_id: str):
    res = get_result(result_id, verify_disk=False)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Result '{result_id}' not found")
    ok, reason = verify_result_artifacts(res)
    checked = get_result(result_id, verify_disk=True)
    return {
        "result_id": result_id,
        "valid": ok,
        "status": checked["status"] if checked else "UNKNOWN",
        "reason": reason,
        "result": checked,
    }


@app.get("/api/workbench/results/{result_id}/frame/{frame_index}")
def workbench_result_frame(result_id: str, frame_index: int):
    try:
        return extract_result_frame_png(result_id, frame_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/lineage/{session_id}/{evidence_id}")
def workbench_get_lineage(session_id: str, evidence_id: str):
    try:
        get_evidence(session_id, evidence_id)
        return build_lineage_graph(session_id, evidence_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/workbench/lineage/reprocess-branch")
def workbench_reprocess_branch(payload: Dict[str, Any]):
    session_id = str(payload.get("session_id") or "")
    evidence_id = str(payload.get("evidence_id") or "")
    outdated_result_id = str(payload.get("outdated_result_id") or "")
    new_input_artifact_id = payload.get("new_input_artifact_id")
    if not session_id or not evidence_id or not outdated_result_id:
        raise HTTPException(status_code=400, detail="session_id, evidence_id, and outdated_result_id are required")
    try:
        res = get_result(outdated_result_id, verify_disk=True)
        if res is None or res["session_id"] != session_id or res["evidence_id"] != evidence_id:
            raise KeyError(f"Result '{outdated_result_id}' not found for evidence")
        target_input = new_input_artifact_id
        if target_input is None:
            lineage = build_lineage_graph(session_id, evidence_id)
            node = next((n for n in lineage["nodes"] if n["node_id"] == outdated_result_id), None)
            if node and node.get("parent_artifact_id") and node["parent_artifact_id"] != "source_v0":
                parent_node = next((n for n in lineage["nodes"] if n["node_id"] == node["parent_artifact_id"]), None)
                if parent_node and parent_node.get("superseded_by_result_id"):
                    target_input = parent_node["superseded_by_result_id"]
                else:
                    target_input = lineage.get("active_input_artifact_id")
            else:
                target_input = lineage.get("active_input_artifact_id")
        sub = submit_job(
            session_id,
            evidence_id,
            res["operation"],
            res.get("normalized_params") or {},
            scope_mode=res.get("scope"),
            input_artifact_id=target_input,
            selected_track=res.get("selected_track"),
            force_reprocess=True,
        )
        return {
            "reprocessed_from": outdated_result_id,
            "new_input_artifact_id": target_input,
            "submission": sub,
        }
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/evidence/{session_id}/{evidence_id}/status-summary")
def workbench_evidence_status_summary(session_id: str, evidence_id: str):
    try:
        get_evidence(session_id, evidence_id)
        active = [
            j for j in list_jobs(session_id=session_id, evidence_id=evidence_id, limit=100)
            if j["status"] in ("QUEUED", "PREPARING", "PROCESSING", "FINALIZING")
        ]
        return get_evidence_status_summary(
            session_id,
            evidence_id,
            active_jobs_for_evidence=active,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/workbench/jobs/submit")
def workbench_submit_job(req: SubmitWorkbenchJobRequest):
    try:
        return submit_job(
            req.session_id,
            req.evidence_id,
            req.operation,
            req.params,
            scope_mode=req.scope_mode,
            input_artifact_id=req.input_artifact_id,
            selected_track=req.selected_track,
            force_reprocess=req.force_reprocess,
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/jobs")
def workbench_list_jobs(
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
):
    ensure_job_manager_started()
    jobs = list_jobs(session_id=session_id, evidence_id=evidence_id, status=status, limit=limit)
    vm = psutil.virtual_memory()
    return {
        "jobs": jobs,
        "summary": {
            "active": sum(1 for j in jobs if j["status"] in ("PREPARING", "PROCESSING", "FINALIZING")),
            "queued": sum(1 for j in jobs if j["status"] == "QUEUED"),
            "succeeded": sum(1 for j in jobs if j["status"] == "SUCCEEDED"),
            "failed": sum(1 for j in jobs if j["status"] == "FAILED"),
            "partial_failure": sum(1 for j in jobs if j["status"] == "PARTIAL_FAILURE"),
            "cancelled": sum(1 for j in jobs if j["status"] == "CANCELLED"),
            "interrupted": sum(1 for j in jobs if j["status"] == "INTERRUPTED"),
            "ram_available_mb": round(vm.available / (1024 ** 2), 1),
            "active_module_refs": get_active_module_refs(),
        },
    }


@app.get("/api/workbench/jobs/{job_id}")
def workbench_get_job(job_id: str, include_result: bool = True):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    if include_result and job.get("result_id"):
        return {**job, "result": get_result(job["result_id"], verify_disk=True)}
    return job


@app.post("/api/workbench/jobs/{job_id}/cancel")
def workbench_cancel_job(job_id: str):
    try:
        return cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/workbench/jobs/{job_id}/retry")
def workbench_retry_job(job_id: str):
    try:
        return retry_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


_GOAL_TO_OPERATION = {
    "unified_analysis": "unified_goal",
    "unified_goal": "unified_goal",
    "find_plates": "m8_find_plates",
    "m8_find_plates": "m8_find_plates",
    "find_faces": "m9_find_faces",
    "m9_find_faces": "m9_find_faces",
    "find_faces_and_plates": "m8_m9_find_faces_and_plates",
    "find_plates_and_faces": "m8_m9_find_faces_and_plates",
    "m8_m9_find_faces_and_plates": "m8_m9_find_faces_and_plates",
}


@app.post("/api/workbench/goals/submit")
def workbench_submit_goal(req: GoalSubmitRequest):
    op = _GOAL_TO_OPERATION.get(req.goal.strip().lower())
    if not op:
        raise HTTPException(status_code=400, detail=f"Unsupported goal '{req.goal}'. Expected 'unified_analysis', 'find_plates', 'find_faces', or 'find_faces_and_plates'.")
    merged_params = {
        **dict(req.settings or {}),
        "start_frame": req.start_frame,
        "end_frame": req.end_frame,
        "sample_stride": req.sample_stride,
        "roi_xyxy": req.roi_xyxy,
    }
    if op == "unified_goal":
        merged_params["objectives"] = req.objectives or ["objects_people", "plates"]
        merged_params["mode"] = req.mode
        if req.manual_steps is not None:
            merged_params["manual_steps"] = req.manual_steps
    try:
        sub = submit_job(
            req.session_id,
            req.evidence_id,
            op,
            merged_params,
            scope_mode=req.scope_mode,
            input_artifact_id=req.input_artifact_id,
            force_reprocess=req.force_reprocess,
        )
        canonical_goal = (
            "unified_analysis" if op == "unified_goal"
            else ("find_plates" if op == "m8_find_plates" else ("find_faces" if op == "m9_find_faces" else "find_faces_and_plates"))
        )
        return {
            "submission_status": sub["submission_status"],
            "goal": canonical_goal,
            "operation": op,
            "reused": sub["reused"],
            "deduplicated": sub["deduplicated"],
            "job_id": (sub.get("job") or {}).get("job_id") or ((sub.get("result") or {}).get("job_id")),
            "job": format_goal_job_status(sub["job"]) if sub.get("job") else None,
            "result": sub.get("result"),
            "config_fingerprint": (sub.get("spec") or {}).get("config_fingerprint"),
        }
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workbench/goals/jobs/{job_id}")
def workbench_get_goal_job(job_id: str, include_result: bool = True):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Goal job '{job_id}' not found")
    res = get_result(job["result_id"], verify_disk=True) if (include_result and job.get("result_id")) else None
    return format_goal_job_status(job, result=res)


@app.post("/api/workbench/goals/jobs/{job_id}/cancel")
def workbench_cancel_goal_job(job_id: str):
    try:
        job = cancel_job(job_id)
        return format_goal_job_status(job)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/workbench/goals/results/{result_id}")
def workbench_get_goal_result(result_id: str, verify_disk: bool = True):
    res = get_result(result_id, verify_disk=verify_disk)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Goal result '{result_id}' not found")
    return res


app.include_router(m10_router)

if FRONTEND_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="workbench_spa")
