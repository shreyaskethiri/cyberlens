"""FastAPI router mounting M10 Multi-Camera Vehicle Re-ID under /api/workbench/m10."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from forensic_workbench.adapters.m10_adapter import (
    collect_precomputed_m7_m8_for_case,
    get_workbench_m10_runner,
    get_workbench_m10_store,
    sync_workbench_session_to_m10,
)
from m10_standalone.clock.synchronizer import iso_to_epoch, resolve_frame_at_global_time
from m10_standalone.core.types import (
    CameraTopologyEdge,
    ClockOffsetConfig,
    M10PersonBookmark,
    M10Profile,
    ReviewDecision,
)
from m10_standalone.export.exporter import (
    export_candidate_contact_sheet_png,
    export_candidates_csv,
    export_case_json,
)
from m10_standalone.models.registry import BUILTIN_M10_MODELS
from m10_standalone.timeline.engine import build_cross_camera_timeline, build_route_hypotheses


router = APIRouter(prefix="/api/workbench/m10", tags=["M10 Multi-Camera Vehicle Re-ID"])


class WbCameraReq(BaseModel):
    name: str
    camera_id: Optional[str] = None
    location_label: str = ""
    zone: str = ""
    notes: str = ""


class WbClockReq(BaseModel):
    mode: str = "manual_offset"
    offset_seconds: float = 0.0
    drift_rate_ppm: float = 0.0
    drift_reference_epoch_s: Optional[float] = None
    uncertainty_seconds: float = 0.5
    notes: str = ""


class WbRecordingReq(BaseModel):
    camera_id: str
    file_path: str
    recording_start_iso: Optional[str] = None
    source_artifact_tier: str = "evidentiary"


class WbStartIsoReq(BaseModel):
    recording_start_iso: Optional[str] = None


class WbSyncAnchorReq(BaseModel):
    camera_id: str
    recording_id: str
    frame_index: int = 0
    recorded_time_s: Optional[float] = None
    reference_time_s: Optional[float] = None
    reference_time_iso: Optional[str] = None
    note: str = ""


class WbTopologyReq(BaseModel):
    edge_id: Optional[str] = None
    from_camera_id: str
    to_camera_id: str
    min_travel_seconds: float = 1.0
    max_travel_seconds: float = 120.0
    bidirectional: bool = True
    notes: str = ""


class WbRunM10Req(BaseModel):
    profile: M10Profile = "balanced"
    model_id: Optional[str] = None
    detector_id: str = "yolox_s"
    sample_stride: int = Field(default=2, ge=1, le=30)
    conf_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    force_recompute: bool = False
    reuse_workbench_m7_m8: bool = True
    background: bool = True


class WbReviewReq(BaseModel):
    status: ReviewDecision
    reviewer_id: str = "investigator"
    note: str = ""
    evidence_checked: List[str] = Field(default_factory=list)


class WbBookmarkReq(BaseModel):
    camera_id: str
    recording_id: str
    frame_index: int
    local_track_id: Optional[int] = None
    bbox_xyxy: Optional[List[float]] = None
    note: str = ""
    created_by: str = "investigator"


def _is_m10_model_available(spec: Any) -> bool:
    ov_bin = spec.ov_xml_path.with_suffix(".bin") if spec.ov_xml_filename else None
    ov_ok = bool(spec.ov_xml_filename and spec.ov_xml_path.is_file() and ov_bin is not None and ov_bin.is_file())
    return bool(spec.onnx_path.is_file() or ov_ok)


def _available_m10_models_summary() -> List[Dict[str, Any]]:
    return [
        {
            "model_id": mid,
            "display_name": spec.display_name,
            "installed": _is_m10_model_available(spec),
            "embedding_dim": spec.embedding_dim,
            "recommended_runtime": spec.recommended_runtime,
        }
        for mid, spec in BUILTIN_M10_MODELS.items()
    ]


@router.get("/capabilities")
def m10_capabilities() -> Dict[str, Any]:
    return {
        "module": "M10",
        "biometric_guardrails": {
            "vehicle_reid_only": True,
            "person_reid_implemented": False,
            "face_reid_implemented": False,
        },
        "models": {
            k: {
                "model_id": v.model_id,
                "display_name": v.display_name,
                "default_runtime": v.default_runtime,
                "embedding_dim": v.embedding_dim,
                "sha256": v.sha256,
                "installed": _is_m10_model_available(v),
            }
            for k, v in BUILTIN_M10_MODELS.items()
        },
    }


@router.post("/sessions/{session_id}/sync")
def m10_sync_session(session_id: str) -> Dict[str, Any]:
    try:
        return sync_workbench_session_to_m10(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/sessions/{session_id}/overview")
def m10_case_overview(session_id: str) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    if not store.get_case(session_id):
        try:
            sync_workbench_session_to_m10(session_id)
        except KeyError:
            store.get_or_create_case(session_id)
    return {
        "case": store.get_case(session_id).model_dump(),  # type: ignore[union-attr]
        "cameras": [c.model_dump() for c in store.list_cameras(session_id)],
        "recordings": [r.model_dump(exclude={"pts_timestamps_s"}) for r in store.list_recordings(session_id)],
        "topology_edges": [e.model_dump() for e in store.list_topology_edges(session_id)],
        "sync_anchors": [a.model_dump() for a in store.list_sync_anchors(session_id)],
        "tracks": [t.model_dump() for t in store.list_vehicle_tracks(session_id)],
        "candidates": [c.model_dump() for c in store.list_candidates(session_id)],
        "reviews": [r.model_dump() for r in store.list_review_history(session_id)],
        "person_bookmarks": [b.model_dump() for b in store.list_person_bookmarks(session_id)],
        "jobs": store.list_jobs(case_id=session_id),
        "available_models": _available_m10_models_summary(),
    }


@router.post("/sessions/{session_id}/cameras")
def m10_add_camera(session_id: str, req: WbCameraReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    store.get_or_create_case(session_id)
    cam = store.add_camera(
        case_id=session_id,
        name=req.name,
        camera_id=req.camera_id,
        location_label=req.location_label,
        zone=req.zone,
        notes=req.notes,
    )
    return {"camera": cam.model_dump()}


@router.delete("/sessions/{session_id}/cameras/{camera_id}")
def m10_remove_camera(session_id: str, camera_id: str) -> Dict[str, Any]:
    ok = get_workbench_m10_store().remove_camera(camera_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"removed": True, "camera_id": camera_id, "source_files_untouched": True}


@router.post("/cameras/{camera_id}/clock")
def m10_update_clock(camera_id: str, req: WbClockReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    runner = get_workbench_m10_runner()
    cfg = ClockOffsetConfig(
        mode=req.mode,  # type: ignore[arg-type]
        offset_seconds=req.offset_seconds,
        drift_rate_ppm=req.drift_rate_ppm,
        drift_reference_epoch_s=req.drift_reference_epoch_s,
        uncertainty_seconds=req.uncertainty_seconds,
        source="workbench_manual",
        notes=req.notes,
    )
    cam = store.update_camera_clock(camera_id, cfg)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    recorr = runner.recompute_sync_and_correlation(cam.case_id)
    return {"camera": cam.model_dump(), "recorrelation": recorr}


@router.post("/sessions/{session_id}/recordings")
def m10_add_recording(session_id: str, req: WbRecordingReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    try:
        rec = store.add_recording(
            case_id=session_id,
            camera_id=req.camera_id,
            file_path=req.file_path,
            recording_start_iso=req.recording_start_iso,
            source_artifact_tier=req.source_artifact_tier,
        )
        return {"recording": rec.model_dump(exclude={"pts_timestamps_s"})}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/recordings/{recording_id}/start_time")
def m10_set_recording_start(recording_id: str, req: WbStartIsoReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    runner = get_workbench_m10_runner()
    rec = store.update_recording_start_time(recording_id, req.recording_start_iso)
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found")
    recorr = runner.recompute_sync_and_correlation(rec.case_id)
    return {"recording": rec.model_dump(exclude={"pts_timestamps_s"}), "recorrelation": recorr}


@router.post("/sessions/{session_id}/sync_anchors")
def m10_add_anchor(session_id: str, req: WbSyncAnchorReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    runner = get_workbench_m10_runner()
    rec = store.get_recording(req.recording_id)
    if not rec or rec.case_id != session_id:
        raise HTTPException(status_code=404, detail="Recording not found")
    from m10_standalone.clock.synchronizer import recording_local_time_for_frame

    rel_s = recording_local_time_for_frame(rec, req.frame_index)
    rec_t = (
        req.recorded_time_s
        if req.recorded_time_s is not None
        else ((rec.recording_start_epoch_s + rel_s) if rec.recording_start_epoch_s is not None else rel_s)
    )
    ref_t = req.reference_time_s if req.reference_time_s is not None else iso_to_epoch(req.reference_time_iso)
    if ref_t is None:
        raise HTTPException(status_code=400, detail="reference_time_s or reference_time_iso required")
    out = store.add_sync_anchor(
        case_id=session_id,
        camera_id=req.camera_id,
        recording_id=req.recording_id,
        frame_index=req.frame_index,
        recorded_time_s=rec_t,
        reference_time_s=ref_t,
        note=req.note,
        recompute_clock=True,
    )
    out["recorrelation"] = runner.recompute_sync_and_correlation(session_id)
    return out


@router.get("/recordings/{recording_id}/frame_at_time")
def m10_frame_at_time(
    recording_id: str,
    global_time_s: float = Query(...),
    as_jpeg: bool = Query(default=False),
) -> Any:
    store = get_workbench_m10_store()
    rec = store.get_recording(recording_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recording not found")
    cam = store.get_camera(rec.camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    resolved = resolve_frame_at_global_time(rec, cam.clock_config, global_time_s)
    if not as_jpeg:
        return resolved
    if resolved["status"] != "OK" or resolved["frame_index"] is None:
        return Response(status_code=204, headers={"X-M10-Sync-Status": resolved["status"]})
    cap = cv2.VideoCapture(rec.file_path)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Unable to open video")
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(resolved["frame_index"]))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=404, detail="Frame unavailable")
    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="Encode error")
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={
            "X-M10-Sync-Status": "OK",
            "X-M10-Frame-Index": str(resolved["frame_index"]),
        },
    )


@router.post("/sessions/{session_id}/topology")
def m10_upsert_topology(session_id: str, req: WbTopologyReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    runner = get_workbench_m10_runner()
    edge = CameraTopologyEdge(
        edge_id=req.edge_id or f"edge_{uuid.uuid4().hex[:8]}",
        case_id=session_id,
        from_camera_id=req.from_camera_id,
        to_camera_id=req.to_camera_id,
        min_travel_seconds=req.min_travel_seconds,
        max_travel_seconds=req.max_travel_seconds,
        bidirectional=req.bidirectional,
        notes=req.notes,
    )
    store.upsert_topology_edge(edge)
    recorr = runner.recompute_sync_and_correlation(session_id)
    return {"edge": edge.model_dump(), "recorrelation": recorr}


@router.post("/sessions/{session_id}/run")
def m10_run_correlation(session_id: str, req: WbRunM10Req) -> Dict[str, Any]:
    from m10_standalone.models.registry import get_m10_model_spec
    from m10_standalone.retrieval.correlator import profile_parameters

    runner = get_workbench_m10_runner()
    chosen_model_id = req.model_id or profile_parameters(req.profile)["default_model_id"]
    try:
        spec = get_m10_model_spec(chosen_model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not _is_m10_model_available(spec):
        raise HTTPException(
            status_code=400,
            detail=(
                f"M10 model '{chosen_model_id}' ({spec.display_name}) weights are not installed offline. "
                "Select the installed Category A model 'osnet_ain_x1_0_vehicle_reid' (Fast / Balanced profile) "
                "or run 03_SETUP_MODELS.bat --download-optional."
            ),
        )

    pre_m7, pre_m8 = ({}, {})
    if req.reuse_workbench_m7_m8:
        pre_m7, pre_m8 = collect_precomputed_m7_m8_for_case(session_id)

    if req.background:
        job = runner.submit_background_job(
            case_id=session_id,
            profile=req.profile,
            model_id=req.model_id,
            detector_id=req.detector_id,
            sample_stride=req.sample_stride,
            conf_threshold=req.conf_threshold,
            force_recompute=req.force_recompute,
            precomputed_m7_by_recording=pre_m7 or None,
            precomputed_m8_by_recording=pre_m8 or None,
        )
        return {"job": job}

    summary = runner.run_full_pipeline(
        case_id=session_id,
        profile=req.profile,
        model_id=req.model_id,
        detector_id=req.detector_id,
        sample_stride=req.sample_stride,
        conf_threshold=req.conf_threshold,
        force_recompute=req.force_recompute,
        precomputed_m7_by_recording=pre_m7 or None,
        precomputed_m8_by_recording=pre_m8 or None,
    )
    return {"summary": summary}


@router.get("/jobs/{job_id}")
def m10_get_job(job_id: str) -> Dict[str, Any]:
    j = get_workbench_m10_store().get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": j}


@router.post("/jobs/{job_id}/cancel")
def m10_cancel_job(job_id: str) -> Dict[str, Any]:
    j = get_workbench_m10_store().request_job_cancel(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": j}


@router.get("/crop")
def m10_serve_crop(path: str = Query(...)) -> Any:
    target = Path(path).resolve()
    ws_root = get_workbench_m10_runner().crop_cache_dir.resolve()
    if not str(target).startswith(str(ws_root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Crop not found")
    return FileResponse(str(target), media_type="image/png")


@router.post("/sessions/{session_id}/candidates/{candidate_id}/review")
def m10_submit_review(session_id: str, candidate_id: str, req: WbReviewReq) -> Dict[str, Any]:
    try:
        updated = get_workbench_m10_store().submit_review(
            case_id=session_id,
            candidate_id=candidate_id,
            status=req.status,
            reviewer_id=req.reviewer_id,
            note=req.note,
            evidence_checked=req.evidence_checked,
        )
        return {"candidate": updated.model_dump()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/sessions/{session_id}/timeline")
def m10_timeline(
    session_id: str,
    camera_id: Optional[str] = None,
    query_track_uid: Optional[str] = None,
) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    return build_cross_camera_timeline(
        case_id=session_id,
        cameras=store.list_cameras(session_id),
        tracks=store.list_vehicle_tracks(session_id),
        candidates=store.list_candidates(session_id),
        anchors=store.list_sync_anchors(session_id),
        person_bookmarks=store.list_person_bookmarks(session_id),
        camera_filter=camera_id,
        query_track_uid=query_track_uid,
    )


@router.get("/sessions/{session_id}/route")
def m10_route(
    session_id: str,
    query_track_uid: str = Query(...),
    mode: str = Query(default="all_candidates"),
) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    return build_route_hypotheses(
        case_id=session_id,
        query_track_uid=query_track_uid,
        tracks=store.list_vehicle_tracks(session_id),
        candidates=store.list_candidates(session_id),
        topology_edges=store.list_topology_edges(session_id),
        mode=mode,
    )


@router.post("/sessions/{session_id}/person_bookmarks")
def m10_add_person_bookmark(session_id: str, req: WbBookmarkReq) -> Dict[str, Any]:
    store = get_workbench_m10_store()
    rec = store.get_recording(req.recording_id)
    cam = store.get_camera(req.camera_id)
    gs = None
    giso = None
    if rec and cam:
        from m10_standalone.clock.synchronizer import track_global_window

        twin = track_global_window(rec, cam.clock_config, req.frame_index, req.frame_index)
        gs = twin["global_start_s"]
        giso = twin["global_start_iso"]
    bm = M10PersonBookmark(
        bookmark_id=f"pbm_{uuid.uuid4().hex[:10]}",
        case_id=session_id,
        camera_id=req.camera_id,
        recording_id=req.recording_id,
        frame_index=req.frame_index,
        local_track_id=req.local_track_id,
        global_time_s=gs,
        global_time_iso=giso,
        bbox_xyxy=req.bbox_xyxy,
        note=req.note,
        created_by=req.created_by,
    )
    store.add_person_bookmark(bm)
    return {"bookmark": bm.model_dump()}


@router.get("/sessions/{session_id}/export/{fmt}")
def m10_export(session_id: str, fmt: str, candidate_id: Optional[str] = None) -> Any:
    store = get_workbench_m10_store()
    runner = get_workbench_m10_runner()
    case = store.get_case(session_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    cameras = store.list_cameras(session_id)
    tracks = store.list_vehicle_tracks(session_id)
    t_map = {t.global_track_uid: t for t in tracks}
    cands = store.list_candidates(session_id)
    out_dir = runner.export_dir / session_id
    fmt_l = fmt.lower()
    if fmt_l == "json":
        tl = build_cross_camera_timeline(session_id, cameras, tracks, cands, store.list_sync_anchors(session_id), store.list_person_bookmarks(session_id))
        p = export_case_json(out_dir / f"{session_id}_m10.json", case, cameras, tracks, cands, store.list_review_history(session_id), store.list_person_bookmarks(session_id), store.list_topology_edges(session_id), tl)
        return FileResponse(str(p), filename=p.name, media_type="application/json")
    if fmt_l == "csv":
        p = export_candidates_csv(out_dir / f"{session_id}_m10_candidates.csv", cands, t_map)
        return FileResponse(str(p), filename=p.name, media_type="text/csv")
    if fmt_l == "png":
        cand = store.get_candidate(candidate_id) if candidate_id else (cands[0] if cands else None)
        if not cand:
            raise HTTPException(status_code=404, detail="No candidate available")
        p = export_candidate_contact_sheet_png(out_dir / f"{cand.candidate_id}.png", cand, t_map[cand.query_global_track_uid], t_map[cand.target_global_track_uid])
        return FileResponse(str(p), filename=p.name, media_type="image/png")
    raise HTTPException(status_code=400, detail="Unsupported format")
