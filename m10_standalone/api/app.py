"""Standalone FastAPI backend for M10 — Multi-Camera Vehicle Re-ID & Investigation Workbench."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
from m10_standalone.models.extractor import unload_all_m10_models
from m10_standalone.models.registry import BUILTIN_M10_MODELS
from m10_standalone.pipeline.runner import M10PipelineRunner
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.timeline.engine import build_cross_camera_timeline, build_route_hypotheses


# Request schemas
class CreateCaseReq(BaseModel):
    name: str
    description: str = ""
    reference_mode: str = "utc"
    case_id: Optional[str] = None


class CreateCameraReq(BaseModel):
    name: str
    camera_id: Optional[str] = None
    location_label: str = ""
    zone: str = ""
    notes: str = ""
    clock_config: Optional[ClockOffsetConfig] = None


class UpdateClockReq(BaseModel):
    mode: str = "manual_offset"
    offset_seconds: float = 0.0
    drift_rate_ppm: float = 0.0
    drift_reference_epoch_s: Optional[float] = None
    uncertainty_seconds: float = 0.5
    source: str = "manual"
    notes: str = ""


class AddRecordingReq(BaseModel):
    camera_id: str
    file_path: str
    recording_start_iso: Optional[str] = None
    source_artifact_tier: str = "evidentiary"
    recording_id: Optional[str] = None


class UpdateStartTimeReq(BaseModel):
    recording_start_iso: Optional[str] = None


class AddSyncAnchorReq(BaseModel):
    camera_id: str
    recording_id: str
    frame_index: int = 0
    recorded_time_s: Optional[float] = None
    reference_time_s: Optional[float] = None
    reference_time_iso: Optional[str] = None
    note: str = ""


class TopologyEdgeReq(BaseModel):
    edge_id: Optional[str] = None
    from_camera_id: str
    to_camera_id: str
    min_travel_seconds: float = 1.0
    max_travel_seconds: float = 120.0
    expected_travel_seconds: Optional[float] = None
    bidirectional: bool = True
    notes: str = ""


class RunPipelineReq(BaseModel):
    profile: M10Profile = "balanced"
    model_id: Optional[str] = None
    detector_id: str = "yolox_s"
    sample_stride: int = Field(default=2, ge=1, le=30)
    conf_threshold: float = Field(default=0.30, ge=0.05, le=0.95)
    force_recompute: bool = False
    background: bool = True


class ReviewSubmitReq(BaseModel):
    status: ReviewDecision
    reviewer_id: str = "investigator"
    note: str = ""
    evidence_checked: List[str] = Field(default_factory=list)


class PersonBookmarkReq(BaseModel):
    camera_id: str
    recording_id: str
    frame_index: int
    local_track_id: Optional[int] = None
    bbox_xyxy: Optional[List[float]] = None
    note: str = ""
    created_by: str = "investigator"


def create_m10_app(workspace_dir: Optional[str | Path] = None) -> FastAPI:
    ws = Path(workspace_dir or os.environ.get("M10_WORKSPACE_DIR") or (Path(__file__).resolve().parent.parent / "workspace"))
    store = M10CaseStore(ws / "m10_cases.db")
    runner = M10PipelineRunner(store=store, workspace_dir=ws)

    app = FastAPI(title="PS-09 M10 Multi-Camera Vehicle Re-ID Workbench", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.runner = runner

    @app.get("/api/m10/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "module": "M10",
            "schema_version": "ps09.m10.v1",
            "biometric_guardrails": {
                "vehicle_reid_only": True,
                "person_reid_implemented": False,
                "face_reid_implemented": False,
            },
            "models": {
                k: {
                    "model_id": v.model_id,
                    "display_name": v.display_name,
                    "family": v.family,
                    "default_runtime": v.default_runtime,
                    "embedding_dim": v.embedding_dim,
                    "sha256": v.sha256,
                    "license": v.license,
                    "ov_available": bool(v.ov_xml_path and Path(v.ov_xml_path).is_file()),
                    "onnx_available": bool(v.onnx_path and Path(v.onnx_path).is_file()),
                }
                for k, v in BUILTIN_M10_MODELS.items()
            },
            "active_jobs": len([j for j in store.list_jobs() if j["status"] in {"QUEUED", "RUNNING"}]),
        }

    @app.post("/api/m10/models/unload")
    def unload_models() -> Dict[str, Any]:
        n = unload_all_m10_models()
        return {"unloaded_sessions": n}

    # Cases
    @app.get("/api/m10/cases")
    def list_cases() -> Dict[str, Any]:
        return {"cases": [c.model_dump() for c in store.list_cases()]}

    @app.post("/api/m10/cases")
    def create_case(req: CreateCaseReq) -> Dict[str, Any]:
        c = store.create_case(name=req.name, description=req.description, reference_mode=req.reference_mode, case_id=req.case_id)
        return {"case": c.model_dump()}

    @app.get("/api/m10/cases/{case_id}")
    def get_case_bundle(case_id: str) -> Dict[str, Any]:
        case = store.get_case(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        return {
            "case": case.model_dump(),
            "cameras": [c.model_dump() for c in store.list_cameras(case_id)],
            "recordings": [r.model_dump(exclude={"pts_timestamps_s"}) for r in store.list_recordings(case_id)],
            "topology_edges": [e.model_dump() for e in store.list_topology_edges(case_id)],
            "sync_anchors": [a.model_dump() for a in store.list_sync_anchors(case_id)],
            "track_count": len(store.list_vehicle_tracks(case_id)),
            "candidate_count": len(store.list_candidates(case_id)),
            "person_bookmark_count": len(store.list_person_bookmarks(case_id)),
        }

    # Cameras & Clocks
    @app.get("/api/m10/cases/{case_id}/cameras")
    def list_cameras(case_id: str) -> Dict[str, Any]:
        return {"cameras": [c.model_dump() for c in store.list_cameras(case_id)]}

    @app.post("/api/m10/cases/{case_id}/cameras")
    def create_camera(case_id: str, req: CreateCameraReq) -> Dict[str, Any]:
        cam = store.add_camera(
            case_id=case_id,
            name=req.name,
            camera_id=req.camera_id,
            location_label=req.location_label,
            zone=req.zone,
            notes=req.notes,
            clock_config=req.clock_config,
        )
        return {"camera": cam.model_dump()}

    @app.delete("/api/m10/cases/{case_id}/cameras/{camera_id}")
    def delete_camera(case_id: str, camera_id: str) -> Dict[str, Any]:
        ok = store.remove_camera(camera_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Camera not found")
        return {"removed": True, "camera_id": camera_id, "source_files_untouched": True}

    @app.patch("/api/m10/cameras/{camera_id}/clock")
    def update_clock(camera_id: str, req: UpdateClockReq) -> Dict[str, Any]:
        cfg = ClockOffsetConfig(
            mode=req.mode,  # type: ignore[arg-type]
            offset_seconds=req.offset_seconds,
            drift_rate_ppm=req.drift_rate_ppm,
            drift_reference_epoch_s=req.drift_reference_epoch_s,
            uncertainty_seconds=req.uncertainty_seconds,
            source=req.source,
            notes=req.notes,
        )
        cam = store.update_camera_clock(camera_id, cfg)
        if not cam:
            raise HTTPException(status_code=404, detail="Camera not found")
        recorr = runner.recompute_sync_and_correlation(cam.case_id)
        return {"camera": cam.model_dump(), "recorrelation": recorr}

    # Recordings
    @app.get("/api/m10/cases/{case_id}/recordings")
    def list_recordings(case_id: str) -> Dict[str, Any]:
        return {"recordings": [r.model_dump(exclude={"pts_timestamps_s"}) for r in store.list_recordings(case_id)]}

    @app.post("/api/m10/cases/{case_id}/recordings")
    def add_recording(case_id: str, req: AddRecordingReq) -> Dict[str, Any]:
        try:
            rec = store.add_recording(
                case_id=case_id,
                camera_id=req.camera_id,
                file_path=req.file_path,
                recording_id=req.recording_id,
                recording_start_iso=req.recording_start_iso,
                source_artifact_tier=req.source_artifact_tier,
            )
            return {"recording": rec.model_dump(exclude={"pts_timestamps_s"})}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch("/api/m10/recordings/{recording_id}/start_time")
    def patch_recording_start(recording_id: str, req: UpdateStartTimeReq) -> Dict[str, Any]:
        rec = store.update_recording_start_time(recording_id, req.recording_start_iso)
        if not rec:
            raise HTTPException(status_code=404, detail="Recording not found")
        recorr = runner.recompute_sync_and_correlation(rec.case_id)
        return {"recording": rec.model_dump(exclude={"pts_timestamps_s"}), "recorrelation": recorr}

    # Sync Anchors & Synchronized Frame Serving
    @app.get("/api/m10/cases/{case_id}/sync_anchors")
    def list_anchors(case_id: str) -> Dict[str, Any]:
        return {"sync_anchors": [a.model_dump() for a in store.list_sync_anchors(case_id)]}

    @app.post("/api/m10/cases/{case_id}/sync_anchors")
    def create_sync_anchor(case_id: str, req: AddSyncAnchorReq) -> Dict[str, Any]:
        rec = store.get_recording(req.recording_id)
        if not rec or rec.case_id != case_id:
            raise HTTPException(status_code=404, detail="Recording not found in case")
        from m10_standalone.clock.synchronizer import recording_local_time_for_frame

        rel_s = recording_local_time_for_frame(rec, req.frame_index)
        rec_time = (
            req.recorded_time_s
            if req.recorded_time_s is not None
            else ((rec.recording_start_epoch_s + rel_s) if rec.recording_start_epoch_s is not None else rel_s)
        )
        ref_time = (
            req.reference_time_s
            if req.reference_time_s is not None
            else iso_to_epoch(req.reference_time_iso)
        )
        if ref_time is None:
            raise HTTPException(status_code=400, detail="reference_time_s or reference_time_iso is required")

        out = store.add_sync_anchor(
            case_id=case_id,
            camera_id=req.camera_id,
            recording_id=req.recording_id,
            frame_index=req.frame_index,
            recorded_time_s=rec_time,
            reference_time_s=ref_time,
            note=req.note,
            recompute_clock=True,
        )
        out["recorrelation"] = runner.recompute_sync_and_correlation(case_id)
        return out

    @app.get("/api/m10/recordings/{recording_id}/frame_at_time")
    def get_frame_at_time(
        recording_id: str,
        global_time_s: float = Query(...),
        as_jpeg: bool = Query(default=False),
    ) -> Any:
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
            raise HTTPException(status_code=500, detail="Unable to open source recording")
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(resolved["frame_index"]))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise HTTPException(status_code=404, detail="Frame decode failed")
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_enc:
            raise HTTPException(status_code=500, detail="JPEG encode failed")
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-M10-Sync-Status": "OK",
                "X-M10-Frame-Index": str(resolved["frame_index"]),
                "X-M10-Timing-Basis": str(resolved.get("timing_basis", "")),
            },
        )

    # Topology Graph
    @app.get("/api/m10/cases/{case_id}/topology")
    def list_topology(case_id: str) -> Dict[str, Any]:
        return {"edges": [e.model_dump() for e in store.list_topology_edges(case_id)]}

    @app.post("/api/m10/cases/{case_id}/topology")
    def upsert_topology(case_id: str, req: TopologyEdgeReq) -> Dict[str, Any]:
        edge = CameraTopologyEdge(
            edge_id=req.edge_id or f"edge_{uuid.uuid4().hex[:8]}",
            case_id=case_id,
            from_camera_id=req.from_camera_id,
            to_camera_id=req.to_camera_id,
            min_travel_seconds=req.min_travel_seconds,
            max_travel_seconds=req.max_travel_seconds,
            expected_travel_seconds=req.expected_travel_seconds,
            bidirectional=req.bidirectional,
            notes=req.notes,
        )
        store.upsert_topology_edge(edge)
        recorr = runner.recompute_sync_and_correlation(case_id)
        return {"edge": edge.model_dump(), "recorrelation": recorr}

    @app.delete("/api/m10/cases/{case_id}/topology/{edge_id}")
    def remove_topology_edge(case_id: str, edge_id: str) -> Dict[str, Any]:
        ok = store.delete_topology_edge(edge_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Edge not found")
        recorr = runner.recompute_sync_and_correlation(case_id)
        return {"deleted": True, "recorrelation": recorr}

    # Tracks & Crops
    @app.get("/api/m10/cases/{case_id}/tracks")
    def list_tracks(case_id: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
        tracks = store.list_vehicle_tracks(case_id, camera_id=camera_id)
        return {"tracks": [t.model_dump() for t in tracks]}

    @app.get("/api/m10/crop")
    def serve_crop(path: str = Query(...)) -> Any:
        target = Path(path).resolve()
        ws_root = runner.crop_cache_dir.resolve()
        if not str(target).startswith(str(ws_root)) or not target.is_file():
            raise HTTPException(status_code=404, detail="Crop not found")
        return FileResponse(str(target), media_type="image/png")

    # Pipeline Execution & Background Jobs
    @app.post("/api/m10/cases/{case_id}/run")
    def run_pipeline(case_id: str, req: RunPipelineReq) -> Dict[str, Any]:
        if req.background:
            job = runner.submit_background_job(
                case_id=case_id,
                profile=req.profile,
                model_id=req.model_id,
                detector_id=req.detector_id,
                sample_stride=req.sample_stride,
                conf_threshold=req.conf_threshold,
                force_recompute=req.force_recompute,
            )
            return {"job": job}
        summary = runner.run_full_pipeline(
            case_id=case_id,
            profile=req.profile,
            model_id=req.model_id,
            detector_id=req.detector_id,
            sample_stride=req.sample_stride,
            conf_threshold=req.conf_threshold,
            force_recompute=req.force_recompute,
        )
        return {"summary": summary}

    @app.get("/api/m10/jobs")
    def list_jobs(case_id: Optional[str] = None) -> Dict[str, Any]:
        return {"jobs": store.list_jobs(case_id=case_id)}

    @app.get("/api/m10/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        j = store.get_job(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": j}

    @app.post("/api/m10/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> Dict[str, Any]:
        j = store.request_job_cancel(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": j}

    # Candidates & Investigator Review
    @app.get("/api/m10/cases/{case_id}/candidates")
    def list_candidates(
        case_id: str,
        query_track_uid: Optional[str] = None,
        review_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        cands = store.list_candidates(case_id, query_global_track_uid=query_track_uid, review_status=review_status)
        return {"candidates": [c.model_dump() for c in cands]}

    @app.post("/api/m10/cases/{case_id}/candidates/{candidate_id}/review")
    def submit_review(case_id: str, candidate_id: str, req: ReviewSubmitReq) -> Dict[str, Any]:
        try:
            updated = store.submit_review(
                case_id=case_id,
                candidate_id=candidate_id,
                status=req.status,
                reviewer_id=req.reviewer_id,
                note=req.note,
                evidence_checked=req.evidence_checked,
            )
            return {"candidate": updated.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/m10/cases/{case_id}/reviews")
    def list_review_history(case_id: str, candidate_id: Optional[str] = None) -> Dict[str, Any]:
        return {"reviews": [r.model_dump() for r in store.list_review_history(case_id, candidate_id=candidate_id)]}

    # Timeline & Route
    @app.get("/api/m10/cases/{case_id}/timeline")
    def get_timeline(
        case_id: str,
        camera_id: Optional[str] = None,
        review_status: Optional[str] = None,
        query_track_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        return build_cross_camera_timeline(
            case_id=case_id,
            cameras=store.list_cameras(case_id),
            tracks=store.list_vehicle_tracks(case_id),
            candidates=store.list_candidates(case_id),
            anchors=store.list_sync_anchors(case_id),
            person_bookmarks=store.list_person_bookmarks(case_id),
            camera_filter=camera_id,
            review_filter=review_status,
            query_track_uid=query_track_uid,
        )

    @app.get("/api/m10/cases/{case_id}/route")
    def get_route(
        case_id: str,
        query_track_uid: str = Query(...),
        mode: str = Query(default="all_candidates"),
    ) -> Dict[str, Any]:
        return build_route_hypotheses(
            case_id=case_id,
            query_track_uid=query_track_uid,
            tracks=store.list_vehicle_tracks(case_id),
            candidates=store.list_candidates(case_id),
            topology_edges=store.list_topology_edges(case_id),
            mode=mode,
        )

    # Person Bookmarks (Strictly Non-Biometric Camera-Local)
    @app.get("/api/m10/cases/{case_id}/person_bookmarks")
    def list_person_bookmarks(case_id: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
        return {
            "biometric_reid_blocked": True,
            "bookmarks": [b.model_dump() for b in store.list_person_bookmarks(case_id, camera_id=camera_id)],
        }

    @app.post("/api/m10/cases/{case_id}/person_bookmarks")
    def add_person_bookmark(case_id: str, req: PersonBookmarkReq) -> Dict[str, Any]:
        rec = store.get_recording(req.recording_id)
        cam = store.get_camera(req.camera_id)
        global_s = None
        global_iso = None
        if rec and cam:
            from m10_standalone.clock.synchronizer import track_global_window

            twin = track_global_window(rec, cam.clock_config, req.frame_index, req.frame_index)
            global_s = twin["global_start_s"]
            global_iso = twin["global_start_iso"]
        bm = M10PersonBookmark(
            bookmark_id=f"pbm_{uuid.uuid4().hex[:10]}",
            case_id=case_id,
            camera_id=req.camera_id,
            recording_id=req.recording_id,
            frame_index=req.frame_index,
            local_track_id=req.local_track_id,
            global_time_s=global_s,
            global_time_iso=global_iso,
            bbox_xyxy=req.bbox_xyxy,
            note=req.note,
            created_by=req.created_by,
        )
        store.add_person_bookmark(bm)
        return {"bookmark": bm.model_dump()}

    # Exports (JSON, CSV, Contact Sheet PNG)
    @app.post("/api/m10/cases/{case_id}/export/{fmt}")
    def export_case(
        case_id: str,
        fmt: str,
        candidate_id: Optional[str] = None,
    ) -> Any:
        case = store.get_case(case_id)
        if not case:
            raise HTTPException(status_code=404, detail="Case not found")
        cameras = store.list_cameras(case_id)
        tracks = store.list_vehicle_tracks(case_id)
        tracks_by_uid = {t.global_track_uid: t for t in tracks}
        candidates = store.list_candidates(case_id)
        out_dir = runner.export_dir / case_id

        fmt_low = fmt.lower()
        if fmt_low == "json":
            tl = build_cross_camera_timeline(
                case_id=case_id,
                cameras=cameras,
                tracks=tracks,
                candidates=candidates,
                anchors=store.list_sync_anchors(case_id),
                person_bookmarks=store.list_person_bookmarks(case_id),
            )
            out_path = export_case_json(
                out_path=out_dir / f"{case_id}_m10_report.json",
                case=case,
                cameras=cameras,
                tracks=tracks,
                candidates=candidates,
                review_history=store.list_review_history(case_id),
                person_bookmarks=store.list_person_bookmarks(case_id),
                topology_edges=store.list_topology_edges(case_id),
                timeline_data=tl,
            )
            return FileResponse(str(out_path), filename=out_path.name, media_type="application/json")
        if fmt_low == "csv":
            out_path = export_candidates_csv(
                out_path=out_dir / f"{case_id}_m10_candidates.csv",
                candidates=candidates,
                tracks_by_uid=tracks_by_uid,
            )
            return FileResponse(str(out_path), filename=out_path.name, media_type="text/csv")
        if fmt_low == "png":
            cand = store.get_candidate(candidate_id) if candidate_id else (candidates[0] if candidates else None)
            if not cand:
                raise HTTPException(status_code=404, detail="No candidate available to export contact sheet.")
            qt = tracks_by_uid.get(cand.query_global_track_uid)
            tt = tracks_by_uid.get(cand.target_global_track_uid)
            if not qt or not tt:
                raise HTTPException(status_code=404, detail="Track records missing for candidate.")
            out_path = export_candidate_contact_sheet_png(
                out_path=out_dir / f"{cand.candidate_id}_comparison.png",
                cand=cand,
                query_track=qt,
                target_track=tt,
            )
            return FileResponse(str(out_path), filename=out_path.name, media_type="image/png")
        raise HTTPException(status_code=400, detail=f"Unsupported export format '{fmt}'. Expected json, csv, or png.")

    # Serve standalone frontend dist if built
    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="m10-frontend")

    return app


app = create_m10_app()
