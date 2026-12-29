"""Standalone FastAPI Server for PS-09 M9 Facial Region Enhancement & Restoration (Port 8779)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.consistency.analyzer import build_uncertainty_report
from m9_standalone.core.types import M9AnalysisConfig, M9FaceObservation, MANDATORY_SAFEGUARD_WARNINGS
from m9_standalone.core.validation import ensure_bgr_uint8, is_monochrome_or_ir_like, validate_safe_id
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.frame_selection.selector import select_best_face_observations
from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
from m9_standalone.inference.manager import get_inference_manager
from m9_standalone.metrics.evaluator import compute_temporal_consistency
from m9_standalone.models import EXCLUDED_CAPABILITIES_POLICY, verify_all_models
from m9_standalone.pipeline.job_manager import get_job_manager, load_presets
from m9_standalone.quality.assessment import assess_face_source_quality
from m9_standalone.restoration.classical import run_conservative_face_restoration
from m9_standalone.restoration.helpers import encode_bgr_to_png_b64
from m9_standalone.restoration.neural import GENERAL_NEURAL_TASK_SPECS
from m9_standalone.video.io import decode_single_frame, ensure_browser_h264_proxy, iter_decoded_frames, probe_video
from m9_standalone.video.processor import _run_restoration_suite_on_observation, process_single_frame_region
from m9_standalone.video.samples import ensure_sample_videos


APP_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = APP_ROOT / "frontend" / "dist"


class DetectFrameReq(BaseModel):
    video_id: str
    frame_index: int = 0
    detector_id: str = "yunet_2023mar"
    detector_runtime: str = "onnxruntime"
    detector_conf: float = 0.45
    roi_box_xyxy: Optional[List[float]] = None
    manual_bbox_xyxy: Optional[List[float]] = None
    enable_m7_person_zoom: bool = False


class RestoreFrameReq(BaseModel):
    video_id: str
    frame_index: int = 0
    config: M9AnalysisConfig = Field(default_factory=M9AnalysisConfig)


class MultiFrameBurstReq(BaseModel):
    video_id: str
    frame_indices: List[int] = Field(default_factory=lambda: [0, 2, 4, 6, 8])
    config: M9AnalysisConfig = Field(default_factory=M9AnalysisConfig)


class SubmitJobReq(BaseModel):
    video_id: str
    config: M9AnalysisConfig = Field(default_factory=M9AnalysisConfig)
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])


class ConfirmContinuityReq(BaseModel):
    observation_id: str
    confirmed: bool = True
    rejected_frame_indices: List[int] = Field(default_factory=list)
    note: str = ""


class ImportPathReq(BaseModel):
    path: str


app = FastAPI(
    title="PS-09 M9 Facial Region Enhancement & Restoration (Standalone)",
    version="1.0.0",
    description="Facial region restoration API (Zero biometric identity recognition or gallery matching).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8779",
        "http://localhost:8779",
        "http://127.0.0.1:5179",
        "http://localhost:5179",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _range_file_response(file_path: Path, request: Request, media_type: str = "video/mp4"):
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Stream file not found")
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(file_path, media_type=media_type, headers={"Accept-Ranges": "bytes"})

    try:
        units, _, rng = range_header.partition("=")
        if units.strip().lower() != "bytes":
            raise ValueError()
        start_s, _, end_s = rng.partition("-")
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start < 0 or start > end or start >= file_size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    except Exception:
        return FileResponse(file_path, media_type=media_type, headers={"Accept-Ranges": "bytes"})

    chunk_len = (end - start) + 1

    def _iter_range():
        with open(file_path, "rb") as fp:
            fp.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fp.read(min(1024 * 256, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    return StreamingResponse(
        _iter_range(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
        },
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    mgr = get_inference_manager()
    models = verify_all_models(check_hash=False)
    return {
        "status": "ok",
        "module": "M9_FACIAL_REGION_ENHANCEMENT_AND_RESTORATION",
        "mode": "STANDALONE_DEVELOPMENT",
        "biometric_identity_enabled": False,
        "excluded_capabilities": EXCLUDED_CAPABILITIES_POLICY,
        "safeguard_warnings": MANDATORY_SAFEGUARD_WARNINGS,
        "all_models_present": models["all_verified"],
        "inference": mgr.status(),
    }


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {
        "presets": load_presets(),
        "general_neural_models": [
            {
                "op_id": sp.op_id,
                "display_name": sp.display_name,
                "trained_degradation": sp.trained_degradation,
                "native_scale": sp.native_scale,
                "notes": sp.notes,
            }
            for sp in GENERAL_NEURAL_TASK_SPECS.values()
        ],
    }


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    jm = get_job_manager()
    return {"samples": ensure_sample_videos(jm.data_root / "samples")}


@app.post("/api/samples/{sample_id}/load")
def load_sample(sample_id: str) -> Dict[str, Any]:
    sid = validate_safe_id(sample_id, "sample_id")
    jm = get_job_manager()
    samples = {s["sample_id"]: s for s in ensure_sample_videos(jm.data_root / "samples")}
    if sid not in samples:
        raise HTTPException(status_code=404, detail=f"Sample '{sid}' not found")
    return _register_video_file(Path(samples[sid]["path"]), f"sample_{sid}")


@app.get("/api/models")
def get_models(check_hash: bool = Query(default=False)) -> Dict[str, Any]:
    rep = verify_all_models(check_hash=check_hash)
    rep["runtime_status"] = get_inference_manager().status()
    return rep


@app.post("/api/models/unload")
def unload_models(model_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    removed = get_inference_manager().unload(model_id)
    return {"unloaded": removed, "status": get_inference_manager().status()}


def _register_video_file(dest_path: Path, video_id: str) -> Dict[str, Any]:
    jm = get_job_manager()
    meta = probe_video(dest_path)
    proxy_dir = jm.data_root / "proxies"
    proxy_path, proxy_created = ensure_browser_h264_proxy(dest_path, proxy_dir, meta)
    entry = jm.register_video(video_id, dest_path, meta.to_dict(), proxy_path)
    entry["browser_proxy_generated"] = proxy_created
    entry["stream_url"] = f"/api/video/{video_id}/stream"
    return entry


@app.post("/api/video/import")
async def import_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    jm = get_job_manager()
    vid = validate_safe_id(f"vid_{uuid.uuid4().hex[:10]}", "video_id")
    suffix = Path(file.filename or "clip.mp4").suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".mov", ".mkv", ".avi", ".hevc", ".h265", ".h264"):
        raise HTTPException(status_code=400, detail=f"Unsupported video suffix '{suffix}'")
    dest = jm.uploads_dir / f"{vid}{suffix}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        return _register_video_file(dest, vid)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Video probe failed: {exc}")


@app.post("/api/video/import-path")
def import_video_path(req: ImportPathReq) -> Dict[str, Any]:
    p = Path(req.path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Source path does not exist")
    vid = validate_safe_id(f"vid_{hashlib.sha256(str(p).encode('utf-8')).hexdigest()[:10]}", "video_id")
    try:
        return _register_video_file(p, vid)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load video: {exc}")


@app.get("/api/video/{video_id}/stream")
def stream_video(video_id: str, request: Request):
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    return _range_file_response(Path(entry["browser_video_path"]), request, media_type="video/mp4")


@app.get("/api/video/{video_id}/frame/{frame_index}")
def get_video_frame(video_id: str, frame_index: int) -> Dict[str, Any]:
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    native, pts_us, meta = decode_single_frame(Path(entry["source_path"]), frame_index)
    bgr8, _ = ensure_bgr_uint8(native, bit_depth=meta.bit_depth)
    return {
        "video_id": video_id,
        "frame_index": frame_index,
        "pts_us": pts_us,
        "width": int(bgr8.shape[1]),
        "height": int(bgr8.shape[0]),
        "image_b64": encode_bgr_to_png_b64(bgr8),
    }


@app.post("/api/video/detect-frame")
def detect_frame(req: DetectFrameReq) -> Dict[str, Any]:
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(req.video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    native, pts_us, meta = decode_single_frame(Path(entry["source_path"]), req.frame_index)
    bgr8, _ = ensure_bgr_uint8(native, bit_depth=meta.bit_depth)
    dets = detect_faces_in_frame(
        bgr8,
        frame_index=req.frame_index,
        pts_us=pts_us,
        detector_id=req.detector_id,
        runtime=req.detector_runtime,
        score_thresh=req.detector_conf,
        roi_xyxy=req.roi_box_xyxy,
        manual_box_xyxy=req.manual_bbox_xyxy,
        enable_m7_person_zoom=req.enable_m7_person_zoom,
    )
    items = []
    for d in dets:
        raw_crop, _, _, geom = align_face_crop_5pt(bgr8, d.bbox_xyxy, d.landmarks, aligned_size=256, enable_alignment=True)
        q = assess_face_source_quality(raw_crop, landmarks=d.landmarks, validity_coverage=geom.validity_coverage) if raw_crop.size > 0 else None
        items.append({"detection": d.model_dump(), "quality": q.model_dump() if q else None})
    return {"video_id": req.video_id, "frame_index": req.frame_index, "pts_us": pts_us, "detections": items}


@app.post("/api/face/restore-frame")
def restore_frame(req: RestoreFrameReq) -> Dict[str, Any]:
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(req.video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    native, pts_us, meta = decode_single_frame(Path(entry["source_path"]), req.frame_index)
    bgr8, _ = ensure_bgr_uint8(native, bit_depth=meta.bit_depth)
    obs_list, _ = process_single_frame_region(
        bgr8,
        req.config,
        frame_index=req.frame_index,
        pts_us=pts_us,
        source_sha256=meta.sha256,
    )
    return {
        "video_id": req.video_id,
        "frame_index": req.frame_index,
        "pts_us": pts_us,
        "biometric_identity_enabled": False,
        "observations": [o.model_dump() for o in obs_list],
    }


@app.post("/api/face/multiframe-burst")
def multiframe_burst(req: MultiFrameBurstReq) -> Dict[str, Any]:
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(req.video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    src = Path(entry["source_path"])
    meta = probe_video(src)
    targets = sorted({max(0, min(max(0, meta.frame_count - 1), int(i))) for i in req.frame_indices})[:20]

    candidates: List[Dict[str, Any]] = []
    for fidx, pts_us, native in iter_decoded_frames(src, meta, start_frame=targets[0], end_frame=targets[-1]):
        if fidx not in targets:
            continue
        bgr8, _ = ensure_bgr_uint8(native, bit_depth=meta.bit_depth)
        dets = detect_faces_in_frame(
            bgr8,
            frame_index=fidx,
            pts_us=pts_us,
            detector_id=req.config.detector_id,
            runtime=req.config.detector_runtime,
            score_thresh=req.config.detector_conf,
            roi_xyxy=req.config.roi_box_xyxy,
            manual_box_xyxy=req.config.manual_bbox_xyxy,
            enable_m7_person_zoom=req.config.enable_m7_person_zoom,
        )
        if not dets:
            continue
        det = dets[0]
        raw_crop, aligned_img, valid_mask, geom = align_face_crop_5pt(
            bgr8,
            det.bbox_xyxy,
            det.landmarks,
            aligned_size=req.config.aligned_size,
            margin_ratio=req.config.crop_margin_ratio,
            interpolation=req.config.alignment_interpolation,
            enable_alignment=req.config.enable_alignment,
        )
        if raw_crop.size == 0:
            continue
        qual = assess_face_source_quality(raw_crop, landmarks=det.landmarks, validity_coverage=geom.validity_coverage)
        candidates.append(
            {
                "frame_index": fidx,
                "pts_us": pts_us,
                "frame_bgr": bgr8,
                "detection": det,
                "raw_crop": raw_crop,
                "aligned_img": aligned_img,
                "validity_mask": valid_mask,
                "geometry": geom,
                "quality": qual,
            }
        )

    if not candidates:
        return {"video_id": req.video_id, "observations": [], "warning": "No facial region detected across burst frames."}

    sel = select_best_face_observations(candidates, top_n=req.config.top_k_frames)
    accepted = sel["accepted"] or [max(candidates, key=lambda c: float(c["quality"].composite_rank_score))]
    best_item = accepted[0]
    mf_res = fuse_compatible_face_observations([best_item] + [c for c in accepted if c is not best_item], method=req.config.multiframe_method)
    mono_ir = is_monochrome_or_ir_like(best_item["frame_bgr"])
    cons_seq = [run_conservative_face_restoration(it["aligned_img"], req.config)["restored_bgr"] for it in accepted]
    temp_metrics = compute_temporal_consistency(cons_seq)

    _, alts = _run_restoration_suite_on_observation(
        raw_crop=best_item["raw_crop"],
        aligned_img=best_item["aligned_img"],
        cfg=req.config,
        frame_index=int(best_item["frame_index"]),
        pts_us=best_item["pts_us"],
        mono_ir=mono_ir,
        multiframe_fused_bgr=mf_res.get("fused_bgr") if mf_res.get("applied") else None,
        include_b64=True,
    )
    uncert = build_uncertainty_report(best_item["quality"], alts, continuity_uncertain=bool(sel["continuity_uncertain"]), temporal_consistency=temp_metrics)
    obs = M9FaceObservation(
        observation_id=f"burst_{uuid.uuid4().hex[:8]}",
        local_face_track_id="spatial_burst_0",
        source_artifact_sha256=meta.sha256,
        frame_indices_used=[int(c["frame_index"]) for c in accepted],
        timestamps_us=[c["pts_us"] for c in accepted],
        detection=best_item["detection"],
        geometry=best_item["geometry"],
        quality=best_item["quality"],
        candidate_frames=[
            {
                "frame_index": int(it["frame_index"]),
                "pts_us": it["pts_us"],
                "accepted": True,
                "composite_rank_score": it["quality"].composite_rank_score,
                "usability_verdict": it["quality"].usability_verdict,
                "laplacian_sharpness": it["quality"].laplacian_sharpness,
                "thumb_b64": encode_bgr_to_png_b64(cv2.resize(it["raw_crop"], (88, 88))),
            }
            for it in accepted
        ],
        rejected_frames=[
            {
                "frame_index": int(r["frame_index"]),
                "accepted": False,
                "rejection_reasons": r["rejection_reasons"],
                "composite_rank_score": r["quality"].composite_rank_score,
            }
            for r in sel["rejected"]
        ],
        alternatives=alts,
        multiframe_provenance={k: v for k, v in mf_res.items() if k != "fused_bgr"} if mf_res else None,
        temporal_consistency=temp_metrics,
        uncertainty_analysis=uncert,
        operator_confirmation={"group_confirmed": False, "continuity_notes": sel["continuity_notes"]},
    )
    return {"video_id": req.video_id, "observations": [obs.model_dump()]}


@app.post("/api/jobs")
def submit_job(req: SubmitJobReq) -> Dict[str, Any]:
    jm = get_job_manager()
    entry = jm.get_video(validate_safe_id(req.video_id, "video_id"))
    if not entry:
        raise HTTPException(status_code=404, detail="Video not registered")
    job = jm.submit_video_job(
        source_path=Path(entry["source_path"]),
        config=req.config,
        export_formats=req.export_formats,
    )
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    job = get_job_manager().get_job(validate_safe_id(job_id, "job_id"))
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    ok = get_job_manager().cancel_job(validate_safe_id(job_id, "job_id"))
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "cancel_requested": True}


@app.post("/api/jobs/{job_id}/confirm-continuity")
def confirm_continuity(job_id: str, req: ConfirmContinuityReq) -> Dict[str, Any]:
    try:
        obs = get_job_manager().update_continuity_confirmation(
            validate_safe_id(job_id, "job_id"),
            req.observation_id,
            confirmed=req.confirmed,
            rejected_frame_indices=req.rejected_frame_indices,
            note=req.note,
        )
        return {"updated": True, "observation": obs}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/jobs/{job_id}/artifact/{artifact_idx}")
def download_artifact(job_id: str, artifact_idx: int):
    job = get_job_manager().get_job(validate_safe_id(job_id, "job_id"))
    if not job or not job.get("result"):
        raise HTTPException(status_code=404, detail="Completed job not found")
    arts = job["result"].get("artifacts", [])
    if artifact_idx < 0 or artifact_idx >= len(arts):
        raise HTTPException(status_code=404, detail="Artifact index out of range")
    p = Path(arts[artifact_idx]["path"])
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Artifact file missing on disk")
    return FileResponse(p, filename=p.name)


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="m9_assets")

    @app.get("/", include_in_schema=False)
    def serve_index():
        return FileResponse(FRONTEND_DIST / "index.html")
else:

    @app.get("/", include_in_schema=False)
    def serve_placeholder():
        return JSONResponse(
            {
                "service": "M9 Standalone API Ready",
                "frontend_status": "Build m9_standalone/frontend with 'npm run build' to enable the web UI.",
                "docs": "/docs",
            }
        )
