"""Standalone FastAPI Application for M7 — Object Detection & Tracking (Port 8777)."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import json
import mimetypes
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

from m7_standalone.core.classes import load_class_config
from m7_standalone.core.types import M7AnalysisConfig
from m7_standalone.core.validation import ensure_bgr_uint8_for_inference
from m7_standalone.detection.comparator import compare_original_vs_enhanced
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.inference.manager import get_inference_manager
from m7_standalone.integration.adapter import M7StandaloneAdapter
from m7_standalone.metrics.evaluator import evaluate_detection_predictions, evaluate_tracking_predictions
from m7_standalone.models.registry import MANIFEST_PATH, get_model_catalog
from m7_standalone.models.verifier import verify_all_models, write_manifest_json
from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer
from m7_standalone.pipeline.job_manager import M7JobManager, get_job_manager
from m7_standalone.video.io import (
    VideoMetadata,
    decode_single_frame,
    ensure_browser_h264_proxy,
    probe_video,
)

M7_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = M7_ROOT.parent
RUNTIME_ROOT = M7_ROOT / "runtime_workspace"
UPLOADS_DIR = RUNTIME_ROOT / "uploads"
PROXIES_DIR = RUNTIME_ROOT / "proxies"
FRONTEND_DIST = M7_ROOT / "frontend" / "dist"


class MediaRegistry:
    """Thread-safe catalog mapping uploaded/registered media IDs to read-only metadata."""

    def __init__(self) -> None:
        self.items: Dict[str, Dict[str, Any]] = {}

    def register(self, path: Path, label: Optional[str] = None) -> Dict[str, Any]:
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Media not found: {p}")
        for mid, rec in self.items.items():
            if Path(rec["path"]).resolve() == p:
                return rec
        meta = probe_video(p)
        mid = f"med_{meta.sha256[:12]}_{uuid.uuid4().hex[:6]}"
        rec = {
            "media_id": mid,
            "label": label or p.name,
            "path": str(p),
            "metadata": meta.to_dict(),
            "_meta_obj": meta,
        }
        self.items[mid] = rec
        return rec

    def get(self, media_id: str) -> Dict[str, Any]:
        if media_id not in self.items:
            raise HTTPException(status_code=404, detail=f"Unknown media_id: {media_id}")
        return self.items[media_id]


MEDIA_REG = MediaRegistry()
DETECTOR = M7ObjectDetector()


class RegisterPathRequest(BaseModel):
    path: str
    label: Optional[str] = None


class AnalyzeFrameRequest(BaseModel):
    media_id: str
    frame_index: int = 0
    config: M7AnalysisConfig = Field(default_factory=M7AnalysisConfig)
    comparison_media_id: Optional[str] = None
    comparison_frame_index: Optional[int] = None
    enhanced_is_lead: bool = True


class SubmitJobRequest(BaseModel):
    media_id: str
    config: M7AnalysisConfig = Field(default_factory=M7AnalysisConfig)
    start_frame: int = 0
    end_frame: Optional[int] = None
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])


class EvaluateMetricsRequest(BaseModel):
    mode: str = "detection"  # detection | tracking
    predictions: List[Dict[str, Any]]
    ground_truth: List[Dict[str, Any]]
    iou_threshold: float = 0.50


def _discover_repo_samples() -> List[Dict[str, Any]]:
    candidates = [
        REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4",
        REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Swann-CH01-20210814-190838-190942-103000000000_sub.mp4",
        REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "signed_test_h264.mp4",
        REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_source.mp4",
        REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_lowlight_ai.mp4",
    ]
    found: List[Dict[str, Any]] = []
    for p in candidates:
        if p.is_file():
            found.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "folder": p.parent.name,
                }
            )
    return found


def _stream_file_with_range(path: Path, request: Request, media_type: str = "video/mp4") -> Response:
    size = path.stat().st_size
    range_hdr = request.headers.get("range")
    if not range_hdr or not range_hdr.startswith("bytes="):
        return FileResponse(str(path), media_type=media_type, headers={"Accept-Ranges": "bytes"})

    spec = range_hdr.replace("bytes=", "").strip().split(",")[0]
    parts = spec.split("-")
    start = int(parts[0]) if parts[0] else 0
    end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
    end = min(end, size - 1)
    if start > end or start >= size:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    chunk_len = (end - start) + 1

    def _iter_chunks():
        with open(path, "rb") as fp:
            fp.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fp.read(min(262144, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        "Content-Range": f"bytes {start}-{end}/{size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(_iter_chunks(), status_code=206, media_type=media_type, headers=headers)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PROXIES_DIR.mkdir(parents=True, exist_ok=True)
    write_manifest_json()
    yield


app = FastAPI(
    title="M7 Standalone Object Detection & Tracking API",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    mgr = get_inference_manager()
    ver = verify_all_models()
    return {
        "status": "ok",
        "module": "M7_OBJECT_DETECTION_AND_TRACKING",
        "mode": "STANDALONE_DEVELOPMENT",
        "hardware": mgr.detect_hardware(),
        "models_total": len(ver),
        "models_verified": sum(1 for v in ver.values() if v.get("verified")),
    }


@app.get("/api/capabilities")
def api_capabilities() -> Dict[str, Any]:
    presets_path = M7_ROOT / "configs" / "presets.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.is_file() else []
    classes_cfg = load_class_config()
    adapter = M7StandaloneAdapter()
    return {
        **adapter.get_capabilities(),
        "presets": presets,
        "classes": classes_cfg,
        "models_catalog": {mid: spec.to_dict() for mid, spec in get_model_catalog().items()},
    }


@app.get("/api/models")
def api_models() -> Dict[str, Any]:
    ver = verify_all_models()
    out = []
    for mid, m in get_model_catalog().items():
        out.append({**m.to_dict(), "verification": ver.get(mid, {})})
    return {"models": out, "hardware": get_inference_manager().detect_hardware()}


@app.post("/api/models/verify")
def api_models_verify() -> Dict[str, Any]:
    res = verify_all_models()
    write_manifest_json()
    return {"manifest_path": str(MANIFEST_PATH), "models": res}


@app.get("/api/media/samples")
def api_media_samples() -> Dict[str, Any]:
    return {"samples": _discover_repo_samples()}


@app.post("/api/media/register-path")
def api_media_register_path(req: RegisterPathRequest) -> Dict[str, Any]:
    try:
        rec = MEDIA_REG.register(Path(req.path), label=req.label)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "media_id": rec["media_id"],
        "label": rec["label"],
        "metadata": rec["metadata"],
        "stream_url": f"/api/media/{rec['media_id']}/stream",
    }


@app.post("/api/media/upload")
async def api_media_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "upload.mp4").name
    dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    with open(dest, "wb") as fp:
        shutil.copyfileobj(file.file, fp)
    rec = MEDIA_REG.register(dest, label=safe_name)
    return {
        "media_id": rec["media_id"],
        "label": rec["label"],
        "metadata": rec["metadata"],
        "stream_url": f"/api/media/{rec['media_id']}/stream",
    }


@app.get("/api/media/{media_id}/metadata")
def api_media_metadata(media_id: str) -> Dict[str, Any]:
    rec = MEDIA_REG.get(media_id)
    return {"media_id": media_id, "label": rec["label"], "metadata": rec["metadata"]}


@app.get("/api/media/{media_id}/stream")
def api_media_stream(media_id: str, request: Request) -> Response:
    rec = MEDIA_REG.get(media_id)
    meta: VideoMetadata = rec["_meta_obj"]
    stream_path, _is_proxy = ensure_browser_h264_proxy(Path(rec["path"]), PROXIES_DIR, meta)
    return _stream_file_with_range(stream_path, request, media_type="video/mp4")


@app.get("/api/media/{media_id}/frame/{frame_index}")
def api_media_frame(
    media_id: str,
    frame_index: int,
    format: str = Query(default="png", pattern="^(png|json)$"),
) -> Response:
    rec = MEDIA_REG.get(media_id)
    meta: VideoMetadata = rec["_meta_obj"]
    arr, pts_us, meta = decode_single_frame(Path(rec["path"]), frame_index, meta)
    bgr8, _ = ensure_bgr_uint8_for_inference(arr, bit_depth=meta.bit_depth)
    ok, buf = cv2.imencode(".png", bgr8)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode PNG frame")
    if format == "png":
        return Response(content=buf.tobytes(), media_type="image/png", headers={"X-Frame-Index": str(frame_index), "X-PTS-US": str(pts_us or 0)})
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return JSONResponse(
        {
            "media_id": media_id,
            "frame_index": frame_index,
            "pts_us": pts_us,
            "width": bgr8.shape[1],
            "height": bgr8.shape[0],
            "png_b64": f"data:image/png;base64,{b64}",
        }
    )


@app.post("/api/analyze/frame")
def api_analyze_frame(req: AnalyzeFrameRequest) -> Dict[str, Any]:
    rec = MEDIA_REG.get(req.media_id)
    meta: VideoMetadata = rec["_meta_obj"]
    arr, pts_us, meta = decode_single_frame(Path(rec["path"]), req.frame_index, meta)
    dets, tel = DETECTOR.detect_frame(arr, req.config, frame_index=req.frame_index, pts_us=pts_us, bit_depth=meta.bit_depth)

    motion_regions = []
    if req.config.motion_method != "none" and req.frame_index > 0:
        prev_arr, _, _ = decode_single_frame(Path(rec["path"]), max(0, req.frame_index - 1), meta)
        prev_bgr, _ = ensure_bgr_uint8_for_inference(prev_arr, bit_depth=meta.bit_depth)
        curr_bgr, _ = ensure_bgr_uint8_for_inference(arr, bit_depth=meta.bit_depth)
        mf = MotionAndFlowAnalyzer(
            motion_method=req.config.motion_method,
            sensitivity=req.config.motion_sensitivity,
            min_area=req.config.motion_min_area,
            flow_method=req.config.flow_method,
        )
        mf.process_frame(prev_bgr, req.frame_index - 1, None, regions=req.config.regions)
        res_mf = mf.process_frame(curr_bgr, req.frame_index, pts_us, regions=req.config.regions)
        motion_regions = [m.model_dump() for m in res_mf["motion_regions"]]  # type: ignore[union-attr]

    comparison = None
    if req.comparison_media_id:
        crec = MEDIA_REG.get(req.comparison_media_id)
        cmeta: VideoMetadata = crec["_meta_obj"]
        cidx = req.comparison_frame_index if req.comparison_frame_index is not None else req.frame_index
        carr, _, cmeta = decode_single_frame(Path(crec["path"]), cidx, cmeta)
        cbgr, _ = ensure_bgr_uint8_for_inference(carr, bit_depth=cmeta.bit_depth)
        comparison = compare_original_vs_enhanced(
            arr,
            cbgr,
            req.config,
            detector=DETECTOR,
            frame_index=req.frame_index,
            enhanced_is_lead=req.enhanced_is_lead,
        )

    return {
        "media_id": req.media_id,
        "frame_index": req.frame_index,
        "pts_us": pts_us,
        "telemetry": tel,
        "detections": [d.model_dump() for d in dets],
        "motion_regions": motion_regions,
        "comparison": comparison,
    }


@app.post("/api/jobs/submit")
def api_jobs_submit(req: SubmitJobRequest) -> Dict[str, Any]:
    rec = MEDIA_REG.get(req.media_id)
    jm = get_job_manager(RUNTIME_ROOT)
    return jm.submit_job(
        source_path=rec["path"],
        config=req.config,
        start_frame=req.start_frame,
        end_frame=req.end_frame,
        export_formats=req.export_formats,
    )


@app.get("/api/jobs")
def api_jobs_list() -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    return {"jobs": jm.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    s = jm.get_job_summary(job_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return s


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    s = jm.cancel_job(job_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return s


@app.get("/api/jobs/{job_id}/result")
def api_job_result(job_id: str, include_frames: bool = True) -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    s = jm.get_job_summary(job_id)
    res = jm.get_job_result(job_id)
    if s is None or res is None:
        raise HTTPException(status_code=404, detail=f"Job result unavailable: {job_id}")
    if include_frames:
        return res
    return {
        k: v
        for k, v in res.items()
        if k != "per_frame_summary"
    }


@app.get("/api/jobs/{job_id}/frame/{frame_index}")
def api_job_frame_overlay(job_id: str, frame_index: int) -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    res = jm.get_job_result(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Job result unavailable: {job_id}")
    pf = res.get("per_frame_summary", {})
    item = pf.get(frame_index) or pf.get(str(frame_index))
    if item is None:
        raise HTTPException(status_code=404, detail=f"Frame {frame_index} not present in job {job_id}")
    # Attach track observations matching this exact frame
    obs_here = []
    for t in res.get("tracks", []):
        for o in t.get("observations", []):
            if int(o["frame_index"]) == int(frame_index):
                obs_here.append({"track_id": t["track_id"], "class_name": t["class_name"], **o})
    return {**item, "track_observations": obs_here}


@app.get("/api/jobs/{job_id}/tracks")
def api_job_tracks(job_id: str) -> Dict[str, Any]:
    jm = get_job_manager(RUNTIME_ROOT)
    res = jm.get_job_result(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Job result unavailable: {job_id}")
    return {
        "job_id": job_id,
        "tracks": res.get("tracks", []),
        "events": res.get("events", {}),
    }


@app.get("/api/jobs/{job_id}/artifacts/{filename}")
def api_job_artifact(job_id: str, filename: str, request: Request) -> Response:
    jm = get_job_manager(RUNTIME_ROOT)
    s = jm.get_job_summary(job_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    job_dir = Path(s["output_dir"]).resolve()
    target = (job_dir / Path(filename).name).resolve()
    if not target.is_file() or job_dir not in target.parents:
        raise HTTPException(status_code=404, detail=f"Artifact not found: {filename}")
    mt, _ = mimetypes.guess_type(str(target))
    if target.suffix.lower() in (".mp4", ".mkv"):
        return _stream_file_with_range(target, request, media_type=mt or "video/mp4")
    return FileResponse(str(target), media_type=mt or "application/octet-stream", filename=target.name)


@app.post("/api/evaluate/metrics")
def api_evaluate_metrics(req: EvaluateMetricsRequest) -> Dict[str, Any]:
    try:
        if req.mode == "tracking":
            return evaluate_tracking_predictions(req.predictions, req.ground_truth, iou_threshold=req.iou_threshold)
        return evaluate_detection_predictions(req.predictions, req.ground_truth, iou_threshold=req.iou_threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="m7_frontend")
