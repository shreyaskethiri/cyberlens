"""Standalone FastAPI Server for M8 — Automatic License Plate Recognition (Port 8778)."""

from __future__ import annotations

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

from m8_standalone.core.types import M8AnalysisConfig, PlateDetectionRecord
from m8_standalone.core.validation import ensure_bgr_uint8
from m8_standalone.detection.detector import M8PlateDetector
from m8_standalone.inference.manager import get_inference_manager
from m8_standalone.integration.adapter import M8StandaloneAdapter
from m8_standalone.metrics.evaluator import evaluate_alpr_predictions
from m8_standalone.models.registry import MANIFEST_PATH, get_model_catalog
from m8_standalone.models.verifier import check_supporting_assets, verify_all_models, write_manifest_json
from m8_standalone.pipeline.job_manager import get_job_manager
from m8_standalone.recognition.grammar import load_plate_patterns
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
from m8_standalone.video.io import decode_single_frame, ensure_browser_h264_proxy, probe_video
from m8_standalone.video.processor import analyze_frame_alpr, evaluate_plate_candidates

M8_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = M8_ROOT.parent
RUNTIME_ROOT = M8_ROOT / "runtime_workspace"
UPLOADS_DIR = RUNTIME_ROOT / "uploads"
PROXIES_DIR = RUNTIME_ROOT / "proxies"
FRONTEND_DIST = M8_ROOT / "frontend" / "dist"


class MediaStore:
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
        mid = f"m8m_{meta.sha256[:12]}_{uuid.uuid4().hex[:6]}"
        rec = {"media_id": mid, "label": label or p.name, "path": str(p), "metadata": meta.to_dict(), "_meta": meta}
        self.items[mid] = rec
        return rec

    def get(self, media_id: str) -> Dict[str, Any]:
        if media_id not in self.items:
            raise HTTPException(status_code=404, detail=f"Unknown media_id: {media_id}")
        return self.items[media_id]


MEDIA = MediaStore()
DETECTOR = M8PlateDetector()
OCR_SUITE = M8OcrEngineSuite(DETECTOR.mgr)


class RegisterPathReq(BaseModel):
    path: str
    label: Optional[str] = None


class AnalyzeFrameReq(BaseModel):
    media_id: str
    frame_index: int = 0
    config: M8AnalysisConfig = Field(default_factory=M8AnalysisConfig)


class SubmitJobReq(BaseModel):
    media_id: str
    config: M8AnalysisConfig = Field(default_factory=M8AnalysisConfig)
    start_frame: int = 0
    end_frame: Optional[int] = None
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])


class RecomputeSelectionReq(BaseModel):
    media_id: str
    frame_indices: List[int]
    bbox_xyxy: Optional[List[float]] = None
    config: M8AnalysisConfig = Field(default_factory=M8AnalysisConfig)


class ReviewReq(BaseModel):
    plate_observation_id: str
    edited_text: Optional[str] = None
    review_note: Optional[str] = None
    human_confirmed: bool = False
    reviewer_id: Optional[str] = "operator"


class EvaluateReq(BaseModel):
    predictions: List[Dict[str, Any]]
    ground_truth: List[Dict[str, Any]]
    det_iou_threshold: float = 0.45


def _samples() -> List[Dict[str, Any]]:
    cands = [
        REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_source.mp4",
        REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_lowlight_ai.mp4",
        REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_blur_source.mp4",
        REPO_ROOT / "reports" / "m8_demo_outputs" / "demo_indian_plates_h264.mp4",
        REPO_ROOT / "reports" / "m8_demo_outputs" / "demo_skewed_double_line_h264.mp4",
        REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4",
    ]
    return [{"name": p.name, "path": str(p), "size_bytes": p.stat().st_size, "folder": p.parent.name} for p in cands if p.is_file()]


def _stream_range(path: Path, request: Request) -> Response:
    size = path.stat().st_size
    rng = request.headers.get("range")
    if not rng or not rng.startswith("bytes="):
        return FileResponse(str(path), media_type="video/mp4", headers={"Accept-Ranges": "bytes"})
    parts = rng.replace("bytes=", "").strip().split(",")[0].split("-")
    start = int(parts[0]) if parts[0] else 0
    end = min(int(parts[1]) if len(parts) > 1 and parts[1] else size - 1, size - 1)
    if start > end or start >= size:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    clen = (end - start) + 1

    def _gen():
        with open(path, "rb") as fp:
            fp.seek(start)
            rem = clen
            while rem > 0:
                b = fp.read(min(262144, rem))
                if not b:
                    break
                rem -= len(b)
                yield b

    return StreamingResponse(
        _gen(),
        status_code=206,
        media_type="video/mp4",
        headers={"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes", "Content-Length": str(clen)},
    )


@asynccontextmanager
async def _lifespan(_: FastAPI):
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PROXIES_DIR.mkdir(parents=True, exist_ok=True)
    write_manifest_json()
    yield


app = FastAPI(title="M8 Standalone ALPR API", version="1.0.0", lifespan=_lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    ver = verify_all_models()
    return {
        "status": "ok",
        "module": "M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION",
        "mode": "STANDALONE_DEVELOPMENT",
        "hardware": get_inference_manager().detect_hardware(),
        "assets": check_supporting_assets(),
        "models_total": len(ver),
        "models_verified": sum(1 for v in ver.values() if v.get("verified")),
    }


@app.get("/api/capabilities")
def api_capabilities() -> Dict[str, Any]:
    presets_p = M8_ROOT / "configs" / "presets.json"
    presets = json.loads(presets_p.read_text(encoding="utf-8")) if presets_p.is_file() else []
    return {
        **M8StandaloneAdapter().get_capabilities(),
        "presets": presets,
        "plate_patterns": load_plate_patterns(),
        "models_catalog": {mid: spec.to_dict() for mid, spec in get_model_catalog().items()},
    }


@app.get("/api/models")
def api_models() -> Dict[str, Any]:
    ver = verify_all_models()
    return {
        "models": [{**m.to_dict(), "verification": ver.get(mid, {})} for mid, m in get_model_catalog().items()],
        "assets": check_supporting_assets(),
        "hardware": get_inference_manager().detect_hardware(),
    }


@app.post("/api/models/verify")
def api_models_verify() -> Dict[str, Any]:
    res = verify_all_models()
    write_manifest_json()
    return {"manifest_path": str(MANIFEST_PATH), "models": res, "assets": check_supporting_assets()}


@app.get("/api/media/samples")
def api_samples() -> Dict[str, Any]:
    return {"samples": _samples()}


@app.post("/api/media/register-path")
def api_register_path(req: RegisterPathReq) -> Dict[str, Any]:
    try:
        rec = MEDIA.register(Path(req.path), label=req.label)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"media_id": rec["media_id"], "label": rec["label"], "metadata": rec["metadata"], "stream_url": f"/api/media/{rec['media_id']}/stream"}


@app.post("/api/media/upload")
async def api_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    name = Path(file.filename or "plate_video.mp4").name
    dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{name}"
    with open(dest, "wb") as fp:
        shutil.copyfileobj(file.file, fp)
    rec = MEDIA.register(dest, label=name)
    return {"media_id": rec["media_id"], "label": rec["label"], "metadata": rec["metadata"], "stream_url": f"/api/media/{rec['media_id']}/stream"}


@app.get("/api/media/{media_id}/stream")
def api_stream(media_id: str, request: Request) -> Response:
    rec = MEDIA.get(media_id)
    spath, _ = ensure_browser_h264_proxy(Path(rec["path"]), PROXIES_DIR, rec["_meta"])
    return _stream_range(spath, request)


@app.get("/api/media/{media_id}/frame/{frame_index}")
def api_frame_png(media_id: str, frame_index: int) -> Response:
    rec = MEDIA.get(media_id)
    meta = rec["_meta"]
    arr, pts_us, meta = decode_single_frame(Path(rec["path"]), frame_index, meta)
    bgr8, _ = ensure_bgr_uint8(arr, bit_depth=meta.bit_depth)
    ok, buf = cv2.imencode(".png", bgr8)
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encode error")
    return Response(content=buf.tobytes(), media_type="image/png", headers={"X-PTS-US": str(pts_us or 0)})


@app.post("/api/analyze/frame")
def api_analyze_frame(req: AnalyzeFrameReq) -> Dict[str, Any]:
    rec = MEDIA.get(req.media_id)
    meta = rec["_meta"]
    arr, pts_us, meta = decode_single_frame(Path(rec["path"]), req.frame_index, meta)
    return analyze_frame_alpr(
        arr,
        req.config,
        frame_index=req.frame_index,
        pts_us=pts_us,
        bit_depth=meta.bit_depth,
        source_sha256=meta.sha256,
        detector=DETECTOR,
        ocr_suite=OCR_SUITE,
    )


@app.post("/api/analyze/recompute-selection")
def api_recompute_selection(req: RecomputeSelectionReq) -> Dict[str, Any]:
    """Re-run rectification, fusion & OCR cleanly across an operator-curated subset of frames / manual bbox or corners."""
    rec = MEDIA.get(req.media_id)
    meta = rec["_meta"]
    items = []
    for fidx in req.frame_indices[:12]:
        arr, pts_us, _ = decode_single_frame(Path(rec["path"]), fidx, meta)
        bgr8, _ = ensure_bgr_uint8(arr, bit_depth=meta.bit_depth)
        det = None
        if req.bbox_xyxy:
            det = PlateDetectionRecord(
                plate_det_id=f"recomp_{fidx}",
                frame_index=fidx,
                pts_us=pts_us,
                bbox_xyxy=req.bbox_xyxy,
                raw_score=1.0,
                detector_id="manual_selection",
                detector_sha256="manual",
                proposal_source="manual_roi",
            )
        else:
            recs, _ = DETECTOR.detect_plates_in_frame(bgr8, req.config, frame_index=fidx, pts_us=pts_us)
            det = recs[0] if recs else None
        if det is not None:
            items.append({"frame_index": fidx, "pts_us": pts_us, "frame_bgr": bgr8, "detection": det})

    if not items:
        raise HTTPException(status_code=400, detail="No plate detections or manual ROI provided for selected frames.")
    obs = evaluate_plate_candidates(items, req.config, ocr_suite=OCR_SUITE, source_sha256=meta.sha256)
    return {"observation": obs.model_dump()}


@app.post("/api/jobs/submit")
def api_submit(req: SubmitJobReq) -> Dict[str, Any]:
    rec = MEDIA.get(req.media_id)
    jm = get_job_manager(RUNTIME_ROOT)
    return jm.submit_job(
        source_path=rec["path"],
        config=req.config,
        start_frame=req.start_frame,
        end_frame=req.end_frame,
        export_formats=req.export_formats,
    )


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> Dict[str, Any]:
    s = get_job_manager(RUNTIME_ROOT).get_summary(job_id)
    if not s:
        raise HTTPException(status_code=404, detail="Job not found")
    return s


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> Dict[str, Any]:
    s = get_job_manager(RUNTIME_ROOT).cancel_job(job_id)
    if not s:
        raise HTTPException(status_code=404, detail="Job not found")
    return s


@app.get("/api/jobs/{job_id}/result")
def api_job_result(job_id: str) -> Dict[str, Any]:
    res = get_job_manager(RUNTIME_ROOT).get_result(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Job result unavailable")
    return res


@app.post("/api/jobs/{job_id}/review")
def api_job_review(job_id: str, req: ReviewReq) -> Dict[str, Any]:
    obs = get_job_manager(RUNTIME_ROOT).save_operator_review(
        job_id,
        req.plate_observation_id,
        edited_text=req.edited_text,
        review_note=req.review_note,
        human_confirmed=req.human_confirmed,
        reviewer_id=req.reviewer_id,
    )
    if obs is None:
        raise HTTPException(status_code=404, detail="Observation or job not found")
    return {"observation": obs}


@app.get("/api/jobs/{job_id}/artifacts/{filename}")
def api_artifact(job_id: str, filename: str, request: Request) -> Response:
    s = get_job_manager(RUNTIME_ROOT).get_summary(job_id)
    if not s:
        raise HTTPException(status_code=404, detail="Job not found")
    jdir = Path(s["output_dir"]).resolve()
    target = (jdir / Path(filename).name).resolve()
    if not target.is_file() or jdir not in target.parents:
        raise HTTPException(status_code=404, detail="Artifact not found")
    mt, _ = mimetypes.guess_type(str(target))
    if target.suffix.lower() in (".mp4", ".mkv"):
        return _stream_range(target, request)
    return FileResponse(str(target), media_type=mt or "application/octet-stream", filename=target.name)


@app.post("/api/evaluate/metrics")
def api_eval(req: EvaluateReq) -> Dict[str, Any]:
    try:
        return evaluate_alpr_predictions(req.predictions, req.ground_truth, det_iou_threshold=req.det_iou_threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="m8_frontend")
