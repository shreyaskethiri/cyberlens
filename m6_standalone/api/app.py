"""FastAPI backend for Standalone M6 — Detail Restoration Workbench (port 8776)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from m6_standalone.alignment.registration import select_and_align_frames
from m6_standalone.blur_estimation.estimator import (
    blur_kernel_to_png_bytes,
    build_psf,
    estimate_blur_from_frame,
    search_best_kernel_via_consistency,
)
from m6_standalone.configs import load_m6_presets
from m6_standalone.core.types import (
    BlurKernelSpec,
    M6Context,
    M6OperationStepSpec,
    M6PipelineRecipe,
    ParameterSource,
)
from m6_standalone.fusion.multiframe import (
    fuse_multiframe_observations,
    super_resolve_multiframe_map,
)
from m6_standalone.inference.manager import get_inference_manager
from m6_standalone.metrics.analyzer import analyze_video_degradation, compare_before_after_m6
from m6_standalone.models.downloader import (
    download_model_weights,
    export_onnx_for_model,
    verify_all_models,
    verify_model_weights,
    write_manifest_json,
)
from m6_standalone.models.registry import get_model_catalog
from m6_standalone.operations import OPERATION_REGISTRY
from m6_standalone.pipeline.engine import DetailRestorationPipelineEngine
from m6_standalone.provenance.manifest import compute_file_sha256
from m6_standalone.video.io import (
    VideoMetadata,
    decode_frame_window,
    decode_single_frame,
    ensure_browser_h264_proxy,
    probe_video,
    sample_video_frames,
)
from m6_standalone.video.processor import process_video_with_recipe


M6_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = M6_ROOT.parent
WORKSPACE_DATA = M6_ROOT / "workspace_data"
UPLOADS_DIR = WORKSPACE_DATA / "uploads"
JOBS_DIR = WORKSPACE_DATA / "jobs"
PROXIES_DIR = WORKSPACE_DATA / "proxies"
FRONTEND_DIST = M6_ROOT / "frontend" / "dist"
for _d in (UPLOADS_DIR, JOBS_DIR, PROXIES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _encode_png_b64(arr: np.ndarray, bit_depth: int = 8) -> str:
    """Convert uint8/uint16 BGR/GRAY image cleanly into base64 PNG data URI for UI display."""
    if arr.dtype == np.uint16:
        maxv = float((1 << max(8, bit_depth)) - 1)
        u8 = np.clip(np.round(arr.astype(np.float32) * (255.0 / maxv)), 0, 255).astype(np.uint8)
    else:
        u8 = arr
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_heatmap_b64(mat: np.ndarray, *, colormap: int = cv2.COLORMAP_INFERNO, fixed_max: Optional[float] = None) -> str:
    """Encode 2D scalar float map (`support_map`, `residual_map`, `bootstrap_variance_map`) cleanly as PNG data URI."""
    arr = np.nan_to_num(mat.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hi = float(fixed_max) if fixed_max is not None else float(max(arr.max(), 1e-6))
    lo = 0.0
    norm = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, colormap)
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("Heatmap PNG encode failed.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _render_psf_and_mtf_charts(spec: BlurKernelSpec) -> Dict[str, Any]:
    """Generate both spatial PSF PNG and FFT log-MTF PNG + stats cleanly."""
    psf = build_psf(spec)
    kh, kw = psf.shape[:2]
    # Upscale spatial PSF clearly with NEAREST pixels so kernel geometry is crisp
    scale = max(8, 192 // max(kh, kw))
    pn = (psf / max(float(psf.max()), 1e-12) * 255.0).astype(np.uint8)
    psf_vis = cv2.resize(pn, (kw * scale, kh * scale), interpolation=cv2.INTER_NEAREST)
    psf_color = cv2.applyColorMap(psf_vis, cv2.COLORMAP_TURBO)

    # Compute 2D FFT MTF magnitude centered
    pad_n = 128
    padded = np.zeros((pad_n, pad_n), dtype=np.float32)
    padded[:kh, :kw] = psf
    padded = np.roll(np.roll(padded, -(kh // 2), axis=0), -(kw // 2), axis=1)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(padded)))
    mag_norm = np.clip(mag / max(float(mag.max()), 1e-8), 0.0, 1.0)
    mtf_u8 = np.clip(np.round(mag_norm * 255.0), 0, 255).astype(np.uint8)
    mtf_resized = cv2.resize(mtf_u8, (192, 192), interpolation=cv2.INTER_LINEAR)
    mtf_color = cv2.applyColorMap(mtf_resized, cv2.COLORMAP_VIRIDIS)

    # Compute effective -6dB cutoff frequency ratio
    center = pad_n // 2
    profile = mag_norm[center, center:]
    half_idx = next((i for i, v in enumerate(profile) if v < 0.5), len(profile) - 1)
    cutoff_ratio = round(half_idx / max(1, len(profile) - 1), 3)

    return {
        "psf_png_b64": _encode_png_b64(psf_color, 8),
        "mtf_png_b64": _encode_png_b64(mtf_color, 8),
        "kernel_size": [kh, kw],
        "energy_sum": round(float(psf.sum()), 6),
        "peak_value": round(float(psf.max()), 5),
        "mtf_half_cutoff_ratio": cutoff_ratio,
        "spec": spec.model_dump(),
    }


def _discover_samples() -> List[Dict[str, Any]]:
    search_dirs = [
        ("CYBERLENS Sample Media", PROJECT_ROOT / "sample_media"),
        ("M6 Local Samples", M6_ROOT / "sample_media"),
        ("M5 Test Clips (Read-Only)", PROJECT_ROOT / "m5_standalone" / "sample_media"),
    ]
    exts = {".mp4", ".avi", ".mkv", ".mov"}
    out: List[Dict[str, Any]] = []
    seen = set()
    for group, d in search_dirs:
        try:
            if not d.is_dir():
                continue
            files = sorted(d.glob("*"))
        except OSError:
            continue
        for p in files:
            try:
                if p.is_file() and p.suffix.lower() in exts and str(p) not in seen:
                    seen.add(str(p))
                    out.append({
                        "group": group,
                        "name": p.name,
                        "path": str(p),
                        "size_bytes": p.stat().st_size,
                        "ext": p.suffix.lower(),
                    })
            except OSError:
                continue
    return out


# ---------------------------------------------------------------------------
# In-memory Media & Job State Registry (persists job manifests cleanly on disk)
# ---------------------------------------------------------------------------

@dataclass
class MediaRecord:
    media_id: str
    path: str
    meta: VideoMetadata
    proxy_path: Optional[str] = None


@dataclass
class JobRecord:
    job_id: str
    media_id: str
    status: str  # QUEUED, RUNNING, COMPLETED, CANCELLED, FAILED
    created_at: str
    execution_mode: str
    progress: Dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    manifest: Optional[Dict[str, Any]] = None
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None


class M6BackendState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.media: Dict[str, MediaRecord] = {}
        self.jobs: Dict[str, JobRecord] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m6_worker")
        self._load_persisted_jobs()

    def _load_persisted_jobs(self) -> None:
        if not JOBS_DIR.is_dir():
            return
        for jd in sorted(JOBS_DIR.iterdir()):
            mpath = jd / "manifest.json"
            if jd.is_dir() and mpath.is_file():
                try:
                    man = json.loads(mpath.read_text(encoding="utf-8"))
                    jid = man.get("job_id") or jd.name
                    self.jobs[jid] = JobRecord(
                        job_id=jid,
                        media_id="persisted",
                        status="COMPLETED",
                        created_at=str(man.get("created_at_utc", "")),
                        execution_mode=str(man.get("execution_mode", "full_video")),
                        progress={"percent": 100.0, "processed_frames": man.get("processed_frames", 0)},
                        manifest=man,
                        artifacts=list(man.get("artifacts", [])),
                        metrics_summary=dict(man.get("metrics_summary", {})),
                        warnings=list(man.get("warnings", [])),
                    )
                except Exception:
                    pass

    def register_media(self, path: Path) -> MediaRecord:
        p = Path(path).resolve()
        meta = probe_video(p)
        mid = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:12]
        with self.lock:
            if mid in self.media and self.media[mid].meta.sha256 == meta.sha256:
                return self.media[mid]
            rec = MediaRecord(media_id=mid, path=str(p), meta=meta)
            self.media[mid] = rec
            return rec

    def get_media(self, media_id: str) -> MediaRecord:
        with self.lock:
            if media_id not in self.media:
                raise HTTPException(status_code=404, detail=f"Media '{media_id}' not loaded.")
            return self.media[media_id]


STATE = M6BackendState()


# ---------------------------------------------------------------------------
# FastAPI Request / Response Schemas
# ---------------------------------------------------------------------------

class OpenLocalRequest(BaseModel):
    path: str


class StepSpecIn(BaseModel):
    step_id: Optional[str] = None
    operation: str
    params: Dict[str, Any] = Field(default_factory=dict)
    param_source: str = "manual"
    enabled: bool = True
    runtime: Optional[str] = None
    device: Optional[str] = None
    tile_size: Optional[int] = None


class ROIBoxIn(BaseModel):
    x: int
    y: int
    w: int
    h: int


class AnalyzeRequest(BaseModel):
    media_id: str
    frame_index: Optional[int] = None
    max_samples: int = 8
    allow_ai: bool = True


class BlurEstimateRequest(BaseModel):
    media_id: str
    frame_index: int = 0
    roi: Optional[ROIBoxIn] = None
    search_consistency: bool = False


class PSFVisualizeRequest(BaseModel):
    blur_type: str = "gaussian"
    kernel_size: int = 7
    sigma: float = 1.6
    defocus_radius: float = 3.0
    motion_length: float = 11.0
    motion_angle_deg: float = 0.0


class PreviewRequest(BaseModel):
    media_id: str
    frame_index: int = 0
    roi: Optional[ROIBoxIn] = None
    steps: List[StepSpecIn]
    watermark_lead_outputs: bool = True
    apply_consistency_gate: bool = True
    blur_kernel_hint: Optional[PSFVisualizeRequest] = None


class MultiFrameInspectRequest(BaseModel):
    media_id: str
    frame_index: int = 0
    window_radius: int = 4
    mode: str = "multiframe_sr"  # multiframe_fusion | multiframe_sr
    alignment_method: str = "phase_correlation"
    fusion_method: str = "robust_huber"
    scale_factor: int = 2
    iterations: int = 12
    tv_reg: float = 0.015
    occlusion_threshold: float = 0.08
    max_residual: float = 0.14
    require_diversity: bool = True
    roi: Optional[ROIBoxIn] = None
    blur_kernel: Optional[PSFVisualizeRequest] = None


class JobSubmitRequest(BaseModel):
    media_id: str
    execution_mode: str = "range_process"  # range_process | full_video | temporal_preview | region_preview
    start_frame: int = 0
    end_frame: Optional[int] = None
    roi: Optional[ROIBoxIn] = None
    steps: List[StepSpecIn]
    export_formats: List[str] = Field(default_factory=lambda: ["h264_mp4"])
    watermark_lead_outputs: bool = True
    case_id: Optional[str] = None
    evidence_id: Optional[str] = None


class ModelActionRequest(BaseModel):
    action: str  # verify | download | export_onnx | warmup | unload
    runtime: str = "auto"
    device: str = "cpu"


def _to_recipe(steps_in: List[StepSpecIn], watermark: bool = True) -> M6PipelineRecipe:
    steps = []
    for idx, s in enumerate(steps_in):
        raw_ps = (s.param_source or "").lower()
        if raw_ps == "auto_estimated":
            ps = ParameterSource.AUTO_ESTIMATED
        elif raw_ps == "external_m4_m7":
            ps = ParameterSource.EXTERNAL_M4_M7
        elif raw_ps == "default":
            ps = ParameterSource.DEFAULT
        else:
            ps = ParameterSource.OPERATOR_SET
        steps.append(
            M6OperationStepSpec(
                step_id=s.step_id or f"step_{idx+1}",
                operation=s.operation,
                params=dict(s.params or {}),
                param_source=ps,
                enabled=s.enabled,
                runtime=s.runtime,
                device=s.device,
                tile_size=s.tile_size,
            )
        )
    return M6PipelineRecipe(steps=steps, watermark_lead_outputs=watermark)


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PS-09 M6 Standalone Detail Restoration Workbench API",
    version="1.0.0",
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
    return {
        "status": "ok",
        "module": "M6_DETAIL_RESTORATION",
        "operating_mode": "STANDALONE_DEVELOPMENT",
        "port": 8776,
        "operations_count": len(OPERATION_REGISTRY.list_catalog()),
        "models_count": len(get_model_catalog()),
        "loaded_models": mgr.get_loaded_summary(),
        "device_capabilities": mgr.get_device_capabilities(),
    }


@app.get("/api/samples")
def api_samples() -> Dict[str, Any]:
    return {"samples": _discover_samples()}


@app.get("/api/operations")
def api_operations() -> Dict[str, Any]:
    return {
        "operations": OPERATION_REGISTRY.list_catalog(),
        "presets": load_m6_presets(),
        "categories": [
            {"id": "sharpening", "label": "9.1 Classical Sharpening (Evidentiary)"},
            {"id": "deconvolution", "label": "9.2–9.5 Classical Deblur & Deconvolution (Evidentiary)"},
            {"id": "compression", "label": "10 Compression Restoration (Evidentiary)"},
            {"id": "upscaling_classical", "label": "12.1 Traditional Upscaling (Evidentiary)"},
            {"id": "multiframe_fusion", "label": "13 Multi-Frame Fusion & MAP SR (Evidentiary)"},
            {"id": "ai_deblurring", "label": "11 AI Deblurring (LEAD)"},
            {"id": "ai_compression", "label": "10.3 AI Compression Artifact Removal (LEAD)"},
            {"id": "ai_super_resolution", "label": "12.2–12.3 AI Super-Resolution (LEAD)"},
            {"id": "ai_video_sr", "label": "14 AI Temporal Video SR (LEAD)"},
        ],
    }


@app.get("/api/models")
def api_models() -> Dict[str, Any]:
    ver = verify_all_models()
    cat = get_model_catalog()
    for item in cat:
        v = ver.get(item["model_id"], {})
        item["verification"] = v
    return {"models": cat, "loaded": get_inference_manager().get_loaded_summary()}


@app.post("/api/models/{model_id}/action")
def api_model_action(model_id: str, req: ModelActionRequest) -> Dict[str, Any]:
    act = req.action.lower()
    mgr = get_inference_manager()
    try:
        if act == "verify":
            return {"result": verify_model_weights(model_id)}
        if act == "download":
            r = download_model_weights(model_id, force=False)
            write_manifest_json()
            return {"result": r}
        if act == "export_onnx":
            r = export_onnx_for_model(model_id)
            write_manifest_json()
            return {"result": r}
        if act == "warmup":
            h = mgr.load_model(model_id, runtime=req.runtime, device=req.device)
            return {"result": {"loaded": True, "runtime": h.runtime, "device": h.device, "sha256": h.weights_sha256}}
        if act == "unload":
            n = mgr.unload_model(model_id)
            return {"result": {"unloaded": n}}
        raise HTTPException(status_code=400, detail=f"Unknown model action '{req.action}'")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/media/open")
def api_media_open(req: OpenLocalRequest) -> Dict[str, Any]:
    p = Path(req.path)
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    rec = STATE.register_media(p)
    m = rec.meta.to_dict()
    browser_ok = rec.meta.codec in ("h264",) and rec.meta.bit_depth == 8 and rec.meta.container.startswith("mov,mp4")
    return {
        "media_id": rec.media_id,
        "metadata": m,
        "browser_playable_native": browser_ok,
        "high_bit_depth_notice": (
            f"Source is {rec.meta.bit_depth}-bit ({rec.meta.pix_fmt}); native precision preserved in M6 pipeline & H.265/FFV1 exports."
            if rec.meta.bit_depth > 8
            else None
        ),
    }


@app.post("/api/media/upload")
async def api_media_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    uid = uuid.uuid4().hex[:10]
    safe_name = Path(file.filename or "upload.mp4").name
    dest = UPLOADS_DIR / uid / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    rec = STATE.register_media(dest)
    m = rec.meta.to_dict()
    browser_ok = rec.meta.codec in ("h264",) and rec.meta.bit_depth == 8 and rec.meta.container.startswith("mov,mp4")
    return {
        "media_id": rec.media_id,
        "metadata": m,
        "browser_playable_native": browser_ok,
        "high_bit_depth_notice": (
            f"Source is {rec.meta.bit_depth}-bit ({rec.meta.pix_fmt}); native precision preserved cleanly."
            if rec.meta.bit_depth > 8
            else None
        ),
    }


@app.post("/api/media/{media_id}/proxy")
def api_media_proxy(media_id: str) -> Dict[str, Any]:
    rec = STATE.get_media(media_id)
    proxy_path = PROXIES_DIR / f"{media_id}_h264_proxy.mp4"
    res = ensure_browser_h264_proxy(Path(rec.path), proxy_path, meta=rec.meta)
    rec.proxy_path = str(proxy_path)
    return {"media_id": media_id, **res}


def _serve_range_file(path: Path, request: Request, media_type: Optional[str] = None) -> Response:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    file_size = path.stat().st_size
    mt = media_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=mt, filename=path.name)

    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit.lower() != "bytes":
            raise ValueError()
        s_str, e_str = rng.split("-", 1)
        start = int(s_str) if s_str else 0
        end = int(e_str) if e_str else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start < 0:
            raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable")
    except ValueError:
        raise HTTPException(status_code=416, detail="Invalid Range Header")

    length = end - start + 1

    def _iter_chunks():
        with open(path, "rb") as fh:
            fh.seek(start)
            rem = length
            while rem > 0:
                chunk = fh.read(min(262144, rem))
                if not chunk:
                    break
                rem -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
    }
    return StreamingResponse(_iter_chunks(), status_code=206, media_type=mt, headers=headers)


@app.get("/api/media/{media_id}/stream")
def api_media_stream(media_id: str, request: Request, proxy: int = Query(0)) -> Response:
    rec = STATE.get_media(media_id)
    target = Path(rec.proxy_path) if (proxy and rec.proxy_path and Path(rec.proxy_path).is_file()) else Path(rec.path)
    return _serve_range_file(target, request, media_type="video/mp4" if target.suffix.lower() == ".mp4" else None)


@app.get("/api/media/{media_id}/frame/{frame_index}")
def api_media_frame(media_id: str, frame_index: int) -> Response:
    rec = STATE.get_media(media_id)
    arr, fmt, pts_us = decode_single_frame(Path(rec.path), frame_index, meta=rec.meta)
    if arr.dtype == np.uint16:
        maxv = float((1 << max(8, fmt.bit_depth)) - 1)
        u8 = np.clip(np.round(arr.astype(np.float32) * (255.0 / maxv)), 0, 255).astype(np.uint8)
    else:
        u8 = arr
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encode error")
    return Response(
        content=buf.tobytes(),
        media_type="image/png",
        headers={
            "X-Frame-Index": str(frame_index),
            "X-Bit-Depth": str(fmt.bit_depth),
            "X-Width": str(fmt.width),
            "X-Height": str(fmt.height),
            "X-PTS-Us": str(pts_us if pts_us is not None else ""),
        },
    )


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    rec = STATE.get_media(req.media_id)
    if req.frame_index is not None:
        arr, fmt, _ = decode_single_frame(Path(rec.path), req.frame_index, meta=rec.meta)
        res = analyze_video_degradation([arr], fmt, frame_indices=[req.frame_index], allow_ai_recommendation=req.allow_ai)
    else:
        idxs, frames, meta = sample_video_frames(Path(rec.path), max_samples=max(2, min(16, req.max_samples)), meta=rec.meta)
        res = analyze_video_degradation(frames, meta.to_format_info(), frame_indices=idxs, allow_ai_recommendation=req.allow_ai)
    return {"media_id": req.media_id, **res}


@app.post("/api/blur/estimate")
def api_blur_estimate(req: BlurEstimateRequest) -> Dict[str, Any]:
    rec = STATE.get_media(req.media_id)
    arr, fmt, _ = decode_single_frame(Path(rec.path), req.frame_index, meta=rec.meta)
    roi_tuple = (req.roi.x, req.roi.y, req.roi.w, req.roi.h) if req.roi else None
    est = estimate_blur_from_frame(arr, fmt, roi=roi_tuple)
    search_res = None
    if req.search_consistency:
        search_res = search_best_kernel_via_consistency(arr, fmt, roi=roi_tuple)
    rec_k = BlurKernelSpec(**est["recommended_kernel"])
    psf_charts = _render_psf_and_mtf_charts(rec_k)
    return {
        "media_id": req.media_id,
        "frame_index": req.frame_index,
        "blur_analysis": est,
        "consistency_kernel_search": search_res,
        "psf_visualization": psf_charts,
    }


@app.post("/api/psf/visualize")
def api_psf_visualize(req: PSFVisualizeRequest) -> Dict[str, Any]:
    spec = BlurKernelSpec(
        blur_type=req.blur_type,  # type: ignore[arg-type]
        kernel_size=max(3, int(req.kernel_size) | 1),
        sigma=float(req.sigma),
        defocus_radius=float(req.defocus_radius),
        motion_length=float(req.motion_length),
        motion_angle_deg=float(req.motion_angle_deg),
    )
    return _render_psf_and_mtf_charts(spec)


@app.post("/api/preview/frame")
def api_preview_frame(req: PreviewRequest) -> Dict[str, Any]:
    rec = STATE.get_media(req.media_id)
    recipe = _to_recipe(req.steps, watermark=req.watermark_lead_outputs)
    engine = DetailRestorationPipelineEngine()
    plan = engine.inspect_recipe(recipe)

    roi_tuple = (req.roi.x, req.roi.y, req.roi.w, req.roi.h) if req.roi else None
    p_src = Path(rec.path)
    if plan["requires_temporal_window"]:
        w_rad = 4
        for s in recipe.steps:
            if s.enabled and OPERATION_REGISTRY.get(s.operation).is_temporal:
                w_rad = max(w_rad if s.operation != "ai_vsr_basicvsr_plusplus" else 2, int(s.params.get("window_radius", 2)))
        w_rad = min(w_rad, 6)
        _, _, frames, rel_c, fmt = decode_frame_window(p_src, req.frame_index, radius=w_rad, meta=rec.meta)
        center_arr = frames[rel_c]
        neighbors = frames
        center_idx = rel_c
    else:
        center_arr, fmt, _ = decode_single_frame(p_src, req.frame_index, meta=rec.meta)
        neighbors = None
        center_idx = 0

    bk_hint = None
    if req.blur_kernel_hint is not None:
        bk_hint = BlurKernelSpec(
            blur_type=req.blur_kernel_hint.blur_type,  # type: ignore[arg-type]
            kernel_size=max(3, int(req.blur_kernel_hint.kernel_size) | 1),
            sigma=float(req.blur_kernel_hint.sigma),
            defocus_radius=float(req.blur_kernel_hint.defocus_radius),
            motion_length=float(req.blur_kernel_hint.motion_length),
            motion_angle_deg=float(req.blur_kernel_hint.motion_angle_deg),
        )

    try:
        res = engine.run_frame(
            center_arr,
            recipe,
            fmt=fmt,
            ctx=M6Context(frame_index=req.frame_index),
            neighbor_frames=neighbors,
            center_index=center_idx,
            roi=roi_tuple,
            blur_kernel_hint=bk_hint,
            apply_consistency_gate=req.apply_consistency_gate,
            apply_watermark_if_lead=req.watermark_lead_outputs,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    out_arr = res["output_frame"]
    raw_compare = res["input_crop"] if (roi_tuple is not None and not res["roi_stitched_to_canvas"]) else center_arr
    cmp = compare_before_after_m6(
        raw_compare,
        out_arr,
        fmt_before=fmt.model_copy(update={"width": raw_compare.shape[1], "height": raw_compare.shape[0]}),
        blur_kernel=BlurKernelSpec(**res["blur_kernel_used"]) if res["blur_kernel_used"] else bk_hint,
        effective_tier=res["effective_tier"],
    )
    return {
        "media_id": req.media_id,
        "source_frame_index": int(req.frame_index),
        "raw_png_b64": _encode_png_b64(raw_compare, fmt.bit_depth),
        "restored_png_b64": _encode_png_b64(out_arr, fmt.bit_depth),
        "raw_width": int(raw_compare.shape[1]),
        "raw_height": int(raw_compare.shape[0]),
        "output_width": res["output_width"],
        "output_height": res["output_height"],
        "scale_factor": res["scale_factor"],
        "roi_applied": res["roi_applied"],
        "roi_stitched_to_canvas": res["roi_stitched_to_canvas"],
        "effective_tier": res["effective_tier"],
        "effective_determinism": res["effective_determinism"],
        "effective_provenance": res["effective_provenance"],
        "is_ir_monochrome": res["is_ir_monochrome"],
        "watermark_applied": res["watermark_applied"],
        "blur_kernel_used": res["blur_kernel_used"],
        "step_records": res["step_records"],
        "ai_models_used": res["ai_models_used"],
        "contributors": res["contributors"],
        "multiframe_summary": res["multiframe_summary"],
        "consistency": res["consistency"] or cmp["consistency"],
        "metrics_compare": cmp,
        "warnings": list(dict.fromkeys(res["warnings"] + cmp.get("warnings", []))),
        "elapsed_ms": res["elapsed_ms"],
    }


@app.post("/api/multiframe/inspect")
def api_multiframe_inspect(req: MultiFrameInspectRequest) -> Dict[str, Any]:
    """Section H: Multi-Frame Restoration Lab returning alignment table + support, residual & bootstrap maps."""
    rec = STATE.get_media(req.media_id)
    rad = max(1, min(10, int(req.window_radius)))
    idxs, pts_list, frames, rel_c, fmt = decode_frame_window(Path(rec.path), req.frame_index, radius=rad, meta=rec.meta)

    if req.roi is not None:
        from m6_standalone.core.color import extract_roi
        roi_t = (req.roi.x, req.roi.y, req.roi.w, req.roi.h)
        frames = [extract_roi(f, roi_t)[0] for f in frames]
        fmt = fmt.model_copy(update={"width": frames[rel_c].shape[1], "height": frames[rel_c].shape[0]})

    bk = None
    if req.blur_kernel is not None:
        bk = BlurKernelSpec(
            blur_type=req.blur_kernel.blur_type,  # type: ignore[arg-type]
            kernel_size=max(3, int(req.blur_kernel.kernel_size) | 1),
            sigma=float(req.blur_kernel.sigma),
            defocus_radius=float(req.blur_kernel.defocus_radius),
            motion_length=float(req.blur_kernel.motion_length),
            motion_angle_deg=float(req.blur_kernel.motion_angle_deg),
        )

    ref_arr = frames[rel_c]
    if req.mode == "multiframe_fusion":
        out = fuse_multiframe_observations(
            frames,
            rel_c,
            fmt,
            method=req.fusion_method,
            alignment_method=req.alignment_method,
            frame_indices=idxs,
            pts_list=pts_list,
            occlusion_threshold=req.occlusion_threshold,
            max_residual=req.max_residual,
        )
        res_arr = out["fused_frame"]
        return {
            "media_id": req.media_id,
            "source_frame_index": int(req.frame_index),
            "mode": "multiframe_fusion",
            "verdict": out["verdict"],
            "raw_png_b64": _encode_png_b64(ref_arr, fmt.bit_depth),
            "restored_png_b64": _encode_png_b64(res_arr, fmt.bit_depth),
            "support_map_png_b64": _encode_heatmap_b64(out["support_map"], colormap=cv2.COLORMAP_VIRIDIS),
            "uncertainty_map_png_b64": _encode_heatmap_b64(out["uncertainty_map"], colormap=cv2.COLORMAP_INFERNO),
            "residual_map_png_b64": None,
            "bootstrap_map_png_b64": None,
            "contributors": out["contributors"],
            "summary": out["summary"],
            "warnings": out["warnings"],
        }

    out_sr = super_resolve_multiframe_map(
        frames,
        rel_c,
        fmt,
        scale_factor=max(2, min(4, int(req.scale_factor))),
        iterations=max(2, min(30, int(req.iterations))),
        tv_reg=float(req.tv_reg),
        blur_kernel=bk,
        alignment_method=req.alignment_method,
        frame_indices=idxs,
        pts_list=pts_list,
        compute_bootstrap=True,
        require_diversity=req.require_diversity,
    )
    res_sr = out_sr["sr_frame"]
    return {
        "media_id": req.media_id,
        "source_frame_index": int(req.frame_index),
        "mode": "multiframe_sr",
        "verdict": out_sr["verdict"],
        "scale_factor": out_sr["scale_factor"],
        "output_width": int(res_sr.shape[1]),
        "output_height": int(res_sr.shape[0]),
        "raw_png_b64": _encode_png_b64(ref_arr, fmt.bit_depth),
        "restored_png_b64": _encode_png_b64(res_sr, fmt.bit_depth),
        "support_map_png_b64": _encode_heatmap_b64(out_sr["support_map"], colormap=cv2.COLORMAP_VIRIDIS),
        "residual_map_png_b64": _encode_heatmap_b64(out_sr["residual_map"], colormap=cv2.COLORMAP_INFERNO),
        "bootstrap_map_png_b64": _encode_heatmap_b64(out_sr["bootstrap_variance_map"], colormap=cv2.COLORMAP_PLASMA),
        "contributors": out_sr["contributors"],
        "summary": out_sr["summary"],
        "warnings": out_sr["warnings"],
    }


def _run_job_worker(job: JobRecord, media_path: Path, req: JobSubmitRequest, recipe: M6PipelineRecipe) -> None:
    try:
        with STATE.lock:
            job.status = "RUNNING"
        out_dir = JOBS_DIR / job.job_id
        roi_t = (req.roi.x, req.roi.y, req.roi.w, req.roi.h) if req.roi else None

        def _pcb(p: Dict[str, Any]) -> None:
            with STATE.lock:
                job.progress = dict(p)

        res = process_video_with_recipe(
            job_id=job.job_id,
            input_path=media_path,
            output_dir=out_dir,
            recipe=recipe,
            export_formats=req.export_formats,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            execution_mode=req.execution_mode,
            roi=roi_t,
            case_id=req.case_id,
            evidence_id=req.evidence_id,
            progress_cb=_pcb,
            cancel_check=job.cancel_event.is_set,
        )
        with STATE.lock:
            job.status = res["status"]
            job.manifest = res["manifest"]
            job.artifacts = res["artifacts"]
            job.metrics_summary = res["metrics_summary"]
            job.warnings = res["warnings"]
            job.progress = {
                "percent": 100.0 if res["status"] == "COMPLETED" else job.progress.get("percent", 0.0),
                "processed_frames": res["processed_frames"],
                "output_width": res["output_width"],
                "output_height": res["output_height"],
                "scale_factor": res["scale_factor"],
            }
    except Exception as exc:
        with STATE.lock:
            job.status = "FAILED"
            job.error = str(exc)


@app.post("/api/jobs")
def api_submit_job(req: JobSubmitRequest) -> Dict[str, Any]:
    rec = STATE.get_media(req.media_id)
    recipe = _to_recipe(req.steps, watermark=req.watermark_lead_outputs)
    jid = f"m6_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job = JobRecord(
        job_id=jid,
        media_id=req.media_id,
        status="QUEUED",
        created_at=datetime.now(timezone.utc).isoformat(),
        execution_mode=req.execution_mode,
        progress={"percent": 0.0, "processed_frames": 0},
    )
    with STATE.lock:
        STATE.jobs[jid] = job
    STATE.executor.submit(_run_job_worker, job, Path(rec.path), req, recipe)
    return {"job_id": jid, "status": "QUEUED"}


@app.get("/api/jobs")
def api_list_jobs() -> Dict[str, Any]:
    with STATE.lock:
        items = []
        for j in sorted(STATE.jobs.values(), key=lambda x: x.created_at, reverse=True):
            items.append({
                "job_id": j.job_id,
                "media_id": j.media_id,
                "status": j.status,
                "created_at": j.created_at,
                "execution_mode": j.execution_mode,
                "progress": j.progress,
                "effective_tier": j.manifest.get("effective_tier") if j.manifest else None,
                "effective_determinism": j.manifest.get("effective_determinism") if j.manifest else None,
                "scale_factor": j.manifest.get("scale_factor") if j.manifest else None,
                "output_dimensions": j.manifest.get("output_dimensions") if j.manifest else None,
                "artifacts": j.artifacts,
                "metrics_summary": j.metrics_summary,
                "warnings": j.warnings[:5],
                "error": j.error,
            })
        return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> Dict[str, Any]:
    with STATE.lock:
        if job_id not in STATE.jobs:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        j = STATE.jobs[job_id]
        return {
            "job_id": j.job_id,
            "media_id": j.media_id,
            "status": j.status,
            "created_at": j.created_at,
            "execution_mode": j.execution_mode,
            "progress": j.progress,
            "manifest": j.manifest,
            "artifacts": j.artifacts,
            "metrics_summary": j.metrics_summary,
            "warnings": j.warnings,
            "error": j.error,
        }


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> Dict[str, Any]:
    with STATE.lock:
        if job_id not in STATE.jobs:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        STATE.jobs[job_id].cancel_event.set()
        return {"job_id": job_id, "cancel_requested": True}


@app.get("/api/jobs/{job_id}/artifacts/{filename}")
def api_get_artifact(job_id: str, filename: str, request: Request) -> Response:
    safe_name = Path(filename).name
    p = (JOBS_DIR / job_id / safe_name).resolve()
    if not str(p).startswith(str((JOBS_DIR / job_id).resolve())) or not p.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{safe_name}' not found")
    if p.suffix.lower() in (".mp4", ".mkv"):
        return _serve_range_file(p, request, media_type="video/mp4" if p.suffix.lower() == ".mp4" else "video/x-matroska")
    return FileResponse(p, filename=safe_name)


# Mount built React static bundle if present
if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="m6_assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        cand = FRONTEND_DIST / full_path
        if full_path and cand.is_file():
            return FileResponse(cand)
        idx = FRONTEND_DIST / "index.html"
        if idx.is_file():
            return FileResponse(idx)
        return JSONResponse({"detail": "M6 frontend dist index.html not built yet."}, status_code=404)
