"""Standalone FastAPI server for M5 Photometric Restoration + static Vite UI hosting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional
import uuid
import zipfile

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

# Ensure all classical + AI ops are registered
import m5_standalone.inference.runners  # noqa: F401
from m5_standalone.api.schemas import (
    AnalyzeRequest,
    CreateJobRequest,
    EngineConfigRequest,
    ModelActionRequest,
    OpenLocalVideoRequest,
    PreviewRequest,
    RecipeModel,
    SavePresetRequest,
)
from m5_standalone.core.types import (
    OperationStepSpec,
    ParameterSource,
    PipelineRecipe,
)
from m5_standalone.inference.manager import get_inference_manager
from m5_standalone.metrics.analyzer import analyze_video_sample
from m5_standalone.models.downloader import verify_all_models, verify_model_weights
from m5_standalone.models.registry import list_model_specs
from m5_standalone.operations.registry import OPERATION_REGISTRY
from m5_standalone.pipeline.engine import load_builtin_presets
from m5_standalone.video.io import (
    decode_single_frame,
    ensure_browser_h264_proxy,
    probe_video,
    sample_video_frames,
)
from m5_standalone.video.processor import JobCancelledError, VideoEnhancementRunner


M5_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = M5_ROOT.parent
WORKSPACE_DIR = M5_ROOT / "workspace_data"
UPLOAD_DIR = WORKSPACE_DIR / "uploads"
PROXY_DIR = WORKSPACE_DIR / "proxies"
JOBS_DIR = WORKSPACE_DIR / "jobs"
USER_PRESETS_PATH = WORKSPACE_DIR / "user_presets.json"
JOBS_INDEX_PATH = WORKSPACE_DIR / "jobs_index.json"
FRONTEND_DIST = M5_ROOT / "frontend" / "dist"


def _recipe_from_model(m: RecipeModel) -> PipelineRecipe:
    steps = [
        OperationStepSpec(
            step_id=s.step_id,
            operation=s.operation,
            enabled=s.enabled,
            params=dict(s.params),
            param_source=ParameterSource(s.param_source) if s.param_source in {e.value for e in ParameterSource} else ParameterSource.OPERATOR_SET,
            operator_reason=s.operator_reason,
            roi=tuple(s.roi) if s.roi is not None else None,
            runtime=s.runtime,
            device=s.device,
        )
        for s in m.steps
    ]
    return PipelineRecipe(
        recipe_id=m.recipe_id,
        name=m.name,
        steps=steps,
        temporal_consistency_enabled=m.temporal_consistency_enabled,
        preserve_bit_depth=m.preserve_bit_depth,
        allow_lead_operations=m.allow_lead_operations,
        watermark_lead_outputs=m.watermark_lead_outputs,
        ir_policy=m.ir_policy,
    )


def _frame_to_png_bytes(arr) -> bytes:
    if arr.dtype == "uint16" or str(arr.dtype) == "uint16":
        max_v = int(arr.max()) if arr.size > 0 else 65535
        shift = 6 if max_v <= 1023 else (4 if max_v <= 4095 else 8)
        arr8 = (arr >> shift).clip(0, 255).astype("uint8")
    elif str(arr.dtype) == "float32":
        arr8 = (arr * 255.0).clip(0, 255).astype("uint8")
    else:
        arr8 = arr
    ok, buf = cv2.imencode(".png", arr8)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


def _discover_sample_videos() -> List[Dict[str, Any]]:
    candidates: List[Path] = []
    search_dirs = [
        REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4",
        REPO_ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_generated_v2",
        REPO_ROOT / "reports" / "m5_demo_outputs",
    ]
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.mp4")):
                candidates.append(p)
    out: List[Dict[str, Any]] = []
    for p in candidates[:20]:
        out.append({
            "name": p.name,
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "group": p.parent.name,
        })
    return out


class M5ServerState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        PROXY_DIR.mkdir(parents=True, exist_ok=True)
        JOBS_DIR.mkdir(parents=True, exist_ok=True)

        self.videos: Dict[str, Dict[str, Any]] = {}
        self.analyses: Dict[str, Dict[str, Any]] = {}
        self.previews: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.cancel_events: Dict[str, threading.Event] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m5-video-worker")
        self._load_persisted_jobs()

    def _load_persisted_jobs(self) -> None:
        if JOBS_INDEX_PATH.is_file():
            try:
                data = json.loads(JOBS_INDEX_PATH.read_text(encoding="utf-8"))
                for j in data:
                    jid = j.get("job_id")
                    if jid:
                        if j.get("status") == "RUNNING":
                            j["status"] = "INTERRUPTED"
                        self.jobs[jid] = j
            except Exception:
                pass

    def _persist_jobs(self) -> None:
        with self.lock:
            serializable = []
            for j in self.jobs.values():
                # Strip heavy manifest/histograms from index list; keep paths
                copy_j = {k: v for k, v in j.items() if k not in ("manifest",)}
                serializable.append(copy_j)
            JOBS_INDEX_PATH.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def register_video(self, path: Path, display_name: Optional[str] = None) -> Dict[str, Any]:
        meta = probe_video(path)
        vid_id = f"vid_{meta.sha256[:12]}"
        # Generate H.264 browser viewing proxy automatically if codec/pix_fmt is not natively browser-playable
        stream_path = Path(meta.path)
        proxy_used = False
        needs_proxy = (
            meta.codec.lower() not in ("h264",)
            or meta.bit_depth > 8
            or "10" in meta.pix_fmt.lower()
            or stream_path.suffix.lower() != ".mp4"
        )
        if needs_proxy:
            proxy_p = PROXY_DIR / f"{vid_id}_proxy.mp4"
            ensure_browser_h264_proxy(stream_path, proxy_p, meta=meta)
            stream_path = proxy_p
            proxy_used = True

        rec = {
            "video_id": vid_id,
            "display_name": display_name or Path(meta.path).name,
            "metadata": meta.to_dict(),
            "stream_path": str(stream_path),
            "proxy_used": proxy_used,
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.lock:
            self.videos[vid_id] = rec
        return rec


def _range_file_response(file_path: Path, request: Request, media_type: str = "video/mp4"):
    """Serve MP4/MKV with full HTTP 206 byte-range seeking support for browser video scrubbers."""
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Stream file missing: {file_path}")
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path=str(file_path), media_type=media_type, filename=file_path.name)

    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit.lower() != "bytes":
            raise ValueError("Unsupported unit")
        s_str, e_str = rng.split("-", 1)
        start = int(s_str) if s_str else 0
        end = int(e_str) if e_str else file_size - 1
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    start = max(0, min(start, file_size - 1))
    end = max(start, min(end, file_size - 1))
    chunk_len = (end - start) + 1

    def _iter_file():
        with open(file_path, "rb") as fp:
            fp.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fp.read(min(65536, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(_iter_file(), status_code=206, headers=headers, media_type=media_type)


def create_app() -> FastAPI:
    app = FastAPI(title="PS-09 M5 Photometric Restoration Standalone API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    state = M5ServerState()
    runner = VideoEnhancementRunner()

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "module": "M5_PHOTOMETRIC_RESTORATION",
            "mode": "STANDALONE_DEVELOPMENT",
            "hardware": get_inference_manager().detect_hardware(),
            "operation_count": len(OPERATION_REGISTRY.list_catalog()),
        }

    @app.get("/api/operations")
    def get_operations() -> Dict[str, Any]:
        return {"operations": OPERATION_REGISTRY.list_catalog()}

    @app.get("/api/presets")
    def get_presets() -> Dict[str, Any]:
        presets = load_builtin_presets()
        if USER_PRESETS_PATH.is_file():
            try:
                user_list = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
                presets.extend(user_list)
            except Exception:
                pass
        return {"presets": presets}

    @app.post("/api/presets")
    def save_preset(req: SavePresetRequest) -> Dict[str, Any]:
        user_list: List[Dict[str, Any]] = []
        if USER_PRESETS_PATH.is_file():
            try:
                user_list = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
            except Exception:
                user_list = []
        entry = req.model_dump()
        user_list = [p for p in user_list if p.get("recipe_id") != req.recipe_id]
        user_list.append(entry)
        USER_PRESETS_PATH.write_text(json.dumps(user_list, indent=2), encoding="utf-8")
        return {"saved": entry}

    @app.get("/api/models")
    def get_models() -> Dict[str, Any]:
        mgr = get_inference_manager()
        ver = verify_all_models()
        specs = list_model_specs()
        for s in specs:
            s["verification"] = ver.get(s["model_id"], {})
        return {
            "models": specs,
            "loaded": mgr.list_loaded(),
            "hardware": mgr.detect_hardware(),
        }

    @app.post("/api/models/{model_id}/verify")
    def verify_single_model(model_id: str) -> Dict[str, Any]:
        try:
            return verify_model_weights(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/models/{model_id}/load")
    def load_single_model(model_id: str, req: ModelActionRequest) -> Dict[str, Any]:
        try:
            entry = get_inference_manager().load_model(model_id, runtime=req.runtime, device=req.device)
            return {
                "status": "LOADED",
                "model_id": entry.model_id,
                "runtime": entry.runtime,
                "device": entry.device,
                "weights_sha256": entry.weights_sha256,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/models/{model_id}/unload")
    def unload_single_model(model_id: str) -> Dict[str, Any]:
        removed = get_inference_manager().unload_model(model_id)
        return {"status": "UNLOADED", "removed_instances": removed}

    @app.post("/api/engine/config")
    def configure_engine(req: EngineConfigRequest) -> Dict[str, Any]:
        mgr = get_inference_manager()
        if req.max_loaded_models is not None:
            mgr.max_loaded_models = req.max_loaded_models
        if req.cpu_threads is not None:
            mgr.cpu_threads = req.cpu_threads
        return {"hardware": mgr.detect_hardware()}

    @app.get("/api/videos/samples")
    def list_samples() -> Dict[str, Any]:
        return {"samples": _discover_sample_videos()}

    @app.post("/api/videos/open-local")
    def open_local_video(req: OpenLocalVideoRequest) -> Dict[str, Any]:
        p = Path(req.path)
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {p}")
        try:
            return state.register_video(p)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/videos/upload")
    async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
        safe_name = Path(file.filename or "upload.mp4").name
        tmp_path = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        with open(tmp_path, "wb") as out_fp:
            shutil.copyfileobj(file.file, out_fp)
        try:
            return state.register_video(tmp_path, display_name=safe_name)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/videos/{video_id}")
    def get_video_info(video_id: str) -> Dict[str, Any]:
        rec = state.videos.get(video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        return rec

    @app.get("/api/videos/{video_id}/stream")
    def stream_video(video_id: str, request: Request):
        rec = state.videos.get(video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        return _range_file_response(Path(rec["stream_path"]), request, "video/mp4")

    @app.get("/api/videos/{video_id}/frame/{frame_index}")
    def get_raw_frame_png(video_id: str, frame_index: int):
        rec = state.videos.get(video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        meta = probe_video(Path(rec["metadata"]["path"]))
        arr, _, _ = decode_single_frame(Path(meta.path), frame_index, meta=meta)
        return Response(content=_frame_to_png_bytes(arr), media_type="image/png")

    @app.post("/api/videos/{video_id}/analyze")
    def analyze_video(video_id: str, req: AnalyzeRequest) -> Dict[str, Any]:
        rec = state.videos.get(video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        src = Path(rec["metadata"]["path"])
        meta = probe_video(src)
        indices, frames, _ = sample_video_frames(src, max_samples=req.max_samples, meta=meta)
        analysis = analyze_video_sample(
            frames,
            meta.to_format_info(),
            frame_indices=indices,
            allow_ai_recommendation=req.allow_ai_recommendation,
        )
        with state.lock:
            state.analyses[video_id] = analysis
        return analysis

    @app.post("/api/videos/{video_id}/preview")
    def preview_frame(video_id: str, req: PreviewRequest) -> Dict[str, Any]:
        rec = state.videos.get(video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        src = Path(rec["metadata"]["path"])
        meta = probe_video(src)
        recipe = _recipe_from_model(req.recipe)
        try:
            prev = runner.process_single_frame_preview(
                src,
                req.frame_index,
                recipe,
                roi=req.roi,
                meta=meta,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        prev_id = f"prev_{uuid.uuid4().hex[:10]}"
        prev_dir = WORKSPACE_DIR / "previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        raw_p = prev_dir / f"{prev_id}_raw.png"
        enh_p = prev_dir / f"{prev_id}_enh.png"
        raw_p.write_bytes(_frame_to_png_bytes(prev["raw_frame"]))
        enh_p.write_bytes(_frame_to_png_bytes(prev["enhanced_frame"]))

        payload = {
            "preview_id": prev_id,
            "video_id": video_id,
            "frame_index": prev["frame_index"],
            "pts_us": prev["pts_us"],
            "raw_image_url": f"/api/previews/{prev_id}/raw.png",
            "enhanced_image_url": f"/api/previews/{prev_id}/enhanced.png",
            "effective_tier": prev["effective_tier"],
            "effective_determinism": prev["effective_determinism"],
            "effective_provenance": prev["effective_provenance"],
            "is_ir_input": prev["is_ir_input"],
            "watermark_applied": prev["watermark_applied"],
            "warnings": prev["warnings"],
            "elapsed_ms": prev["elapsed_ms"],
            "step_records": prev["step_records"],
            "comparison": prev["comparison"],
        }
        with state.lock:
            state.previews[prev_id] = {"raw_path": str(raw_p), "enh_path": str(enh_p), **payload}
        return payload

    @app.get("/api/previews/{preview_id}/raw.png")
    def get_preview_raw_png(preview_id: str):
        p = WORKSPACE_DIR / "previews" / f"{preview_id}_raw.png"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Preview image not found")
        return FileResponse(str(p), media_type="image/png")

    @app.get("/api/previews/{preview_id}/enhanced.png")
    def get_preview_enh_png(preview_id: str):
        p = WORKSPACE_DIR / "previews" / f"{preview_id}_enh.png"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Preview image not found")
        return FileResponse(str(p), media_type="image/png")

    @app.post("/api/jobs")
    def create_job(req: CreateJobRequest) -> Dict[str, Any]:
        rec = state.videos.get(req.video_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Video not loaded")
        src = Path(rec["metadata"]["path"])
        meta = probe_video(src)
        recipe = _recipe_from_model(req.recipe)

        # Validate upfront synchronously so errors surface cleanly
        try:
            runner._engine.validate_recipe(recipe, meta.to_format_info())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        total = max(1, meta.frame_count)
        if req.mode == "temporal_preview":
            start_f = max(0, min(total - 1, req.start_frame))
            end_f = min(total - 1, start_f + min(24, total - 1))
        elif req.mode == "range_process":
            start_f = max(0, min(total - 1, req.start_frame))
            end_f = total - 1 if req.end_frame is None else max(start_f, min(total - 1, req.end_frame))
        else:
            start_f = 0
            end_f = total - 1

        job_id = f"job_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = JOBS_DIR / job_id
        cancel_ev = threading.Event()

        job_record: Dict[str, Any] = {
            "job_id": job_id,
            "video_id": req.video_id,
            "source_name": rec["display_name"],
            "source_path": str(src),
            "mode": req.mode,
            "start_frame": start_f,
            "end_frame": end_f,
            "export_formats": list(req.export_formats),
            "status": "QUEUED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "progress": {
                "frames_done": 0,
                "frames_total": (end_f - start_f) + 1,
                "progress_pct": 0.0,
                "elapsed_sec": 0.0,
                "fps": 0.0,
                "eta_sec": 0.0,
                "rss_mb": 0.0,
                "peak_rss_mb": 0.0,
            },
            "job_dir": str(job_dir),
            "recipe": req.recipe.model_dump(),
        }
        with state.lock:
            state.jobs[job_id] = job_record
            state.cancel_events[job_id] = cancel_ev
            state._persist_jobs()

        def _on_progress(p: Dict[str, Any]) -> None:
            with state.lock:
                if job_id in state.jobs:
                    state.jobs[job_id]["status"] = "RUNNING"
                    state.jobs[job_id]["progress"] = p

        def _worker() -> None:
            with state.lock:
                state.jobs[job_id]["status"] = "RUNNING"
            try:
                formats_to_run = list(req.export_formats or ["h264_mp4"])
                # Always ensure browser-playable h264_mp4 viewing derivative if only h265 or ffv1 requested
                proxy_generated = False
                res = runner.process_video_job(
                    job_id=job_id,
                    source_path=src,
                    output_dir=job_dir,
                    recipe=recipe,
                    start_frame=start_f,
                    end_frame=end_f,
                    export_formats=formats_to_run,
                    progress_cb=_on_progress,
                    cancel_event=cancel_ev,
                    export_png_frames=req.export_png_frames,
                )
                browser_video_path = next(
                    (a["path"] for a in res["artifacts"] if a.get("format_kind") == "h264_mp4"),
                    None,
                )
                if browser_video_path is None and res["primary_video_path"]:
                    p_proxy = job_dir / "browser_preview_h264.mp4"
                    ensure_browser_h264_proxy(Path(res["primary_video_path"]), p_proxy)
                    browser_video_path = str(p_proxy)
                    proxy_generated = True

                with state.lock:
                    j = state.jobs[job_id]
                    j["status"] = "COMPLETED"
                    j["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
                    j["progress"]["progress_pct"] = 100.0
                    j["progress"]["frames_done"] = res["frames_processed"]
                    j["progress"]["elapsed_sec"] = res["elapsed_sec"]
                    j["progress"]["fps"] = res["fps"]
                    j["progress"]["peak_rss_mb"] = res["peak_rss_mb"]
                    j["effective_tier"] = res["effective_tier"]
                    j["effective_determinism"] = res["effective_determinism"]
                    j["effective_provenance"] = res["effective_provenance"]
                    j["is_ir_input"] = res["is_ir_input"]
                    j["watermark_applied"] = res["watermark_applied"]
                    j["warnings"] = res["warnings"]
                    j["primary_video_path"] = res["primary_video_path"]
                    j["browser_video_path"] = browser_video_path
                    j["browser_proxy_generated"] = proxy_generated
                    j["manifest_path"] = res["manifest_path"]
                    j["artifacts"] = res["artifacts"]
                    j["metrics_comparison"] = res["metrics_comparison"]
                    state._persist_jobs()
            except JobCancelledError as exc:
                with state.lock:
                    state.jobs[job_id]["status"] = "CANCELLED"
                    state.jobs[job_id]["error"] = str(exc)
                    state._persist_jobs()
            except Exception as exc:
                with state.lock:
                    state.jobs[job_id]["status"] = "FAILED"
                    state.jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
                    state._persist_jobs()

        state.executor.submit(_worker)
        return job_record

    @app.get("/api/jobs")
    def list_jobs() -> Dict[str, Any]:
        with state.lock:
            items = sorted(state.jobs.values(), key=lambda x: x.get("created_at_utc", ""), reverse=True)
            return {"jobs": items}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        with state.lock:
            j = state.jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail="Job not found")
            return j

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> Dict[str, Any]:
        with state.lock:
            ev = state.cancel_events.get(job_id)
            if not ev:
                raise HTTPException(status_code=404, detail="Job not found")
            ev.set()
            return {"job_id": job_id, "cancel_requested": True}

    @app.get("/api/jobs/{job_id}/stream")
    def stream_job_video(job_id: str, request: Request):
        with state.lock:
            j = state.jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail="Job not found")
            vpath = j.get("browser_video_path") or j.get("primary_video_path")
        if not vpath:
            raise HTTPException(status_code=404, detail="No playable output video for job yet")
        return _range_file_response(Path(vpath), request, "video/mp4")

    @app.get("/api/jobs/{job_id}/manifest")
    def get_job_manifest(job_id: str):
        with state.lock:
            j = state.jobs.get(job_id)
            if not j or not j.get("manifest_path"):
                raise HTTPException(status_code=404, detail="Manifest not available")
            mp = Path(j["manifest_path"])
        if not mp.is_file():
            raise HTTPException(status_code=404, detail="Manifest file missing")
        return JSONResponse(json.loads(mp.read_text(encoding="utf-8")))

    @app.get("/api/jobs/{job_id}/frame/{frame_index}")
    def get_job_frame_png(job_id: str, frame_index: int):
        with state.lock:
            j = state.jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail="Job not found")
            vpath = j.get("primary_video_path") or j.get("browser_video_path")
            start_f = int(j.get("start_frame", 0))
        if not vpath or not Path(vpath).is_file():
            raise HTTPException(status_code=404, detail="Enhanced video missing")
        rel_idx = max(0, frame_index - start_f)
        arr, _, _ = decode_single_frame(Path(vpath), rel_idx)
        return Response(content=_frame_to_png_bytes(arr), media_type="image/png")

    @app.get("/api/jobs/{job_id}/download/{filename}")
    def download_job_artifact(job_id: str, filename: str):
        with state.lock:
            j = state.jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail="Job not found")
            jdir = Path(j["job_dir"])
        target = (jdir / Path(filename).name).resolve()
        if not str(target).startswith(str(jdir.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(str(target), filename=target.name)

    @app.get("/api/jobs/{job_id}/download-png-zip")
    def download_png_zip(job_id: str):
        with state.lock:
            j = state.jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail="Job not found")
            jdir = Path(j["job_dir"])
        png_dir = jdir / "frames_png"
        if not png_dir.is_dir():
            raise HTTPException(status_code=404, detail="PNG frame sequence was not enabled for this job")
        zip_path = jdir / f"{job_id}_frames_png.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(png_dir.glob("*.png")):
                zf.write(p, arcname=p.name)
        return FileResponse(str(zip_path), filename=zip_path.name, media_type="application/zip")

    # Serve compiled React UI cleanly when dist/ exists
    if FRONTEND_DIST.is_dir():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="m5-assets")

        @app.get("/")
        def serve_index():
            return FileResponse(str(FRONTEND_DIST / "index.html"))

        @app.get("/{full_path:path}")
        def serve_spa_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            cand = (FRONTEND_DIST / full_path).resolve()
            if str(cand).startswith(str(FRONTEND_DIST.resolve())) and cand.is_file():
                return FileResponse(str(cand))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return app


app = create_app()
