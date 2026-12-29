"""Bounded-memory MP4 job execution across all 5 modes with cancel & RSS telemetry."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import numpy as np
import psutil

from m5_standalone.core.types import (
    DeterminismClass,
    FrameContext,
    OperationalTier,
    PipelineRecipe,
    ProvenanceClass,
    escalate_tier,
    max_determinism,
)
from m5_standalone.integration.adapter import (
    M5ExecutionConfig,
    M5OperationProvenance,
    M5RestorationResult,
    M5StreamInput,
)
from m5_standalone.metrics.quality import compare_before_after
from m5_standalone.models.registry import get_model_spec
from m5_standalone.pipeline.engine import PhotometricPipelineEngine
from m5_standalone.pipeline.temporal_consistency import TemporalConsistencyController
from m5_standalone.provenance.manifest import (
    FrameLedgerWriter,
    build_standalone_manifest,
    compute_array_sha256,
    compute_file_sha256,
)
from m5_standalone.video.io import (
    StreamingVideoWriter,
    VideoMetadata,
    decode_single_frame,
    iter_video_frames,
    probe_video,
)


class JobCancelledError(RuntimeError):
    """Raised cleanly when an in-progress M5 video job is cancelled by the operator."""


def _compute_max_temporal_radius(recipe: PipelineRecipe) -> int:
    from m5_standalone.operations.registry import OPERATION_REGISTRY
    max_r = 0
    for step in recipe.steps:
        if not step.enabled:
            continue
        op = OPERATION_REGISTRY.get(step.operation)
        if not op.is_temporal:
            continue
        if op.name == "ai_denoise_fastdvdnet":
            max_r = max(max_r, 2)
        elif op.temporal_radius_param:
            max_r = max(max_r, int(step.params.get(op.temporal_radius_param, 2)))
        else:
            max_r = max(max_r, 2)
    return min(5, max_r)


class VideoEnhancementRunner:
    """Streaming M5 enhancement processor across all 5 required execution modes."""

    def __init__(self) -> None:
        self._engine = PhotometricPipelineEngine()

    def process_single_frame_preview(
        self,
        video_path: Path,
        frame_index: int,
        recipe: PipelineRecipe,
        *,
        roi: Optional[Tuple[int, int, int, int]] = None,
        reference_frame: Optional[np.ndarray] = None,
        meta: Optional[VideoMetadata] = None,
    ) -> Dict[str, Any]:
        """Execute Mode 1 (single frame) or Mode 2 (ROI region preview) with bounded window support."""
        m = meta or probe_video(video_path)
        target = max(0, min(max(0, m.frame_count - 1), int(frame_index)))
        radius = _compute_max_temporal_radius(recipe)
        fmt = m.to_format_info()

        eff_recipe = recipe
        if roi is not None:
            eff_recipe = recipe.model_copy(
                update={
                    "steps": [
                        s.model_copy(update={"roi": s.roi or roi})
                        for s in recipe.steps
                    ]
                }
            )

        if radius == 0:
            raw, fmt, pts_us = decode_single_frame(video_path, target, meta=m)
            buf = [raw]
            c_idx = 0
        else:
            start = max(0, target - radius)
            end = min(max(0, m.frame_count - 1), target + radius)
            buf = []
            c_idx = 0
            pts_us = None
            raw = None
            for idx, p_us, arr in iter_video_frames(video_path, start_frame=start, end_frame=end, meta=m):
                if idx == target:
                    c_idx = len(buf)
                    raw = arr
                    pts_us = p_us
                buf.append(arr)
            if raw is None:
                raw, fmt, pts_us = decode_single_frame(video_path, target, meta=m)
                buf = [raw]
                c_idx = 0

        res = self._engine.execute_frame(
            raw,
            eff_recipe,
            fmt=fmt,
            temporal_window=buf,
            temporal_center_index=c_idx,
            ctx=FrameContext(frame_index=target, pts=pts_us),
        )
        comp = compare_before_after(raw, res.frame, fmt=fmt, reference_frame=reference_frame)
        return {
            "raw_frame": raw,
            "enhanced_frame": res.frame,
            "frame_index": target,
            "pts_us": pts_us,
            "effective_tier": res.effective_tier.value,
            "effective_determinism": res.effective_determinism.value,
            "effective_provenance": res.effective_provenance.value,
            "is_ir_input": res.is_ir_input,
            "watermark_applied": res.watermark_applied,
            "warnings": res.warnings,
            "elapsed_ms": res.elapsed_ms,
            "step_records": [
                {
                    "step_id": r.step_id,
                    "operation": r.operation,
                    "tier": r.tier.value,
                    "determinism_class": r.determinism_class.value,
                    "elapsed_ms": r.runtime_ms,
                    "warnings": r.warnings,
                    "telemetry": r.telemetry,
                }
                for r in res.step_records
            ],
            "comparison": comp,
        }

    def process_video_job(
        self,
        *,
        job_id: str,
        source_path: Path,
        output_dir: Path,
        recipe: PipelineRecipe,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        export_png_frames: bool = False,
        sample_compare_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Run Mode 3 (short segment preview), Mode 4 (range), or Mode 5 (full video) with bounded RAM."""
        started_utc = datetime.now(timezone.utc).isoformat()
        t_start = time.perf_counter()
        src = Path(source_path)
        meta = probe_video(src)
        sha_before = meta.sha256
        fmt = meta.to_format_info()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        formats = export_formats or ["h264_mp4"]
        total_avail = max(1, meta.frame_count)
        s_idx = max(0, min(total_avail - 1, int(start_frame)))
        e_idx = total_avail - 1 if end_frame is None else max(s_idx, min(total_avail - 1, int(end_frame)))
        expected_frames = (e_idx - s_idx) + 1

        radius = _compute_max_temporal_radius(recipe)
        # Validate recipe upfront before writing any outputs
        self._engine.validate_recipe(recipe, fmt)

        controller = TemporalConsistencyController(enabled=recipe.temporal_consistency_enabled)
        writers: Dict[str, StreamingVideoWriter] = {}
        artifacts: List[Dict[str, Any]] = []

        ext_map = {
            "h264_mp4": ("enhanced_h264.mp4", "PRIMARY_ENHANCED" if "h264_mp4" == formats[0] else "VIEWING_DERIVATIVE"),
            "h265_mp4": ("enhanced_h265.mp4", "PRIMARY_ENHANCED" if "h265_mp4" == formats[0] else "ARCHIVAL_H265"),
            "ffv1_mkv": ("enhanced_ffv1.mkv", "LOSSLESS_FFV1"),
        }
        try:
            for fk in formats:
                if fk not in ext_map:
                    raise ValueError(f"Unsupported export format '{fk}'")
                fname, role = ext_map[fk]
                out_bd = 8 if fk == "h264_mp4" else fmt.bit_depth
                writers[fk] = StreamingVideoWriter(
                    out_dir / fname,
                    format_kind=fk,
                    width=meta.width,
                    height=meta.height,
                    fps=meta.fps,
                    bit_depth=out_bd,
                )

            ledger = FrameLedgerWriter(out_dir / "frame_ledger.jsonl")
            png_dir = out_dir / "frames_png"
            if export_png_frames:
                png_dir.mkdir(parents=True, exist_ok=True)

            # Bounded sliding buffer holding at most (2*radius + 1) decoded frames (~5 frames -> tens of MB max!)
            win_buf: Deque[Tuple[int, Optional[int], np.ndarray]] = deque(maxlen=max(1, 2 * radius + 1))
            decode_start = max(0, s_idx - radius)
            decode_end = min(total_avail - 1, e_idx + radius)

            eff_tier = OperationalTier.EVIDENTIARY
            eff_det = DeterminismClass.D0
            eff_prov = ProvenanceClass.TRADITIONAL_ENHANCEMENT
            all_warnings: List[str] = []
            warn_seen = set()
            ai_models_map: Dict[str, Dict[str, Any]] = {}
            last_step_records: List[Dict[str, Any]] = []
            mid_compare: Optional[Dict[str, Any]] = None
            mid_target = s_idx + (expected_frames // 2)
            proc = psutil.Process(os.getpid())
            peak_rss_mb = proc.memory_info().rss / (1024 ** 2)
            processed_count = 0
            any_ir = False
            any_watermark = False

            def _emit_center(center_pos: int) -> None:
                nonlocal eff_tier, eff_det, eff_prov, mid_compare, peak_rss_mb, processed_count, any_ir, any_watermark, last_step_records
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError(f"Job '{job_id}' cancelled at frame {win_buf[center_pos][0]}.")

                f_idx, f_pts, f_arr = win_buf[center_pos]
                if f_idx < s_idx or f_idx > e_idx:
                    return

                raw_hash = compute_array_sha256(f_arr)
                frames_only = [item[2] for item in win_buf]
                res = self._engine.execute_frame(
                    f_arr,
                    recipe,
                    fmt=fmt,
                    temporal_window=frames_only,
                    temporal_center_index=center_pos,
                    ctx=FrameContext(frame_index=f_idx, pts=f_pts),
                    controller=controller,
                )
                enh_arr = res.frame
                eff_tier = escalate_tier(eff_tier, res.effective_tier)
                eff_det = max_determinism(eff_det, res.effective_determinism)
                if res.effective_provenance == ProvenanceClass.NEURAL_ENHANCEMENT:
                    eff_prov = ProvenanceClass.NEURAL_ENHANCEMENT
                any_ir = any_ir or res.is_ir_input
                any_watermark = any_watermark or res.watermark_applied

                for w in res.warnings:
                    if w not in warn_seen and len(all_warnings) < 50:
                        warn_seen.add(w)
                        all_warnings.append(w)

                for sr in res.step_records:
                    if "model_id" in sr.telemetry:
                        mid = sr.telemetry["model_id"]
                        if mid not in ai_models_map:
                            spec = get_model_spec(mid)
                            ai_models_map[mid] = {
                                "model_id": mid,
                                "display_name": spec.display_name,
                                "runtime": sr.telemetry.get("runtime"),
                                "device": sr.telemetry.get("device"),
                                "weights_sha256": sr.telemetry.get("weights_sha256"),
                                "license": spec.license,
                                "commercial_use_allowed": spec.commercial_use_allowed,
                            }

                last_step_records = [
                    {
                        "step_id": r.step_id,
                        "operation": r.operation,
                        "tier": r.tier.value,
                        "determinism_class": r.determinism_class.value,
                        "params": r.params,
                        "param_source": r.param_source.value,
                        "elapsed_ms": r.runtime_ms,
                    }
                    for r in res.step_records
                ]

                enh_hash = compute_array_sha256(enh_arr)
                for fk, wobj in writers.items():
                    if fk == "h264_mp4" and enh_arr.dtype == np.uint16:
                        shift = max(0, fmt.bit_depth - 8)
                        wobj.write_frame(np.clip(np.right_shift(enh_arr, shift), 0, 255).astype(np.uint8), pts_us=f_pts)
                    else:
                        wobj.write_frame(enh_arr, pts_us=f_pts)

                if export_png_frames:
                    import cv2
                    p8 = (
                        np.clip(np.right_shift(enh_arr, max(0, fmt.bit_depth - 8)), 0, 255).astype(np.uint8)
                        if enh_arr.dtype == np.uint16
                        else enh_arr
                    )
                    cv2.imwrite(str(png_dir / f"frame_{f_idx:06d}.png"), p8)

                if f_idx == mid_target or mid_compare is None:
                    mid_compare = compare_before_after(f_arr, enh_arr, fmt=fmt)

                ledger.write_record(
                    frame_index=f_idx,
                    pts_us=f_pts,
                    raw_sha256=raw_hash,
                    enhanced_sha256=enh_hash,
                    scene_id=controller._scene_id,
                    is_scene_cut=any("SCENE_CUT_DETECTED" in w for w in res.warnings),
                    effective_tier=res.effective_tier.value,
                    effective_determinism=res.effective_determinism.value,
                    warnings=res.warnings,
                    elapsed_ms=res.elapsed_ms,
                )

                processed_count += 1
                rss_mb = proc.memory_info().rss / (1024 ** 2)
                peak_rss_mb = max(peak_rss_mb, rss_mb)
                if progress_cb is not None:
                    elapsed_s = max(1e-4, time.perf_counter() - t_start)
                    fps_rate = processed_count / elapsed_s
                    rem = max(0, expected_frames - processed_count)
                    eta_s = rem / max(fps_rate, 0.01)
                    progress_cb({
                        "job_id": job_id,
                        "status": "RUNNING",
                        "frames_done": processed_count,
                        "frames_total": expected_frames,
                        "progress_pct": round(min(99.5, (processed_count / expected_frames) * 100.0), 1),
                        "current_frame_index": f_idx,
                        "elapsed_sec": round(elapsed_s, 2),
                        "fps": round(fps_rate, 2),
                        "eta_sec": round(eta_s, 1),
                        "rss_mb": round(rss_mb, 1),
                        "peak_rss_mb": round(peak_rss_mb, 1),
                    })

            stream_iter = iter_video_frames(src, start_frame=decode_start, end_frame=decode_end, meta=meta)
            for item in stream_iter:
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError(f"Job '{job_id}' cancelled by user.")
                win_buf.append(item)
                if radius == 0:
                    _emit_center(0)
                else:
                    # Wait until right lookahead fills to `radius`, or stream reaches center >= s_idx + radius
                    if len(win_buf) > radius and win_buf[len(win_buf) - 1 - radius][0] >= s_idx:
                        c_pos = len(win_buf) - 1 - radius
                        if c_pos >= 0 and win_buf[c_pos][0] <= e_idx:
                            _emit_center(c_pos)

            # Flush trailing tail frames when radius > 0
            if radius > 0 and len(win_buf) > 0:
                last_emitted = (s_idx - 1) + processed_count
                for c_pos in range(len(win_buf)):
                    if win_buf[c_pos][0] > last_emitted and win_buf[c_pos][0] <= e_idx:
                        _emit_center(c_pos)

            for fk, wobj in writers.items():
                winfo = wobj.close()
                _, role = ext_map[fk]
                artifacts.append({"role": role, **winfo})
            writers.clear()
            ledger_info = ledger.close()
        except Exception:
            for wobj in writers.values():
                try:
                    wobj.close()
                except Exception:
                    pass
            raise

        # Post-verify source immutability strictly via SHA-256 comparison
        sha_after = compute_file_sha256(src)
        if sha_after != sha_before:
            raise RuntimeError("CRITICAL INTEGRITY VIOLATION: Source file SHA-256 changed during processing!")

        recipe_path = out_dir / "recipe.json"
        recipe_path.write_text(json.dumps(recipe.model_dump(), indent=2), encoding="utf-8")
        artifacts.append({
            "role": "RECIPE_JSON",
            "path": str(recipe_path),
            "size_bytes": recipe_path.stat().st_size,
            "sha256": compute_file_sha256(recipe_path),
        })

        if mid_compare is not None:
            metrics_path = out_dir / "metrics_report.json"
            metrics_path.write_text(json.dumps(mid_compare, indent=2), encoding="utf-8")
            artifacts.append({
                "role": "METRICS_SUMMARY",
                "path": str(metrics_path),
                "size_bytes": metrics_path.stat().st_size,
                "sha256": compute_file_sha256(metrics_path),
            })

        manifest = build_standalone_manifest(
            job_id=job_id,
            source_meta={
                "source_path": str(src),
                "file_size_bytes": meta.file_size_bytes,
                "codec": meta.codec,
                "pix_fmt": meta.pix_fmt,
                "bit_depth": meta.bit_depth,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "total_source_frames": meta.frame_count,
                "processed_range": [s_idx, e_idx],
                "frames_processed": processed_count,
                "is_vfr_candidate": meta.is_vfr_candidate,
                "first_pts_us": meta.first_pts_us,
                "last_pts_us": meta.last_pts_us,
            },
            source_sha256_before=sha_before,
            source_sha256_after=sha_after,
            recipe=recipe,
            forensic_summary={
                "effective_tier": eff_tier.value,
                "effective_determinism": eff_det.value,
                "effective_provenance": eff_prov.value,
                "ir_monochrome_detected": any_ir,
                "watermark_applied": any_watermark,
                "warnings": all_warnings,
                "last_step_records": last_step_records,
            },
            ai_models_used=list(ai_models_map.values()),
            artifacts=artifacts,
            temporal_summary=controller.summary(),
            metrics_summary={k: v for k, v in mid_compare.items() if k != "histograms"} if mid_compare else None,
            ledger_info=ledger_info,
            started_at_utc=started_utc,
        )
        manifest_path = out_dir / "provenance_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        artifacts.append({
            "role": "PROVENANCE_MANIFEST",
            "path": str(manifest_path),
            "size_bytes": manifest_path.stat().st_size,
            "sha256": compute_file_sha256(manifest_path),
        })

        total_elapsed = time.perf_counter() - t_start
        primary_vid = next((a["path"] for a in artifacts if a.get("role") == "PRIMARY_ENHANCED"), None)
        if primary_vid is None:
            primary_vid = next((a["path"] for a in artifacts if a.get("format_kind") in ("h264_mp4", "h265_mp4", "ffv1_mkv")), None)

        return {
            "job_id": job_id,
            "status": "COMPLETED",
            "frames_processed": processed_count,
            "elapsed_sec": round(total_elapsed, 2),
            "fps": round(processed_count / max(total_elapsed, 1e-4), 2),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "effective_tier": eff_tier.value,
            "effective_determinism": eff_det.value,
            "effective_provenance": eff_prov.value,
            "is_ir_input": any_ir,
            "watermark_applied": any_watermark,
            "warnings": all_warnings,
            "primary_video_path": primary_vid,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "metrics_comparison": mid_compare,
            "artifacts": artifacts,
        }

    def process_stream_contract(
        self,
        stream_input: M5StreamInput,
        config: M5ExecutionConfig,
        *,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> M5RestorationResult:
        src = Path(stream_input.source_path)
        meta = probe_video(src)
        if stream_input.expected_source_sha256 and meta.sha256 != stream_input.expected_source_sha256:
            raise ValueError(
                f"Input source SHA-256 mismatch: expected {stream_input.expected_source_sha256}, got {meta.sha256}"
            )
        out_dir = Path(stream_input.output_dir or (src.parent / f"m5_out_{meta.sha256[:8]}"))
        recipe = PipelineRecipe(
            recipe_id=config.recipe.recipe_id,
            name=config.recipe.name,
            steps=config.recipe.steps,
            temporal_consistency_enabled=config.enable_temporal_consistency,
            preserve_bit_depth=config.recipe.preserve_bit_depth,
            allow_lead_operations=config.recipe.allow_lead_operations,
            watermark_lead_outputs=config.recipe.watermark_lead_outputs,
            ir_policy=config.recipe.ir_policy,
        )
        job_res = self.process_video_job(
            job_id=f"contract_{meta.sha256[:10]}",
            source_path=src,
            output_dir=out_dir,
            recipe=recipe,
            start_frame=stream_input.start_frame,
            end_frame=stream_input.end_frame,
            export_formats=stream_input.export_formats,
            progress_cb=progress_cb,
        )
        return M5RestorationResult(
            output_frame=None,
            output_video_path=job_res["primary_video_path"],
            effective_tier=job_res["effective_tier"],
            effective_determinism=job_res["effective_determinism"],
            effective_provenance=job_res["effective_provenance"],
            is_ir_input=job_res["is_ir_input"],
            watermark_applied=job_res["watermark_applied"],
            warnings=job_res["warnings"],
            step_provenance=[
                M5OperationProvenance(
                    step_id=s["step_id"],
                    operation=s["operation"],
                    operation_version="1.0.0",
                    tier=s["tier"],
                    determinism_class=s["determinism_class"],
                    provenance_class=job_res["effective_provenance"],
                    params=s["params"],
                    param_source=s["param_source"],
                    warnings=[],
                    telemetry={},
                    elapsed_ms=s["elapsed_ms"],
                )
                for s in job_res["manifest"]["forensic_classification"].get("last_step_records", [])
            ],
            manifest=job_res["manifest"],
            metrics=job_res["metrics_comparison"],
            artifacts=job_res["artifacts"],
        )
