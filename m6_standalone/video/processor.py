"""Bounded-memory video & range processing engine for M6 with scene-cut awareness & dynamic SR scaling."""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m6_standalone.core.types import ArtifactRecord, M6Context, M6PipelineRecipe
from m6_standalone.metrics.analyzer import compare_before_after_m6
from m6_standalone.pipeline.engine import DetailRestorationPipelineEngine
from m6_standalone.provenance.manifest import (
    StreamingM6FrameLedger,
    build_m6_manifest,
    compute_file_sha256,
    verify_source_immutability,
)
from m6_standalone.video.io import (
    StreamingVideoWriter,
    VideoMetadata,
    iter_video_frames,
    probe_video,
)


def _scene_cut_detected(prev_frame: Optional[np.ndarray], cur_frame: np.ndarray, bit_depth: int) -> bool:
    """Detect abrupt shot cuts to prevent temporal bleeding across multi-frame/VSR passes."""
    if prev_frame is None or prev_frame.shape[:2] != cur_frame.shape[:2]:
        return True
    scale = 255.0 / max(1.0, float((1 << bit_depth) - 1)) if bit_depth > 8 else 1.0
    p_s = cv2.resize((prev_frame.astype(np.float32) * scale).astype(np.uint8), (96, 54), interpolation=cv2.INTER_AREA)
    c_s = cv2.resize((cur_frame.astype(np.float32) * scale).astype(np.uint8), (96, 54), interpolation=cv2.INTER_AREA)
    if p_s.ndim == 3:
        p_g = cv2.cvtColor(p_s, cv2.COLOR_BGR2GRAY)
        c_g = cv2.cvtColor(c_s, cv2.COLOR_BGR2GRAY)
    else:
        p_g, c_g = p_s, c_s
    mad = float(np.mean(np.abs(p_g.astype(np.float32) - c_g.astype(np.float32))))
    h1 = cv2.calcHist([p_g], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([c_g], [0], None, [32], [0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return (mad > 38.0) or (corr < 0.55 and mad > 16.0)


def process_video_with_recipe(
    *,
    job_id: str,
    input_path: Path,
    output_dir: Path,
    recipe: M6PipelineRecipe,
    export_formats: List[str] = ("h264_mp4",),
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    execution_mode: str = "full_video",
    roi: Optional[Tuple[int, int, int, int]] = None,
    case_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    upstream_context: Optional[Dict[int, M6Context]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_temporal_radius: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream video through M6 pipeline with bounded RAM, scene-cut splits, and forensic manifest."""
    t0 = time.perf_counter()
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: VideoMetadata = probe_video(in_path)
    sha_before = meta.sha256
    fmt = meta.to_format_info()
    engine = DetailRestorationPipelineEngine()
    plan = engine.inspect_recipe(recipe)

    s_idx = max(0, int(start_frame))
    e_idx = int(end_frame) if end_frame is not None else (meta.frame_count - 1 if meta.frame_count > 0 else None)
    if execution_mode == "temporal_preview" and e_idx is None:
        e_idx = min(max(0, meta.frame_count - 1), s_idx + 14)
    total_target = ((e_idx - s_idx + 1) if e_idx is not None else max(1, meta.frame_count - s_idx))

    # Determine temporal sliding window radius needed by any temporal step
    win_rad = 0
    if plan["requires_temporal_window"]:
        for step in recipe.steps:
            if step.enabled:
                op = engine.registry.get(step.operation)
                if op.is_temporal:
                    r = int(step.params.get("window_radius", 2 if op.name == "ai_vsr_basicvsr_plusplus" else 4))
                    win_rad = max(win_rad, r)
        if max_temporal_radius is not None:
            win_rad = min(win_rad, max(1, int(max_temporal_radius)))

    # Expand decode span cleanly at range edges so border frames still have full temporal context
    dec_start = max(0, s_idx - win_rad)
    dec_end = (e_idx + win_rad) if e_idx is not None else None
    if meta.frame_count > 0 and dec_end is not None:
        dec_end = min(meta.frame_count - 1, dec_end)

    ledger = StreamingM6FrameLedger(out_dir / "frame_ledger.jsonl")
    writers: Dict[str, StreamingVideoWriter] = {}
    artifacts: List[ArtifactRecord] = []
    all_warnings: List[str] = []
    ai_models_seen: Dict[str, Dict[str, Any]] = {}
    latest_step_records: List[Dict[str, Any]] = []
    latest_blur_used: Optional[Dict[str, Any]] = None
    sample_contributors: List[Dict[str, Any]] = []
    sample_before: Optional[np.ndarray] = None
    sample_after: Optional[np.ndarray] = None
    sample_consistency: Optional[Dict[str, Any]] = None

    eff_tier = plan["effective_tier"]
    eff_det = plan["effective_determinism"]
    eff_prov = plan["effective_provenance"]
    wm_applied_any = False
    actual_scale = float(plan["expected_scale_factor"])
    out_w, out_h = meta.width, meta.height

    ring_buf: deque[Tuple[int, Optional[int], np.ndarray, int]] = deque(maxlen=max(1, 2 * win_rad + 1))
    prev_raw: Optional[np.ndarray] = None
    scene_counter = 0
    processed = 0
    cancelled = False
    tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))

    # Also support PNG sequence export if requested
    png_dir: Optional[Path] = (out_dir / "frames_png") if "png_sequence" in [f.lower() for f in export_formats] else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)

    def _init_writers_if_needed(sample_out: np.ndarray) -> None:
        nonlocal out_w, out_h
        if writers:
            return
        out_h, out_w = sample_out.shape[:2]
        out_bd = 10 if sample_out.dtype == np.uint16 and fmt.bit_depth == 10 else (16 if sample_out.dtype == np.uint16 else 8)
        for fmt_kind in export_formats:
            fk = fmt_kind.lower()
            if fk == "png_sequence":
                continue
            ext = "mkv" if fk == "ffv1_mkv" else "mp4"
            fname = f"m6_restored_{fk}.{ext}"
            writers[fk] = StreamingVideoWriter(
                out_dir / fname,
                format_kind=fk,
                width=out_w,
                height=out_h,
                fps=meta.fps,
                bit_depth=out_bd,
                time_base=tb,
            )
            if fk == "h264_mp4" and meta.bit_depth > 8:
                all_warnings.append(
                    f"EXPORT_DERIVATIVE_BITDEPTH_NOTE: Source is {meta.bit_depth}-bit; H.264 MP4 is an 8-bit viewing derivative. Use H.265/FFV1 for 10-bit archival."
                )

    def _emit_center(center_pos: int) -> None:
        nonlocal processed, eff_tier, eff_det, eff_prov, wm_applied_any, actual_scale
        nonlocal latest_step_records, latest_blur_used, sample_contributors, sample_before, sample_after, sample_consistency
        f_idx, pts_us, cur_arr, cur_sc = ring_buf[center_pos]
        if f_idx < s_idx or (e_idx is not None and f_idx > e_idx):
            return

        neighbors = [item[2] for item in ring_buf]
        scene_ids = [item[3] for item in ring_buf]
        u_ctx = upstream_context.get(f_idx) if upstream_context else None
        if u_ctx is None:
            u_ctx = M6Context(frame_index=f_idx, pts_us=pts_us)

        res = engine.run_frame(
            cur_arr,
            recipe,
            fmt=fmt,
            ctx=u_ctx,
            neighbor_frames=neighbors if win_rad > 0 else None,
            center_index=center_pos,
            scene_ids=scene_ids if win_rad > 0 else None,
            roi=roi if execution_mode == "region_preview" or roi is not None else None,
            apply_consistency_gate=(processed == 0 or (processed % 15 == 0)),
        )
        out_arr = res["output_frame"]
        _init_writers_if_needed(out_arr)
        for fk, wr in writers.items():
            wr.write_frame(out_arr, pts_us=pts_us)
        if png_dir is not None:
            cv2.imwrite(str(png_dir / f"frame_{f_idx:06d}.png"), out_arr)

        eff_tier = res["effective_tier"]
        eff_det = res["effective_determinism"]
        eff_prov = res["effective_provenance"]
        actual_scale = float(res["scale_factor"])
        if res["watermark_applied"]:
            wm_applied_any = True
        latest_step_records = res["step_records"]
        latest_blur_used = res["blur_kernel_used"]
        all_warnings.extend(res["warnings"])
        for m_u in res["ai_models_used"]:
            ai_models_seen[str(m_u.get("model_id"))] = m_u
        if res["contributors"] and not sample_contributors:
            sample_contributors = res["contributors"]

        if sample_before is None:
            sample_before = res["input_crop"]
            sample_after = out_arr
            sample_consistency = res["consistency"]

        cons = res["consistency"] or {}
        mf_s = res["multiframe_summary"] or {}
        ledger.append(
            frame_index=f_idx,
            source_pts_us=pts_us,
            output_pts_us=pts_us,
            effective_tier=eff_tier,
            effective_determinism=eff_det,
            scale_factor=actual_scale,
            verdict=str(cons.get("verdict") or mf_s.get("verdict") or "NOT_EVALUATED"),
            contributors_accepted=sum(1 for c in res["contributors"] if c.get("accepted")),
            warnings=res["warnings"],
            psf_model=(latest_blur_used or {}).get("blur_type") if latest_blur_used else None,
            psf_sigma=(latest_blur_used or {}).get("sigma") if latest_blur_used else None,
            residual_rms=cons.get("observation_residual_rms"),
            bootstrap_mean_std=mf_s.get("bootstrap_mean_std"),
        )
        processed += 1
        if progress_cb is not None:
            progress_cb({
                "job_id": job_id,
                "processed_frames": processed,
                "total_frames": total_target,
                "percent": round(min(99.5, (processed / max(1, total_target)) * 100.0), 1),
                "current_frame_index": f_idx,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            })

    try:
        for f_idx, pts_us, frame_arr in iter_video_frames(in_path, start_frame=dec_start, end_frame=dec_end, meta=meta):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            if prev_raw is not None and _scene_cut_detected(prev_raw, frame_arr, meta.bit_depth):
                scene_counter += 1
            prev_raw = frame_arr
            ring_buf.append((f_idx, pts_us, frame_arr, scene_counter))

            if win_rad == 0:
                _emit_center(0)
            elif len(ring_buf) == ring_buf.maxlen:
                _emit_center(win_rad)
            elif len(ring_buf) > 0:
                # Edge startup frames before buffer reaches `win_rad + 1`
                if ring_buf[0][0] == s_idx and len(ring_buf) > win_rad:
                    for c_i in range(0, win_rad):
                        if ring_buf[c_i][0] >= s_idx:
                            _emit_center(c_i)

        # Flush remaining center items in tail of `ring_buf`
        if not cancelled and win_rad > 0 and len(ring_buf) > 0:
            # Handle ultra-short clips where buffer never filled to `maxlen`
            if ring_buf[0][0] >= s_idx and len(ring_buf) <= win_rad:
                start_flush = 0
            else:
                start_flush = max(0, len(ring_buf) - win_rad)
            for c_i in range(start_flush, len(ring_buf)):
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                _emit_center(c_i)
    finally:
        ledger.close()
        for fk, wr in writers.items():
            w_info = wr.close()
            artifacts.append(
                ArtifactRecord(
                    role="restored_video",
                    path=Path(w_info["path"]).name,
                    format_kind=fk,
                    sha256=w_info["sha256"],
                    size_bytes=w_info["size_bytes"],
                    width=w_info["width"],
                    height=w_info["height"],
                    scale_factor=actual_scale,
                )
            )

    sha_after = compute_file_sha256(in_path)
    verify_source_immutability(in_path, sha_before)

    metrics_cmp: Dict[str, Any] = {}
    if sample_before is not None and sample_after is not None:
        if sample_before.shape[:2] == sample_after.shape[:2] or abs(actual_scale - 1.0) >= 0.05:
            metrics_cmp = compare_before_after_m6(
                sample_before,
                sample_after,
                fmt_before=fmt.model_copy(update={"width": sample_before.shape[1], "height": sample_before.shape[0]}),
                effective_tier=eff_tier,
            )

    manifest = build_m6_manifest(
        job_id=job_id,
        case_id=case_id,
        evidence_id=evidence_id,
        input_meta=meta.to_dict(),
        input_sha256_before=sha_before,
        input_sha256_after=sha_after,
        recipe=recipe,
        step_records=latest_step_records,
        effective_tier=eff_tier,
        effective_determinism=eff_det,
        effective_provenance=eff_prov,
        scale_factor=actual_scale,
        output_dimensions={"width": out_w, "height": out_h},
        execution_mode=execution_mode,
        processed_frames=processed,
        ai_models_used=list(ai_models_seen.values()),
        blur_kernel_used=latest_blur_used,
        contributor_records=sample_contributors,
        artifacts=artifacts,
        metrics_summary=metrics_cmp,
        warnings=all_warnings,
        watermark_applied=wm_applied_any,
        frame_ledger_relpath="frame_ledger.jsonl",
        elapsed_sec=time.perf_counter() - t0,
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "job_id": job_id,
        "status": "CANCELLED" if cancelled else "COMPLETED",
        "processed_frames": processed,
        "scale_factor": actual_scale,
        "output_width": out_w,
        "output_height": out_h,
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "artifacts": [a.model_dump() for a in artifacts],
        "metrics_summary": metrics_cmp,
        "warnings": list(dict.fromkeys(all_warnings)),
    }
