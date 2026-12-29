"""Streaming M7 Video Analysis Runner: Detection, Segmentation, Tracking, Motion, Overlay Render & Exports."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import zipfile

import cv2
import numpy as np
import psutil

from m7_standalone.core.types import (
    DetectionRecord,
    M7AnalysisConfig,
    MotionRegionRecord,
    TrackObservation,
    TrackRecord,
)
from m7_standalone.core.validation import (
    compute_array_sha256,
    compute_file_sha256,
    decode_mask_rle,
    ensure_bgr_uint8_for_inference,
)
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.frame_selection.selector import select_best_frames_for_tracks
from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer
from m7_standalone.provenance.manifest import M7FrameLedgerWriter, build_m7_manifest
from m7_standalone.regions.events import analyze_track_events
from m7_standalone.segmentation.segmenter import M7InstanceSegmenter
from m7_standalone.tracking.tracker import MultiObjectTracker
from m7_standalone.video.io import (
    AnnotatedVideoWriter,
    iter_decoded_frames,
    probe_video,
)


class JobCancelledError(RuntimeError):
    pass


def _draw_dashed_rect(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1 = p1
    x2, y2 = p2
    for sx, sy, ex, ey in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        dist = max(abs(ex - sx), abs(ey - sy))
        steps = max(1, dist // 10)
        for s in range(0, steps, 2):
            t0 = s / steps
            t1 = min(1.0, (s + 1) / steps)
            ax, ay = int(sx + (ex - sx) * t0), int(sy + (ey - sy) * t0)
            bx, by = int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1)
            cv2.line(img, (ax, ay), (bx, by), color, thickness, lineType=cv2.LINE_AA)


def render_annotated_frame(
    frame_bgr: np.ndarray,
    detections: List[DetectionRecord],
    observations: List[TrackObservation],
    motion_regions: List[MotionRegionRecord],
    cfg: M7AnalysisConfig,
    *,
    frame_index: int,
    examined: bool,
    trajectories: Optional[Dict[int, List[tuple[int, int]]]] = None,
) -> np.ndarray:
    """Render non-destructive overlays on derived frame copy (distinct observed vs predicted styles)."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Masks first
    if cfg.enable_segmentation and detections:
        out = M7InstanceSegmenter.render_masks_overlay(out, detections, alpha=0.32)

    # Configured Regions & Counting Lines
    for r in cfg.regions:
        if not r.enabled or len(r.points) < 2:
            continue
        col = (129, 151, 115) if r.zone_type == "inclusion" else ((120, 120, 196) if r.zone_type == "exclusion" else (173, 146, 120))
        if r.shape == "rect":
            cv2.rectangle(out, (int(r.points[0][0]), int(r.points[0][1])), (int(r.points[1][0]), int(r.points[1][1])), col, 1, cv2.LINE_AA)
        elif len(r.points) >= 3:
            pts = np.asarray(r.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], True, col, 1, cv2.LINE_AA)
    for ln in cfg.counting_lines:
        if ln.enabled:
            cv2.line(out, (int(ln.p1[0]), int(ln.p1[1])), (int(ln.p2[0]), int(ln.p2[1])), (106, 163, 197), 2, cv2.LINE_AA)

    # Unclassified Motion Blobs (dotted muted amber label)
    for m in motion_regions:
        x1, y1, x2, y2 = [int(round(v)) for v in m.bbox_xyxy]
        _draw_dashed_rect(out, (x1, y1), (x2, y2), (106, 163, 197), 1)
        cv2.putText(out, "MOTION", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (106, 163, 197), 1, cv2.LINE_AA)

    # Observed Detections (solid Slate #7892AD -> BGR (173,146,120))
    det_by_id = {d.detection_id: d for d in detections}
    obs_det_ids = set()
    for obs in observations:
        x1, y1, x2, y2 = [int(round(v)) for v in obs.bbox_xyxy]
        if obs.is_predicted:
            # Explicit dashed outline + [PRED] prefix so predicted locations are never mistaken for observed
            _draw_dashed_rect(out, (x1, y1), (x2, y2), (106, 163, 197), 2)
            cv2.putText(out, "PRED", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (106, 163, 197), 1, cv2.LINE_AA)
        else:
            d = det_by_id.get(obs.detection_id or "")
            if d:
                obs_det_ids.add(d.detection_id)
            lbl = f"{d.class_name if d else ''} {d.raw_score:.2f}" if d else "OBS"
            cv2.rectangle(out, (x1, y1), (x2, y2), (173, 146, 120), 2, cv2.LINE_AA)
            cv2.putText(out, lbl, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (232, 234, 237), 1, cv2.LINE_AA)

    # Remaining untracked detections (when tracker=none)
    for d in detections:
        if d.detection_id in obs_det_ids:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox_xyxy]
        cv2.rectangle(out, (x1, y1), (x2, y2), (173, 146, 120), 2, cv2.LINE_AA)
        cv2.putText(out, f"{d.class_name} {d.raw_score:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (232, 234, 237), 1, cv2.LINE_AA)

    # Historical Trajectory Polylines
    if trajectories:
        for _, pts in trajectories.items():
            if len(pts) >= 2:
                arr_p = np.asarray(pts[-25:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [arr_p], False, (129, 151, 115), 1, cv2.LINE_AA)

    tag = f"M7 DERIVED OVERLAY | F{frame_index} | {'EXAMINED' if examined else 'SAMPLED-SKIP'}"
    if cfg.source_artifact_tier.lower() == "lead":
        tag += " | LEAD-INPUT ANALYSIS"
    cv2.rectangle(out, (6, h - 22), (min(w - 6, 490), h - 4), (17, 19, 21), -1)
    cv2.putText(out, tag, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 222), 1, cv2.LINE_AA)
    return out


class M7VideoRunner:
    """Executes streaming detection, tracking, motion, best-frame crop exports & manifests."""

    def process_video(
        self,
        *,
        job_id: str,
        source_path: Path,
        output_dir: Path,
        cfg: M7AnalysisConfig,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
        m4_transforms_by_frame: Optional[Dict[int, Dict[str, Any]]] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        src = Path(source_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fmts = ["h264_mp4"] if export_formats is None else list(export_formats)

        meta = probe_video(src)
        sha_before = meta.sha256
        ef = min(meta.frame_count - 1, end_frame) if end_frame is not None else meta.frame_count - 1
        sf = max(0, min(ef, int(start_frame)))
        total_range = max(1, ef - sf + 1)

        detector = M7ObjectDetector()
        tracker = MultiObjectTracker(
            tracker_type=cfg.tracker_type,
            high_thresh=cfg.track_high_thresh,
            low_thresh=cfg.track_low_thresh,
            iou_thresh=cfg.track_iou_thresh,
            max_lost=cfg.track_max_lost,
            relink_enabled=cfg.relink_enabled,
        )
        motion_flow = MotionAndFlowAnalyzer(
            motion_method=cfg.motion_method,
            flow_method=cfg.flow_method,
            sensitivity=cfg.motion_sensitivity,
            min_area=cfg.motion_min_area,
        )

        writers: List[AnnotatedVideoWriter] = []
        for fk in fmts:
            ext = "mkv" if fk == "ffv1_mkv" else "mp4"
            writers.append(
                AnnotatedVideoWriter(
                    out_dir / f"annotated_{fk}.{ext}",
                    format_kind=fk,
                    width=meta.width,
                    height=meta.height,
                    fps=meta.fps,
                )
            )

        ledger_path = out_dir / "frame_ledger.jsonl"
        ledger = M7FrameLedgerWriter(ledger_path)

        all_detections: List[DetectionRecord] = []
        per_frame_summary: Dict[int, Dict[str, Any]] = {}
        frames_for_crops: Dict[int, np.ndarray] = {}
        traj_points: Dict[int, List[tuple[int, int]]] = {}
        scene_id = 0
        prev_luma_mean: Optional[float] = None
        proc = psutil.Process(os.getpid())
        peak_rss = 0.0
        t_job0 = time.perf_counter()

        stage_totals = {
            "decode_ms": 0.0,
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "postprocess_ms": 0.0,
            "tracking_ms": 0.0,
            "motion_flow_ms": 0.0,
            "render_encode_ms": 0.0,
        }
        examined_frames: List[int] = []
        skipped_frames: List[int] = []
        models_seen: Dict[str, Dict[str, Any]] = {}

        try:
            t_dec0 = time.perf_counter()
            for idx, pts_us, raw_arr in iter_decoded_frames(src, meta, start_frame=sf, end_frame=ef):
                dec_ms = (time.perf_counter() - t_dec0) * 1000.0
                stage_totals["decode_ms"] += dec_ms
                if cancel_event and cancel_event.is_set():
                    raise JobCancelledError("Cancelled by operator")

                t_frame0 = time.perf_counter()
                bgr8, _ = ensure_bgr_uint8_for_inference(raw_arr, bit_depth=meta.bit_depth)
                raw_sha = compute_array_sha256(raw_arr)
                luma_mean = float(cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY).mean())
                is_cut = False
                if prev_luma_mean is not None and abs(luma_mean - prev_luma_mean) > 55.0:
                    scene_id += 1
                    is_cut = True
                    motion_flow.reset_on_scene_cut()
                prev_luma_mean = luma_mean

                examined = ((idx - sf) % max(1, cfg.sample_stride)) == 0
                frame_dets: List[DetectionRecord] = []
                frame_obs: List[TrackObservation] = []
                motion_list: List[MotionRegionRecord] = []
                flow_list: List[Any] = []

                if examined:
                    examined_frames.append(idx)
                    t_mf0 = time.perf_counter()
                    mf_res = motion_flow.process_frame(
                        bgr8,
                        idx,
                        pts_us,
                        regions=cfg.regions,
                        m4_transform=(m4_transforms_by_frame or {}).get(idx),
                    )
                    stage_totals["motion_flow_ms"] += (time.perf_counter() - t_mf0) * 1000.0
                    motion_list = mf_res["motion_regions"]  # type: ignore[assignment]
                    flow_list = mf_res["flow_vectors"]  # type: ignore[assignment]
                    cam_shift = mf_res["camera_shift_xy"]  # type: ignore[assignment]

                    frame_dets, det_tel = detector.detect_frame(
                        raw_arr, cfg, frame_index=idx, pts_us=pts_us, bit_depth=meta.bit_depth
                    )
                    stage_totals["preprocess_ms"] += float(det_tel.get("preprocess_ms", 0.0))
                    stage_totals["inference_ms"] += float(det_tel.get("inference_ms", 0.0))
                    stage_totals["postprocess_ms"] += float(det_tel.get("postprocess_ms", 0.0))
                    if det_tel.get("model_id"):
                        models_seen[det_tel["model_id"]] = {
                            "model_id": det_tel["model_id"],
                            "weights_sha256": det_tel.get("weights_sha256"),
                            "runtime": det_tel.get("runtime"),
                            "device": det_tel.get("device"),
                        }

                    t_tr0 = time.perf_counter()
                    frame_obs = tracker.update(
                        frame_dets, bgr8, idx, pts_us, scene_id=scene_id, camera_shift_xy=cam_shift  # type: ignore[arg-type]
                    )
                    for tr_st in getattr(tracker, "_active", []):
                        if tr_st.observations and tr_st.observations[-1].frame_index == idx:
                            bx_t = tr_st.observations[-1].bbox_xyxy
                            cx_t = int(round(0.5 * (bx_t[0] + bx_t[2])))
                            cy_t = int(round(0.5 * (bx_t[1] + bx_t[3])))
                            pts_tr = traj_points.setdefault(tr_st.track_id, [])
                            pts_tr.append((cx_t, cy_t))
                            if len(pts_tr) > 40:
                                traj_points[tr_st.track_id] = pts_tr[-40:]
                    stage_totals["tracking_ms"] += (time.perf_counter() - t_tr0) * 1000.0

                    # Keep bounded frame references for best-frame extraction at track completion
                    if frame_obs or frame_dets:
                        frames_for_crops[idx] = raw_arr
                else:
                    skipped_frames.append(idx)

                # Render & encode annotated outputs only when video writers are active
                if writers:
                    t_ren0 = time.perf_counter()
                    ann = render_annotated_frame(
                        bgr8,
                        frame_dets,
                        frame_obs,
                        motion_list,
                        cfg,
                        frame_index=idx,
                        examined=examined,
                        trajectories=traj_points,
                    )
                    for wr in writers:
                        wr.write_frame(ann, pts_us=pts_us)
                    stage_totals["render_encode_ms"] += (time.perf_counter() - t_ren0) * 1000.0

                all_detections.extend(frame_dets)
                obs_cnt = sum(1 for o in frame_obs if not o.is_predicted)
                pred_cnt = sum(1 for o in frame_obs if o.is_predicted)
                f_ms = (time.perf_counter() - t_frame0) * 1000.0
                per_frame_summary[idx] = {
                    "frame_index": idx,
                    "pts_us": pts_us,
                    "examined": examined,
                    "detections": [d.model_dump() for d in frame_dets],
                    "motion_regions": [m.model_dump() for m in motion_list],
                    "flow_vectors": [v.model_dump() for v in flow_list],
                    "predicted_boxes": [o.model_dump() for o in frame_obs if o.is_predicted],
                }
                ledger.write_record(
                    frame_index=idx,
                    pts_us=pts_us,
                    examined=examined,
                    skip_reason=None if examined else f"sample_stride={cfg.sample_stride}",
                    raw_frame_sha256=raw_sha,
                    detections_count=len(frame_dets),
                    observed_tracks_count=obs_cnt,
                    predicted_only_tracks_count=pred_cnt,
                    motion_regions_count=len(motion_list),
                    scene_id=scene_id,
                    is_scene_cut=is_cut,
                    elapsed_ms=f_ms,
                )

                rss_mb = proc.memory_info().rss / (1024 ** 2)
                peak_rss = max(peak_rss, rss_mb)
                done = (idx - sf) + 1
                if progress_cb:
                    el_s = time.perf_counter() - t_job0
                    fps_now = done / max(0.01, el_s)
                    eta = (total_range - done) / max(0.01, fps_now)
                    progress_cb(
                        {
                            "frames_done": done,
                            "frames_total": total_range,
                            "progress_pct": round((done / total_range) * 100.0, 1),
                            "current_frame_index": idx,
                            "elapsed_sec": round(el_s, 2),
                            "fps": round(fps_now, 2),
                            "eta_sec": round(eta, 2),
                            "rss_mb": round(rss_mb, 1),
                            "peak_rss_mb": round(peak_rss, 1),
                        }
                    )
                t_dec0 = time.perf_counter()
        finally:
            try:
                for wr in writers:
                    wr.close()
            finally:
                if not ledger._fp.closed:
                    ledger._fp.close()

        # Finalize tracks, extract immutable best-frame crops, events & structured exports
        tracks: List[TrackRecord] = tracker.finalize_tracks()
        crops_dir = out_dir / "best_frame_crops"
        select_best_frames_for_tracks(
            tracks,
            frames_for_crops,
            top_k=cfg.top_k_best_frames,
            min_height_px=cfg.min_best_frame_height_px,
            dedup_iou_threshold=cfg.dedup_iou_threshold,
            crops_out_dir=crops_dir,
            encode_thumbnails_b64=True,
        )
        events_info = analyze_track_events(tracks, cfg.regions, cfg.counting_lines)

        artifacts: List[Dict[str, Any]] = []
        for wr in writers:
            if wr.out_path.is_file():
                artifacts.append(
                    {
                        "role": f"ANNOTATED_{wr.format_kind.upper()}",
                        "path": str(wr.out_path),
                        "format_kind": wr.format_kind,
                        "size_bytes": wr.out_path.stat().st_size,
                        "sha256": compute_file_sha256(wr.out_path),
                    }
                )

        # Masks export zip when segmentation active
        if cfg.enable_segmentation and any(d.mask_rle for d in all_detections):
            masks_zip = out_dir / "segmentation_masks.zip"
            with zipfile.ZipFile(masks_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for d in all_detections:
                    if d.mask_rle:
                        mk = decode_mask_rle(d.mask_rle) * 255
                        ok, buf = cv2.imencode(".png", mk)
                        if ok:
                            zf.writestr(f"f{d.frame_index:06d}_{d.class_name}_{d.detection_id}.png", buf.tobytes())
            artifacts.append(
                {"role": "SEGMENTATION_MASKS_ZIP", "path": str(masks_zip), "size_bytes": masks_zip.stat().st_size, "sha256": compute_file_sha256(masks_zip)}
            )

        # Best frame crops zip
        crop_files = sorted(crops_dir.glob("*.png")) if crops_dir.is_dir() else []
        if crop_files:
            crops_zip = out_dir / "best_frames_crops.zip"
            with zipfile.ZipFile(crops_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for cf in crop_files:
                    zf.write(cf, arcname=cf.name)
            artifacts.append(
                {"role": "BEST_FRAME_CROPS_ZIP", "path": str(crops_zip), "size_bytes": crops_zip.stat().st_size, "sha256": compute_file_sha256(crops_zip)}
            )

        # Write structured JSON & CSV exports
        det_json_path = out_dir / "detections.json"
        det_json_path.write_text(json.dumps([d.model_dump() for d in all_detections], indent=2), encoding="utf-8")
        artifacts.append({"role": "DETECTIONS_JSON", "path": str(det_json_path), "size_bytes": det_json_path.stat().st_size, "sha256": compute_file_sha256(det_json_path)})

        det_csv_path = out_dir / "detections.csv"
        with open(det_csv_path, "w", newline="", encoding="utf-8") as cfp:
            cw = csv.writer(cfp)
            cw.writerow(["detection_id", "frame_index", "pts_us", "class_name", "raw_score", "x1", "y1", "x2", "y2", "model_id", "source_classification"])
            for d in all_detections:
                cw.writerow([d.detection_id, d.frame_index, d.pts_us, d.class_name, d.raw_score, *d.bbox_xyxy, d.model_id, d.source_classification])
        artifacts.append({"role": "DETECTIONS_CSV", "path": str(det_csv_path), "size_bytes": det_csv_path.stat().st_size, "sha256": compute_file_sha256(det_csv_path)})

        tracks_path = out_dir / "tracks.json"
        tracks_path.write_text(json.dumps([t.model_dump() for t in tracks], indent=2), encoding="utf-8")
        artifacts.append({"role": "TRACKS_JSON", "path": str(tracks_path), "size_bytes": tracks_path.stat().st_size, "sha256": compute_file_sha256(tracks_path)})

        events_path = out_dir / "events.json"
        ev_serializable = {
            "events": [e.model_dump() for e in events_info["events"]],  # type: ignore[union-attr]
            "class_track_counts": events_info["class_track_counts"],
            "line_counts": events_info["line_counts"],
            "region_occupancy_counts": events_info["region_occupancy_counts"],
        }
        events_path.write_text(json.dumps(ev_serializable, indent=2), encoding="utf-8")
        artifacts.append({"role": "EVENTS_JSON", "path": str(events_path), "size_bytes": events_path.stat().st_size, "sha256": compute_file_sha256(events_path)})

        sha_after = compute_file_sha256(src)
        coverage_summary = {
            "requested_range": [sf, ef],
            "total_frames_in_range": total_range,
            "sample_stride": cfg.sample_stride,
            "examined_frame_count": len(examined_frames),
            "skipped_frame_count": len(skipped_frames),
            "examined_frames_sample": examined_frames[:200],
            "skipped_frames_sample": skipped_frames[:200],
            "full_coverage": len(skipped_frames) == 0,
        }
        summary_stats = {
            "total_detections": len(all_detections),
            "total_tracks": len(tracks),
            "class_track_counts": events_info["class_track_counts"],
            "events_count": len(events_info["events"]),  # type: ignore[arg-type]
            "line_counts": events_info["line_counts"],
            "region_occupancy_counts": events_info["region_occupancy_counts"],
            "peak_rss_mb": round(peak_rss, 1),
            "total_elapsed_sec": round(time.perf_counter() - t_job0, 3),
        }
        ledger_info = {
            "path": str(ledger_path),
            "record_count": ledger.count,
            "size_bytes": ledger_path.stat().st_size,
            "sha256": compute_file_sha256(ledger_path),
        }
        manifest = build_m7_manifest(
            job_id=job_id,
            source_meta=meta.to_dict(),
            source_sha256_before=sha_before,
            source_sha256_after=sha_after,
            config=cfg,
            models_used=list(models_seen.values()),
            coverage_summary=coverage_summary,
            stage_timings_summary={k: round(v, 2) for k, v in stage_totals.items()},
            summary_stats=summary_stats,
            ledger_info=ledger_info,
            artifacts=artifacts,
        )
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        artifacts.append({"role": "PROVENANCE_MANIFEST", "path": str(manifest_path), "size_bytes": manifest_path.stat().st_size, "sha256": compute_file_sha256(manifest_path)})

        return {
            "job_id": job_id,
            "manifest": manifest,
            "manifest_path": str(manifest_path),
            "artifacts": artifacts,
            "tracks": [t.model_dump() for t in tracks],
            "events": ev_serializable,
            "per_frame_summary": per_frame_summary,
            "summary": summary_stats,
            "coverage": coverage_summary,
            "stage_timings_ms": {k: round(v, 2) for k, v in stage_totals.items()},
        }
