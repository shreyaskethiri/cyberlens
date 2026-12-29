"""M9 Video Streaming & Interactive Frame Processing Orchestrator (PyAV + Conservative + Neural/GFPGAN/CodeFormer)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.consistency.analyzer import (
    build_uncertainty_report,
    evaluate_forward_degradation_consistency,
)
from m9_standalone.core.types import (
    FaceDetectionRecord,
    FaceOutputClass,
    M9AnalysisConfig,
    M9FaceObservation,
    RestorationAlternativeRecord,
)
from m9_standalone.core.validation import (
    compute_file_sha256,
    ensure_bgr_uint8,
    is_monochrome_or_ir_like,
)
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.frame_selection.selector import select_best_face_observations
from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
from m9_standalone.metrics.evaluator import (
    compute_artifact_flags,
    compute_face_comparison_metrics,
    compute_temporal_consistency,
)
from m9_standalone.models.registry import M9_MODEL_REGISTRY
from m9_standalone.provenance.manifest import M9FrameLedgerWriter, build_m9_manifest
from m9_standalone.quality.assessment import assess_face_source_quality
from m9_standalone.restoration.classical import run_conservative_face_restoration
from m9_standalone.restoration.helpers import (
    build_comparison_contact_sheet,
    detect_scene_cut_mad,
    encode_bgr_to_png_b64,
    temporal_ema_blend,
)
from m9_standalone.restoration.neural import (
    apply_lead_watermark,
    run_codeformer_restoration,
    run_general_neural_restoration,
    run_gfpgan_restoration,
)
from m9_standalone.video.io import (
    AnnotatedVideoWriter,
    decode_single_frame,
    ensure_browser_h264_proxy,
    iter_decoded_frames,
    probe_video,
)


def _iou(a: List[float], b: List[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-3, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-3, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-3, aa + ab - inter)


def _assign_spatial_tracks(items: List[Dict[str, Any]], *, max_missed_frames: int = 12) -> None:
    """Assign frame-exclusive local spatial track IDs using IoU + size ratio + temporal gap expiry (NOT biometric identity)."""
    active_tracks: Dict[str, Dict[str, Any]] = {}
    next_id = 0
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for it in items:
        by_frame.setdefault(int(it["frame_index"]), []).append(it)

    for fidx in sorted(by_frame.keys()):
        # Expire stale tracks that missed too many frames
        stale = [tid for tid, st in active_tracks.items() if (fidx - int(st["last_frame"])) > max_missed_frames]
        for tid in stale:
            active_tracks.pop(tid, None)

        used_tids: set[str] = set()
        frame_items = sorted(by_frame[fidx], key=lambda x: float(x["detection"].raw_score), reverse=True)
        for it in frame_items:
            det: FaceDetectionRecord = it["detection"]
            dw = max(1.0, det.bbox_xyxy[2] - det.bbox_xyxy[0])
            dh = max(1.0, det.bbox_xyxy[3] - det.bbox_xyxy[1])
            d_area = dw * dh
            best_tid = None
            best_iou = 0.25
            for tid, st in active_tracks.items():
                if tid in used_tids:
                    continue
                prev_box = st["bbox"]
                pw = max(1.0, prev_box[2] - prev_box[0])
                ph = max(1.0, prev_box[3] - prev_box[1])
                p_area = pw * ph
                size_ratio = min(d_area, p_area) / max(d_area, p_area)
                if size_ratio < 0.35:
                    continue
                ov = _iou(det.bbox_xyxy, prev_box)
                if ov > best_iou:
                    best_iou = ov
                    best_tid = tid
            if best_tid is None:
                best_tid = f"spatial_track_{next_id}"
                next_id += 1
            used_tids.add(best_tid)
            active_tracks[best_tid] = {"bbox": det.bbox_xyxy, "last_frame": fidx}
            it["local_face_track_id"] = best_tid


def _resolve_effective_config(config: M9AnalysisConfig) -> M9AnalysisConfig:
    """Ensure direct M9AnalysisConfig callers honor restoration_mode & roi_box_xyxy uniformly."""
    updates: Dict[str, Any] = {}
    mode = str(config.restoration_mode or "conservative").lower()
    if mode in ("general_neural", "compare_all") and not config.enable_neural_general:
        updates["enable_neural_general"] = True
    if mode in ("ai_lead", "generative_lead", "lead_neural", "compare_all"):
        if not config.enable_gfpgan and not config.enable_codeformer:
            updates["enable_gfpgan"] = True
            updates["enable_codeformer"] = True
    if config.roi_box_xyxy is not None and not config.enable_roi_filter:
        updates["enable_roi_filter"] = True
    return config.model_copy(update=updates) if updates else config


def _annotate_video_frame(
    frame_bgr: np.ndarray,
    dets: List[Dict[str, Any]],
) -> np.ndarray:
    canvas = frame_bgr.copy()
    for d_item in dets:
        det: FaceDetectionRecord = d_item["detection"]
        q = d_item["quality"]
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        color = (129, 151, 115) if not q.insufficient_source_detail else (106, 163, 197)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{d_item.get('local_face_track_id', det.face_region_id)} ({q.face_width_px}x{q.face_height_px})"
        if q.insufficient_source_detail:
            tag += " [LOW DETAIL]"
        cv2.rectangle(canvas, (x1, max(0, y1 - 20)), (min(canvas.shape[1], x1 + len(tag) * 7 + 10), y1), (24, 27, 31), -1)
        cv2.putText(canvas, tag, (x1 + 4, max(13, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (232, 234, 237), 1, cv2.LINE_AA)
        if det.landmarks is not None:
            lm = det.landmarks
            pt_color = (129, 151, 115) if lm.accepted else (120, 120, 196)
            for px, py in [lm.right_eye, lm.left_eye, lm.nose_tip, lm.mouth_right, lm.mouth_left]:
                cv2.circle(canvas, (int(round(px)), int(round(py))), 2, pt_color, -1)
    return canvas


def _run_restoration_suite_on_observation(
    *,
    raw_crop: np.ndarray,
    aligned_img: np.ndarray,
    geometry: Optional[Any] = None,
    validity_mask: Optional[np.ndarray] = None,
    cfg: M9AnalysisConfig,
    frame_index: int,
    pts_us: Optional[int],
    mono_ir: bool,
    multiframe_fused_bgr: Optional[np.ndarray] = None,
    include_b64: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, RestorationAlternativeRecord]]:
    """Run requested restoration branches on one facial region and gather metrics, residuals & classes."""
    variant_imgs: Dict[str, np.ndarray] = {}
    records: Dict[str, RestorationAlternativeRecord] = {}

    # 1. Original untouched unaligned source crop + optional aligned preview
    variant_imgs["original_crop"] = raw_crop
    records["original_crop"] = RestorationAlternativeRecord(
        variant_id="original_crop",
        display_name="Original Unaligned Source Crop",
        operation_or_model="raw_observation",
        parameters={"coordinate_space": "native_source_pixels"},
        output_wh=(int(raw_crop.shape[1]), int(raw_crop.shape[0])),
        output_class=FaceOutputClass.ORIGINAL_OBSERVATION,
        effective_tier="evidentiary" if cfg.source_artifact_tier == "evidentiary" else "lead",
        watermarked=False,
        image_b64=encode_bgr_to_png_b64(raw_crop) if include_b64 else None,
        comparison_vs_original={"pixel_mad_vs_orig": 0.0, "ssim_vs_orig": 1.0, "unsupported_detail_addition_fraction": 0.0},
    )

    # Aligned canvas baseline
    variant_imgs["aligned_source"] = aligned_img
    records["aligned_source"] = RestorationAlternativeRecord(
        variant_id="aligned_source",
        display_name="Aligned Face Coordinate Grid",
        operation_or_model="5pt_alignment_or_pad",
        parameters={"size": aligned_img.shape[0], "interpolation": cfg.alignment_interpolation},
        output_wh=(int(aligned_img.shape[1]), int(aligned_img.shape[0])),
        output_class=FaceOutputClass.ORIGINAL_OBSERVATION,
        effective_tier="evidentiary" if cfg.source_artifact_tier == "evidentiary" else "lead",
        watermarked=False,
        image_b64=encode_bgr_to_png_b64(aligned_img) if include_b64 else None,
    )

    # 2. Conservative Conventional Restoration (M5 photometric + M6 classical detail)
    t_c0 = time.perf_counter()
    base_for_cons = aligned_img if cfg.enable_alignment else raw_crop
    geom_for_cons = geometry if cfg.enable_alignment else None
    mask_for_cons = validity_mask if cfg.enable_alignment else None
    cons_res = run_conservative_face_restoration(base_for_cons, cfg, frame_index=frame_index, pts_us=pts_us)
    cons_bgr = cons_res["restored_bgr"]
    t_c1 = (time.perf_counter() - t_c0) * 1000.0
    variant_imgs["conservative"] = cons_bgr
    records["conservative"] = RestorationAlternativeRecord(
        variant_id="conservative",
        display_name="Conservative Enhancement (M5 + M6 Classical)",
        operation_or_model=",".join(cons_res["applied_steps"]) or "conservative_passthrough",
        parameters={"photometric_ops": cfg.photometric_ops, "detail_ops": cfg.detail_ops},
        output_wh=(int(cons_bgr.shape[1]), int(cons_bgr.shape[0])),
        output_class=FaceOutputClass.CONVENTIONAL_DERIVATIVE,
        effective_tier="evidentiary" if cfg.source_artifact_tier == "evidentiary" else "lead",
        watermarked=False,
        image_b64=encode_bgr_to_png_b64(cons_bgr) if include_b64 else None,
        artifact_metrics=compute_artifact_flags(cons_bgr, base_for_cons),
        comparison_vs_original=compute_face_comparison_metrics(cons_bgr, base_for_cons),
        forward_degradation_residual=evaluate_forward_degradation_consistency(
            cons_bgr,
            raw_crop,
            geometry=geom_for_cons,
            validity_mask=mask_for_cons,
        ),
        warnings=list(cons_res["warnings"]),
        elapsed_ms=round(t_c1, 2),
    )

    # 3. Compatible Multi-Frame Fusion Result (if constructed)
    if multiframe_fused_bgr is not None:
        mf_cons = run_conservative_face_restoration(multiframe_fused_bgr, cfg, frame_index=frame_index, pts_us=pts_us)["restored_bgr"]
        variant_imgs["multiframe_fused"] = mf_cons
        records["multiframe_fused"] = RestorationAlternativeRecord(
            variant_id="multiframe_fused",
            display_name="Compatible Multi-Frame Fusion (+Conservative)",
            operation_or_model=f"multiframe_{cfg.multiframe_method}",
            parameters={"method": cfg.multiframe_method, "top_k": cfg.top_k_frames},
            output_wh=(int(mf_cons.shape[1]), int(mf_cons.shape[0])),
            output_class=FaceOutputClass.MULTIFRAME_RECONSTRUCTION,
            effective_tier="evidentiary" if cfg.source_artifact_tier == "evidentiary" else "lead",
            watermarked=False,
            image_b64=encode_bgr_to_png_b64(mf_cons) if include_b64 else None,
            artifact_metrics=compute_artifact_flags(mf_cons, aligned_img),
            comparison_vs_original=compute_face_comparison_metrics(mf_cons, aligned_img),
            forward_degradation_residual=evaluate_forward_degradation_consistency(
                mf_cons,
                raw_crop,
                geometry=geometry,
                validity_mask=validity_mask,
            ),
            warnings=["MULTIFRAME_NONIDENTITY_WARNING: Fused from spatially compatible accepted frames; confirm operator grouping."],
        )

    ai_input = multiframe_fused_bgr if multiframe_fused_bgr is not None else aligned_img

    # 4. General Neural Task-Specific Restoration (M6)
    if cfg.enable_neural_general:
        try:
            gen_bgr, gen_rec = run_general_neural_restoration(
                ai_input,
                cfg.neural_general_op,
                raw_crop_for_residual=raw_crop,
                geometry=geometry,
                validity_mask=validity_mask,
                is_ir_monochrome=mono_ir,
                watermark=cfg.watermark_lead_exports,
            )
            disp_gen = apply_lead_watermark(gen_bgr, "AI-RECONSTRUCTED — NOT FOR IDENTIFICATION (NEURAL)") if cfg.watermark_lead_exports else gen_bgr
            gen_rec.image_b64 = encode_bgr_to_png_b64(disp_gen) if include_b64 else None
            variant_imgs[gen_rec.variant_id] = gen_bgr
            records[gen_rec.variant_id] = gen_rec
        except Exception as exc:
            records[cfg.neural_general_op] = RestorationAlternativeRecord(
                variant_id=cfg.neural_general_op,
                display_name=cfg.neural_general_op,
                operation_or_model=cfg.neural_general_op,
                output_wh=(ai_input.shape[1], ai_input.shape[0]),
                output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
                effective_tier="lead",
                error=str(exc),
            )

    # 5. GFPGAN v1.4 Generative Facial Prior
    if cfg.enable_gfpgan:
        try:
            gfp_bgr, gfp_rec = run_gfpgan_restoration(
                ai_input,
                raw_crop_for_residual=raw_crop,
                geometry=geometry,
                validity_mask=validity_mask,
                blend=cfg.gfpgan_blend,
                watermark=cfg.watermark_lead_exports,
                is_ir_monochrome=mono_ir,
            )
            disp_gfp = apply_lead_watermark(gfp_bgr, f"AI-RECONSTRUCTED — NOT FOR ID (GFPGAN b={cfg.gfpgan_blend:.2f})") if cfg.watermark_lead_exports else gfp_bgr
            gfp_rec.image_b64 = encode_bgr_to_png_b64(disp_gfp) if include_b64 else None
            variant_imgs["gfpgan_v1_4"] = gfp_bgr
            records["gfpgan_v1_4"] = gfp_rec
        except Exception as exc:
            records["gfpgan_v1_4"] = RestorationAlternativeRecord(
                variant_id="gfpgan_v1_4",
                display_name="GFPGAN v1.4",
                operation_or_model="gfpgan_v1_4",
                output_wh=(ai_input.shape[1], ai_input.shape[0]),
                output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
                effective_tier="lead",
                error=str(exc),
            )

    # 6. CodeFormer Multi-Fidelity Generative Facial Prior
    if cfg.enable_codeformer:
        try:
            cf_map = run_codeformer_restoration(
                ai_input,
                raw_crop_for_residual=raw_crop,
                geometry=geometry,
                validity_mask=validity_mask,
                fidelity_weights=cfg.codeformer_fidelity_weights,
                watermark=cfg.watermark_lead_exports,
                is_ir_monochrome=mono_ir,
            )
            for w_val, (cf_bgr, cf_rec) in cf_map.items():
                disp_cf = apply_lead_watermark(cf_bgr, f"AI-RECONSTRUCTED — NOT FOR ID (CODEFORMER w={w_val:.2f})") if cfg.watermark_lead_exports else cf_bgr
                cf_rec.image_b64 = encode_bgr_to_png_b64(disp_cf) if include_b64 else None
                variant_imgs[cf_rec.variant_id] = cf_bgr
                records[cf_rec.variant_id] = cf_rec
        except Exception as exc:
            records["codeformer_error"] = RestorationAlternativeRecord(
                variant_id="codeformer_error",
                display_name="CodeFormer",
                operation_or_model="codeformer_v0_1",
                output_wh=(ai_input.shape[1], ai_input.shape[0]),
                output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
                effective_tier="lead",
                error=str(exc),
            )

    return variant_imgs, records


def process_single_frame_region(
    frame_bgr: np.ndarray,
    config: M9AnalysisConfig,
    *,
    frame_index: int = 0,
    pts_us: Optional[int] = None,
    source_sha256: str = "",
    m7_person_boxes: Optional[List[List[float]]] = None,
) -> Tuple[List[M9FaceObservation], Dict[str, Dict[str, np.ndarray]]]:
    """Process one frame interactively across detection/ROI -> alignment -> quality -> conservative/neural/GFPGAN/CodeFormer."""
    config = _resolve_effective_config(config)
    dets = detect_faces_in_frame(
        frame_bgr,
        frame_index=frame_index,
        pts_us=pts_us,
        detector_id=config.detector_id,
        runtime=config.detector_runtime,
        score_thresh=config.detector_conf,
        nms_thresh=config.detector_nms_iou,
        roi_xyxy=config.roi_box_xyxy,
        manual_box_xyxy=config.manual_bbox_xyxy,
        enable_m7_person_zoom=config.enable_m7_person_zoom,
        m7_person_boxes=m7_person_boxes,
        prefer_m7_person_rois=config.prefer_m7_person_rois,
    )
    observations: List[M9FaceObservation] = []
    img_maps: Dict[str, Dict[str, np.ndarray]] = {}
    mono_ir = is_monochrome_or_ir_like(frame_bgr)

    for idx, det in enumerate(dets):
        raw_crop, aligned_img, valid_mask, geom = align_face_crop_5pt(
            frame_bgr,
            det.bbox_xyxy,
            det.landmarks,
            aligned_size=config.aligned_size,
            margin_ratio=config.crop_margin_ratio,
            interpolation=config.alignment_interpolation,
            enable_alignment=config.enable_alignment,
        )
        if raw_crop.size == 0:
            continue
        qual = assess_face_source_quality(raw_crop, landmarks=det.landmarks, validity_coverage=geom.validity_coverage)
        variant_imgs, alts = _run_restoration_suite_on_observation(
            raw_crop=raw_crop,
            aligned_img=aligned_img,
            geometry=geom,
            validity_mask=valid_mask,
            cfg=config,
            frame_index=frame_index,
            pts_us=pts_us,
            mono_ir=mono_ir,
            include_b64=True,
        )
        uncert = build_uncertainty_report(qual, alts)
        obs_id = f"obs_f{frame_index}_{idx}"
        img_maps[obs_id] = variant_imgs
        observations.append(
            M9FaceObservation(
                observation_id=obs_id,
                local_face_track_id=f"spatial_track_{idx}",
                source_artifact_sha256=source_sha256,
                frame_indices_used=[frame_index],
                timestamps_us=[pts_us],
                detection=det,
                geometry=geom,
                quality=qual,
                candidate_frames=[
                    {
                        "frame_index": frame_index,
                        "pts_us": pts_us,
                        "accepted": True,
                        "composite_rank_score": qual.composite_rank_score,
                        "usability_verdict": qual.usability_verdict,
                        "thumb_b64": encode_bgr_to_png_b64(cv2.resize(raw_crop, (96, 96))),
                    }
                ],
                alternatives=alts,
                uncertainty_analysis=uncert,
                provenance={
                    "restoration_mode": config.restoration_mode,
                    "biometric_identity_enabled": False,
                    "is_monochrome_ir": mono_ir,
                },
            )
        )
    return observations, img_maps


def process_video_face_pipeline(
    *,
    job_id: str,
    input_path: Path,
    output_dir: Path,
    config: M9AnalysisConfig,
    export_formats: Optional[List[str]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    m7_person_boxes_by_frame: Optional[Dict[int, List[List[float]]]] = None,
) -> Dict[str, Any]:
    """Stream video via PyAV, rank facial regions, restore conservatively & optionally generate labeled LEAD outputs."""
    t_job0 = time.perf_counter()
    config = _resolve_effective_config(config)
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_formats = ["h264_mp4"] if export_formats is None else list(export_formats)

    meta = probe_video(in_path)
    sha_before = meta.sha256
    end_frame = config.end_frame if config.end_frame is not None else max(0, meta.frame_count - 1)
    end_frame = min(max(0, meta.frame_count - 1), end_frame)

    ledger = M9FrameLedgerWriter(out_dir / "m9_frame_ledger.jsonl")
    writers: List[AnnotatedVideoWriter] = []
    try:
        raw_observations: List[Dict[str, Any]] = []
        detections_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        stage_timings = {"decode_and_detect_ms": 0.0, "selection_and_fusion_ms": 0.0, "restoration_ms": 0.0, "export_ms": 0.0}

        t_dec0 = time.perf_counter()
        examined_count = 0
        total_to_visit = max(1, (end_frame - config.start_frame) + 1)

        for fidx, pts_us, frame_native in iter_decoded_frames(in_path, meta, start_frame=config.start_frame, end_frame=end_frame):
            if cancel_check and cancel_check():
                raise InterruptedError("M9 job cancelled by operator")

            raw_sha = hashlib.sha256(frame_native.tobytes()).hexdigest()
            bgr8, _ = ensure_bgr_uint8(frame_native, bit_depth=meta.bit_depth)

            if config.target_frames is not None and fidx not in config.target_frames:
                ledger.write_record(frame_index=fidx, pts_us=pts_us, examined=False, skip_reason="NOT_IN_TARGET_FRAMES", raw_frame_sha256=raw_sha, faces_detected=0, lead_outputs_generated=0, elapsed_ms=0.0)
                continue
            if (fidx - config.start_frame) % max(1, config.sample_stride) != 0 and config.target_frames is None:
                ledger.write_record(frame_index=fidx, pts_us=pts_us, examined=False, skip_reason=f"STRIDE_{config.sample_stride}", raw_frame_sha256=raw_sha, faces_detected=0, lead_outputs_generated=0, elapsed_ms=0.0)
                continue

            tf0 = time.perf_counter()
            frame_m7_boxes = m7_person_boxes_by_frame.get(fidx) if m7_person_boxes_by_frame is not None else None
            dets = detect_faces_in_frame(
                bgr8,
                frame_index=fidx,
                pts_us=pts_us,
                detector_id=config.detector_id,
                runtime=config.detector_runtime,
                score_thresh=config.detector_conf,
                nms_thresh=config.detector_nms_iou,
                roi_xyxy=config.roi_box_xyxy,
                manual_box_xyxy=config.manual_bbox_xyxy,
                enable_m7_person_zoom=config.enable_m7_person_zoom,
                m7_person_boxes=frame_m7_boxes,
                prefer_m7_person_rois=config.prefer_m7_person_rois,
            )
            examined_count += 1
            frame_items: List[Dict[str, Any]] = []
            mono_ir_frame = is_monochrome_or_ir_like(bgr8)
            frame_thumb_gray = cv2.resize(cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) / 255.0
            for det in dets:
                raw_crop, aligned_img, valid_mask, geom = align_face_crop_5pt(
                    bgr8,
                    det.bbox_xyxy,
                    det.landmarks,
                    aligned_size=config.aligned_size,
                    margin_ratio=config.crop_margin_ratio,
                    interpolation=config.alignment_interpolation,
                    enable_alignment=config.enable_alignment,
                )
                if raw_crop.size == 0:
                    continue
                qual = assess_face_source_quality(raw_crop, landmarks=det.landmarks, validity_coverage=geom.validity_coverage)
                item = {
                    "frame_index": fidx,
                    "pts_us": pts_us,
                    "frame_thumb_gray": frame_thumb_gray,
                    "is_monochrome_ir": mono_ir_frame,
                    "detection": det,
                    "raw_crop": raw_crop,
                    "aligned_img": aligned_img,
                    "validity_mask": valid_mask,
                    "geometry": geom,
                    "quality": qual,
                }
                raw_observations.append(item)
                frame_items.append(item)

            detections_by_frame[fidx] = frame_items
            elapsed_f = (time.perf_counter() - tf0) * 1000.0
            ledger.write_record(frame_index=fidx, pts_us=pts_us, examined=True, skip_reason=None, raw_frame_sha256=raw_sha, faces_detected=len(frame_items), lead_outputs_generated=0, elapsed_ms=elapsed_f)

            if progress_cb:
                pct = min(45.0, ((fidx - config.start_frame + 1) / float(total_to_visit)) * 45.0)
                progress_cb({"stage": "detection_alignment", "progress_pct": round(pct, 1), "frame_index": fidx, "faces_found": len(raw_observations), "frames_done": fidx - config.start_frame + 1, "frames_total": total_to_visit})

        stage_timings["decode_and_detect_ms"] = round((time.perf_counter() - t_dec0) * 1000.0, 2)

        # Group into local spatial tracks (non-biometric)
        _assign_spatial_tracks(raw_observations)
        tracks: Dict[str, List[Dict[str, Any]]] = {}
        for item in raw_observations:
            tracks.setdefault(item["local_face_track_id"], []).append(item)

        final_observations: List[M9FaceObservation] = []
        variants_dir = out_dir / "variants"
        variants_dir.mkdir(parents=True, exist_ok=True)
        artifacts: List[Dict[str, Any]] = []

        if progress_cb:
            progress_cb({"stage": "selection_fusion_restoration", "progress_pct": 50.0, "tracks": len(tracks), "frames_done": total_to_visit, "frames_total": total_to_visit})

        sel_elapsed_s = 0.0
        rest_elapsed_s = 0.0
        n_tracks = max(1, len(tracks))

        for t_idx, (track_id, items) in enumerate(tracks.items()):
            if cancel_check and cancel_check():
                raise InterruptedError("M9 job cancelled by operator")

            t_s0 = time.perf_counter()
            items_sorted = sorted(items, key=lambda x: int(x["frame_index"]))
            sel = select_best_face_observations(items_sorted, top_n=config.top_k_frames)
            accepted = sel["accepted"]
            rejected = sel["rejected"]
            best_item = accepted[0] if accepted else max(items_sorted, key=lambda x: float(x["quality"].composite_rank_score))

            mf_res = None
            fused_bgr = None
            if config.enable_multiframe_fusion and len(accepted) >= 2:
                ordered_for_fuse = [best_item] + [a for a in accepted if a is not best_item]
                mf_res = fuse_compatible_face_observations(ordered_for_fuse, method=config.multiframe_method)
                if mf_res.get("applied") and mf_res.get("fused_bgr") is not None:
                    fused_bgr = mf_res["fused_bgr"]
            sel_elapsed_s += (time.perf_counter() - t_s0)

            t_r0 = time.perf_counter()
            cons_track_imgs: List[np.ndarray] = []
            ema_prev_crop: Optional[np.ndarray] = None
            prev_thumb_gray: Optional[np.ndarray] = None
            for seq_item in items_sorted[:12]:
                seq_base = seq_item["aligned_img"] if config.enable_alignment else seq_item["raw_crop"]
                c_res = run_conservative_face_restoration(seq_base, config, frame_index=seq_item["frame_index"], pts_us=seq_item["pts_us"])["restored_bgr"]
                if config.enable_temporal_smoothing:
                    cur_tg = seq_item["frame_thumb_gray"]
                    scut = prev_thumb_gray is None or float(np.mean(np.abs(prev_thumb_gray - cur_tg))) >= 0.24
                    c_res = temporal_ema_blend(ema_prev_crop, c_res, alpha=config.temporal_ema_alpha, is_scene_cut=scut)
                    ema_prev_crop = c_res
                    prev_thumb_gray = cur_tg
                cons_track_imgs.append(c_res)
            temp_metrics = compute_temporal_consistency(cons_track_imgs)

            mono_ir = bool(best_item.get("is_monochrome_ir", False))
            variant_imgs, alts = _run_restoration_suite_on_observation(
                raw_crop=best_item["raw_crop"],
                aligned_img=best_item["aligned_img"],
                geometry=best_item["geometry"],
                validity_mask=best_item["validity_mask"],
                cfg=config,
                frame_index=int(best_item["frame_index"]),
                pts_us=best_item["pts_us"],
                mono_ir=mono_ir,
                multiframe_fused_bgr=fused_bgr,
                include_b64=True,
            )

            sheet_tuple = {
                k: (variant_imgs[k], alts[k].display_name, alts[k].output_class.value)
                for k in alts.keys()
                if k in variant_imgs
            }
            sheet_img = build_comparison_contact_sheet(sheet_tuple, tile_size=240)
            sheet_path = variants_dir / f"{track_id}_comparison_sheet.png"
            cv2.imwrite(str(sheet_path), sheet_img)
            artifacts.append({"role": f"{track_id}_comparison_sheet", "path": str(sheet_path), "sha256": compute_file_sha256(sheet_path)})

            for vkey, vimg in variant_imgs.items():
                vrec = alts[vkey]
                save_img = apply_lead_watermark(vimg, f"AI-RECONSTRUCTED — NOT FOR ID ({vkey.upper()})") if (vrec.effective_tier == "lead" and vrec.watermarked) else vimg
                vpath = variants_dir / f"{track_id}_{vkey}.png"
                cv2.imwrite(str(vpath), save_img)
                artifacts.append({"role": f"{track_id}_{vkey}", "path": str(vpath), "output_class": vrec.output_class.value, "sha256": compute_file_sha256(vpath)})

            rest_elapsed_s += (time.perf_counter() - t_r0)

            cand_summaries = [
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
            ]
            rej_summaries = [
                {
                    "frame_index": int(r["frame_index"]),
                    "accepted": False,
                    "rejection_reasons": r["rejection_reasons"],
                    "composite_rank_score": r["quality"].composite_rank_score,
                }
                for r in rejected
            ]
            uncert = build_uncertainty_report(
                best_item["quality"],
                alts,
                continuity_uncertain=bool(sel["continuity_uncertain"]),
                temporal_consistency=temp_metrics,
            )
            obs = M9FaceObservation(
                observation_id=f"obs_{track_id}",
                local_face_track_id=track_id,
                source_artifact_sha256=sha_before,
                frame_indices_used=[int(it["frame_index"]) for it in (accepted or [best_item])],
                timestamps_us=[it["pts_us"] for it in (accepted or [best_item])],
                detection=best_item["detection"],
                geometry=best_item["geometry"],
                quality=best_item["quality"],
                candidate_frames=cand_summaries,
                rejected_frames=rej_summaries,
                alternatives=alts,
                multiframe_provenance={k: v for k, v in mf_res.items() if k != "fused_bgr"} if mf_res else None,
                temporal_consistency=temp_metrics,
                uncertainty_analysis=uncert,
                operator_confirmation={"group_confirmed": False, "continuity_notes": sel["continuity_notes"]},
                provenance={"restoration_mode": config.restoration_mode, "biometric_identity_enabled": False, "is_monochrome_ir": mono_ir},
            )
            final_observations.append(obs)
            if progress_cb:
                pct = 50.0 + ((t_idx + 1) / float(n_tracks)) * 28.0
                progress_cb({"stage": "restoring_facial_regions", "progress_pct": round(pct, 1), "tracks_done": t_idx + 1, "tracks_total": len(tracks)})

        stage_timings["selection_and_fusion_ms"] = round(sel_elapsed_s * 1000.0, 2)
        stage_timings["restoration_ms"] = round(rest_elapsed_s * 1000.0, 2)

        # Export annotated H.264 / H.265 / FFV1 playback videos
        t_exp0 = time.perf_counter()
        for fmt in export_formats:
            ext = "mkv" if fmt == "ffv1_mkv" else "mp4"
            out_vid = out_dir / f"m9_annotated_{fmt}.{ext}"
            writers.append(AnnotatedVideoWriter(out_vid, format_kind=fmt, width=meta.width, height=meta.height, fps=meta.fps))

        if writers:
            for fidx, pts_us, frame_native in iter_decoded_frames(in_path, meta, start_frame=config.start_frame, end_frame=end_frame):
                if cancel_check and cancel_check():
                    raise InterruptedError("M9 job cancelled by operator")
                bgr8, _ = ensure_bgr_uint8(frame_native, bit_depth=meta.bit_depth)
                ann = _annotate_video_frame(bgr8, detections_by_frame.get(fidx, []))
                for w in writers:
                    w.write_frame(ann, pts_us=pts_us)
                if progress_cb and ((fidx - config.start_frame) % 15 == 0 or fidx == end_frame):
                    pct = 78.0 + ((fidx - config.start_frame + 1) / float(total_to_visit)) * 18.0
                    progress_cb({"stage": "exporting_annotated_video", "progress_pct": round(min(96.0, pct), 1), "frame_index": fidx, "frames_done": fidx - config.start_frame + 1, "frames_total": total_to_visit})
            for w in writers:
                winfo = w.close()
                artifacts.append({"role": f"annotated_video_{winfo['format_kind']}", **winfo})
            writers.clear()

        proxy_path, proxy_created = ensure_browser_h264_proxy(in_path, out_dir, meta)
        ledger_info = ledger.close()
        artifacts.append({"role": "frame_ledger", **ledger_info})

        csv_path = out_dir / "m9_observations.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["observation_id", "track_id", "best_frame", "bbox_xyxy", "width_px", "height_px", "usability_verdict", "insufficient_detail", "variants"])
            for o in final_observations:
                writer.writerow([
                    o.observation_id,
                    o.local_face_track_id,
                    o.detection.frame_index,
                    o.detection.bbox_xyxy,
                    o.quality.face_width_px,
                    o.quality.face_height_px,
                    o.quality.usability_verdict,
                    o.quality.insufficient_source_detail,
                    ",".join(o.alternatives.keys()),
                ])
        artifacts.append({"role": "observations_csv", "path": str(csv_path), "sha256": compute_file_sha256(csv_path)})

        obs_compact = []
        for o in final_observations:
            d = o.model_dump()
            for v in d["alternatives"].values():
                v["image_b64"] = None
            for c in d["candidate_frames"]:
                c["thumb_b64"] = None
            obs_compact.append(d)

        results_json_path = out_dir / "m9_results.json"
        results_json_path.write_text(json.dumps({"job_id": job_id, "observations": obs_compact}, indent=2), encoding="utf-8")
        artifacts.append({"role": "results_json", "path": str(results_json_path), "sha256": compute_file_sha256(results_json_path)})

        stage_timings["export_ms"] = round((time.perf_counter() - t_exp0) * 1000.0, 2)
        stage_timings["total_ms"] = round((time.perf_counter() - t_job0) * 1000.0, 2)

        sha_after = compute_file_sha256(in_path)
        models_used = []
        if config.detector_id in M9_MODEL_REGISTRY:
            spec = M9_MODEL_REGISTRY[config.detector_id]
            models_used.append({"model_id": spec.model_id, "sha256": spec.expected_sha256, "license": spec.license_name, "tier": spec.tier})
        if config.enable_gfpgan:
            spec = M9_MODEL_REGISTRY["gfpgan_v1_4"]
            models_used.append({"model_id": spec.model_id, "sha256": spec.expected_sha256, "license": spec.license_name, "tier": spec.tier})
        if config.enable_codeformer:
            spec = M9_MODEL_REGISTRY["codeformer_v0_1"]
            models_used.append({"model_id": spec.model_id, "sha256": spec.expected_sha256, "license": spec.license_name, "tier": spec.tier})

        manifest = build_m9_manifest(
            job_id=job_id,
            source_meta=meta.to_dict(),
            sha_before=sha_before,
            sha_after=sha_after,
            config=config,
            models_used=models_used,
            coverage={"total_source_frames": meta.frame_count, "examined_frames": examined_count, "start_frame": config.start_frame, "end_frame": end_frame, "sample_stride": config.sample_stride},
            summary={"tracks_count": len(final_observations), "total_detections": len(raw_observations), "insufficient_detail_tracks": sum(1 for o in final_observations if o.quality.insufficient_source_detail)},
            stage_timings_ms=stage_timings,
            ledger_info=ledger_info,
            artifacts=artifacts,
        )
        manifest_path = out_dir / "m9_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if progress_cb:
            progress_cb({"stage": "completed", "progress_pct": 100.0, "tracks": len(final_observations), "frames_done": total_to_visit, "frames_total": total_to_visit})

        return {
            "job_id": job_id,
            "video_metadata": meta.to_dict(),
            "browser_video_path": str(proxy_path),
            "browser_proxy_generated": proxy_created,
            "observations": [o.model_dump() for o in final_observations],
            "manifest": manifest,
            "artifacts": artifacts,
        }
    finally:
        ledger.close()
        for w in writers:
            try:
                if not w._closed and getattr(w, "_container", None) is not None:
                    w._container.close()
                    w._closed = True
            except Exception:
                pass
