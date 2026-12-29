"""End-to-End M8 ALPR Pipeline: Detection -> Rectification -> Quality Gate -> Restoration -> Fusion -> Multi-OCR -> Grammar."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid
import zipfile

import cv2
import numpy as np
import psutil

from m8_standalone.core.types import (
    EngineReadRecord,
    GrammarInfluenceReport,
    M8AnalysisConfig,
    M8PlateObservation,
    PlateDetectionRecord,
    PlateQualityMetrics,
    PlateRectificationResult,
)
from m8_standalone.core.validation import (
    compute_array_sha256,
    compute_file_sha256,
    encode_crop_png_b64,
    ensure_bgr_uint8,
    safe_crop_xyxy,
)
from m8_standalone.detection.detector import M8PlateDetector
from m8_standalone.frame_selection.quality import assess_plate_crop_quality, select_top_plate_frames
from m8_standalone.fusion.multiframe_plate import fuse_aligned_plate_crops
from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify, split_double_line_plate
from m8_standalone.provenance.manifest import M8FrameLedgerWriter, build_m8_manifest
from m8_standalone.recognition.grammar import solve_plate_hypotheses
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite, aggregate_multiframe_ocr
from m8_standalone.recognition.native_script import inspect_native_plate_text
from m8_standalone.restoration.plate_restorer import restore_plate_crop_branches
from m8_standalone.tracking.plate_tracker import ShortWindowPlateTracker
from m8_standalone.validation.status_gate import determine_plate_status_and_classification
from m8_standalone.video.io import (
    AnnotatedVideoWriter,
    iter_decoded_frames,
    probe_video,
)


def _crop_to_ocr_input(crop: np.ndarray, layout_type: str) -> np.ndarray:
    if layout_type == "double_line" and crop.size > 0:
        _, _, strip = split_double_line_plate(crop)
        return strip
    return crop


def _candidate_crop_item(
    frame_bgr: np.ndarray, detection: PlateDetectionRecord, frame_index: int, pts_us: Optional[int]
) -> Dict[str, Any]:
    """Retain the source crop needed for later OCR, not its entire decoded frame."""
    return {
        "frame_index": frame_index,
        "pts_us": pts_us,
        "raw_crop": safe_crop_xyxy(frame_bgr, detection.bbox_xyxy, pad_ratio=0.06),
        "tight_crop": safe_crop_xyxy(frame_bgr, detection.bbox_xyxy, pad_ratio=0.0),
        "detection": detection,
    }


def _process_peak_memory_mb(process: psutil.Process) -> float:
    """Use the OS high-water working set on Windows; otherwise sample RSS."""
    info = process.memory_info()
    return float(max(info.rss, getattr(info, "peak_wset", info.rss))) / (1024 ** 2)


def evaluate_plate_candidates(
    items: Sequence[Dict[str, Any]],
    cfg: M8AnalysisConfig,
    *,
    ocr_suite: Optional[M8OcrEngineSuite] = None,
    source_sha256: str = "",
    local_plate_track_id: Optional[str] = None,
    save_crops_dir: Optional[Path] = None,
    selected_frame_indices: Optional[Sequence[int]] = None,
) -> M8PlateObservation:
    """Evaluate 1 or N observations of the same plate track across geometry, restoration, fusion, OCR & grammar."""
    suite = ocr_suite or M8OcrEngineSuite()
    evaluated: List[Dict[str, Any]] = []

    for item in items:
        fidx = int(item["frame_index"])
        pts_us = item.get("pts_us")
        det: PlateDetectionRecord = item["detection"]
        raw_crop = item.get("raw_crop")
        if raw_crop is None:
            raw_crop = safe_crop_xyxy(item["frame_bgr"], det.bbox_xyxy, pad_ratio=0.06)
        elif not isinstance(raw_crop, np.ndarray):
            raise ValueError("Candidate raw crop must be a decoded image array")
        tight_crop = item.get("tight_crop")
        if tight_crop is None and "frame_bgr" in item:
            tight_crop = safe_crop_xyxy(item["frame_bgr"], det.bbox_xyxy, pad_ratio=0.0)
        if tight_crop is not None and (not isinstance(tight_crop, np.ndarray) or tight_crop.size == 0):
            raise ValueError("Candidate tight crop must be a non-empty decoded image array")
        local_corners = None
        if cfg.manual_corners_px and len(cfg.manual_corners_px) == 4:
            # Convert full-frame manual corners relative to padded crop origin
            bw = max(1.0, det.bbox_xyxy[2] - det.bbox_xyxy[0])
            bh = max(1.0, det.bbox_xyxy[3] - det.bbox_xyxy[1])
            ox = max(0, int(np.floor(det.bbox_xyxy[0] - bw * 0.06)))
            oy = max(0, int(np.floor(det.bbox_xyxy[1] - bh * 0.06)))
            local_corners = [[float(cx) - ox, float(cy) - oy] for cx, cy in cfg.manual_corners_px]

        rect_crop, rect_res = detect_plate_quad_and_rectify(
            raw_crop,
            interpolation=cfg.rectification_interpolation,
            force_layout=cfg.force_layout,
            manual_corners_local=local_corners,
            apply_homography=cfg.enable_rectification,
        )
        qual = assess_plate_crop_quality(
            rect_crop if rect_crop.size > 0 else raw_crop,
            layout_type=rect_res.layout_type,
            perspective_skew_deg=rect_res.perspective_skew_deg,
        )
        evaluated.append(
            {
                "frame_index": fidx,
                "pts_us": pts_us,
                "detection": det,
                "raw_crop": raw_crop,
                "tight_crop": tight_crop,
                "rect_crop": rect_crop,
                "rect_res": rect_res,
                "quality": qual,
            }
        )

    # Filter if manual operator selection subset passed
    if selected_frame_indices is not None:
        sel_set = set(int(x) for x in selected_frame_indices)
        filtered = [e for e in evaluated if e["frame_index"] in sel_set]
        if filtered:
            evaluated = filtered

    split_q = select_top_plate_frames(evaluated, top_k=cfg.top_k_frames)
    accepted = split_q["accepted"]
    rejected = split_q["rejected"]
    best_item = accepted[0] if accepted else evaluated[0]

    best_qual: PlateQualityMetrics = best_item["quality"]
    best_rect: PlateRectificationResult = best_item["rect_res"]
    raw_crop = best_item["raw_crop"]
    tight_crop = best_item["tight_crop"]
    rect_crop = best_item["rect_crop"]

    # Restoration branches (strictly ROI-only; keep original & rectified untouched)
    is_dark = best_qual.underexposed_fraction > 0.35
    is_blurry = best_qual.motion_blur_score > 0.45
    rest = restore_plate_crop_branches(
        rect_crop,
        restoration_mode=cfg.restoration_mode,
        is_dark=is_dark,
        is_blurry=is_blurry,
        runtime=cfg.detector_runtime,
        device=cfg.device,
        frame_index=best_item["frame_index"],
        pts_us=best_item["pts_us"],
    )
    conv_crop = rest.get("conventional_crop")
    ai_lead_crop = rest.get("ai_lead_crop")

    # Multi-frame burst alignment & super-resolution fusion over accepted frames
    mf_crop = None
    mf_info: Dict[str, Any] = {"applied": False, "contributors": []}
    if cfg.enable_multiframe_fusion and len(accepted) >= 2:
        mf_res = fuse_aligned_plate_crops(
            [e["rect_crop"] for e in accepted],
            reference_index=0,
            frame_indices=[e["frame_index"] for e in accepted],
            alignment_method="ecc_euclidean",
            fusion_method="robust_huber",
            scale_up=2,
        )
        mf_crop = mf_res.get("fused_bgr")
        mf_info = {
            "applied": bool(mf_res.get("applied")),
            "accepted_count": mf_res.get("accepted_count", 0),
            "rejected_count": mf_res.get("rejected_count", 0),
            "contributors": mf_res.get("contributors", []),
        }

    # Build OCR images per comparison route
    routes: Dict[str, Optional[np.ndarray]] = {
        "original_crop": _crop_to_ocr_input(raw_crop, best_rect.layout_type),
        "tight_crop": _crop_to_ocr_input(tight_crop, best_rect.layout_type)
        if cfg.use_tight_ocr_route and tight_crop is not None else None,
        "rectified_crop": _crop_to_ocr_input(rect_crop, best_rect.layout_type),
        "conventional_crop": _crop_to_ocr_input(conv_crop, best_rect.layout_type) if conv_crop is not None else None,
        "ai_lead_crop": _crop_to_ocr_input(ai_lead_crop, best_rect.layout_type) if ai_lead_crop is not None else None,
        "multiframe_fused_crop": _crop_to_ocr_input(mf_crop, best_rect.layout_type) if mf_crop is not None else None,
    }

    primary_engine = cfg.ocr_engine
    ocr_rt = "onnxruntime" if cfg.detector_runtime == "openvino" and primary_engine == "ppocr_v4_rec" else cfg.detector_runtime
    route_comparison: Dict[str, Any] = {}
    ocr_inference_calls = 0
    best_route_name = "rectified_crop"
    best_route_read: Optional[EngineReadRecord] = None
    best_route_score = -1.0

    for rname, rimg in routes.items():
        if rimg is None or rimg.size == 0:
            continue
        er = suite.run_single_engine(
            rimg,
            primary_engine,
            runtime=ocr_rt,
            device=cfg.device,
            temperature=cfg.temperature_scaling,
            unknown_char_threshold=cfg.unknown_char_threshold,
            unknown_margin_threshold=cfg.unknown_margin_threshold,
        )
        ocr_inference_calls += 1
        is_lead_route = rname == "ai_lead_crop"
        route_comparison[rname] = {
            "engine_id": er.engine_id,
            "model_sha256": er.model_sha256,
            "unconstrained_text": er.unconstrained_text,
            "native_text_unverified": er.native_text_unverified,
            "pattern_text": er.pattern_text,
            "raw_score": er.raw_score,
            "calibrated_confidence": er.calibrated_confidence,
            "unknown_count": len(er.unknown_positions),
            "tier": "lead" if is_lead_route else "evidentiary",
            "elapsed_ms": er.elapsed_ms,
        }
        # Pick highest-confidence route as primary candidate input (preserving non-LEAD alternative transparently!)
        if er.unconstrained_text and er.calibrated_confidence > best_route_score:
            best_route_score = er.calibrated_confidence
            best_route_read = er
            best_route_name = rname

    # Also compute multi-frame OCR sequence fusion across individual accepted frames!
    if cfg.enable_multiframe_fusion and len(accepted) >= 2:
        frame_reads = []
        for e in accepted:
            er_f = suite.run_single_engine(
                _crop_to_ocr_input(e["rect_crop"], best_rect.layout_type),
                primary_engine,
                runtime=ocr_rt,
                device=cfg.device,
                temperature=cfg.temperature_scaling,
                unknown_char_threshold=cfg.unknown_char_threshold,
                unknown_margin_threshold=cfg.unknown_margin_threshold,
            )
            ocr_inference_calls += 1
            frame_reads.append((er_f, float(e["quality"].composite_rank_score) + 0.1))
        seq_fused = aggregate_multiframe_ocr(
            frame_reads,
            unknown_char_threshold=cfg.unknown_char_threshold,
            unknown_margin_threshold=cfg.unknown_margin_threshold,
        )
        if seq_fused is not None:
            route_comparison["multiframe_seq_logprob_fusion"] = {
                "engine_id": seq_fused.engine_id,
                "unconstrained_text": seq_fused.unconstrained_text,
                "pattern_text": seq_fused.pattern_text,
                "raw_score": seq_fused.raw_score,
                "calibrated_confidence": seq_fused.calibrated_confidence,
                "unknown_count": len(seq_fused.unknown_positions),
                "tier": "evidentiary",
                "elapsed_ms": seq_fused.elapsed_ms,
            }
            if seq_fused.calibrated_confidence >= best_route_score and seq_fused.unconstrained_text:
                best_route_read = seq_fused
                best_route_name = "multiframe_seq_logprob_fusion"
                best_route_score = seq_fused.calibrated_confidence

    # Run Multi-Engine cross-check on the best clear non-empty image (prefers non-LEAD crop for honest engine comparison unless LEAD needed)
    comp_img = routes.get("multiframe_fused_crop") if routes.get("multiframe_fused_crop") is not None else (
        routes.get("conventional_crop") if routes.get("conventional_crop") is not None else routes["rectified_crop"]
    )
    engine_reads: Dict[str, EngineReadRecord] = {}
    engines_to_run = [primary_engine]
    if cfg.use_dual_ocr:
        sec = cfg.secondary_ocr_engine if cfg.secondary_ocr_engine != primary_engine else (
            "parseq_tiny" if primary_engine == "ppocr_v4_rec" else "ppocr_v4_rec"
        )
        engines_to_run.append(sec)
    if cfg.include_tesseract_baseline and "tesseract_classic" not in engines_to_run:
        engines_to_run.append("tesseract_classic")

    for eid in engines_to_run:
        er_e = suite.run_single_engine(
            comp_img,  # type: ignore[arg-type]
            eid,
            runtime="pytorch" if "parseq" in eid else ocr_rt,
            device=cfg.device,
            temperature=cfg.temperature_scaling,
            unknown_char_threshold=cfg.unknown_char_threshold,
            unknown_margin_threshold=cfg.unknown_margin_threshold,
        )
        ocr_inference_calls += 1
        engine_reads[eid] = er_e

    native_script_evidence: List[Dict[str, Any]] = []
    for route_name, route in route_comparison.items():
        raw = route.get("native_text_unverified")
        if route.get("engine_id") == "ppocr_v4_rec" and raw:
            native_script_evidence.append({
                **inspect_native_plate_text(raw), "route": route_name,
                "engine_id": "ppocr_v4_rec", "model_sha256": route.get("model_sha256"),
                "artifact_tier": route.get("tier"),
            })
    pp_read = engine_reads.get("ppocr_v4_rec")
    if pp_read is not None and pp_read.native_text_unverified:
        native_script_evidence.append({
            **inspect_native_plate_text(pp_read.native_text_unverified), "route": "engine_comparison",
            "engine_id": "ppocr_v4_rec", "model_sha256": pp_read.model_sha256,
            "artifact_tier": "evidentiary",
        })

    # Use best available EngineReadRecord for grammar hypotheses
    winning_er = best_route_read or next((r for r in engine_reads.values() if r.per_char), None)
    if winning_er is not None and best_qual.usability_verdict != "UNREADABLE":
        gram = solve_plate_hypotheses(
            winning_er.per_char,
            enable_grammar=cfg.enable_grammar,
            allowed_formats=cfg.allowed_formats,
            top_n=cfg.top_n_hypotheses,
            unknown_char_threshold=cfg.unknown_char_threshold,
            unknown_margin_threshold=cfg.unknown_margin_threshold,
        )
    else:
        gram = {
            "unconstrained_text": winning_er.unconstrained_text if winning_er else "",
            "partial_pattern": winning_er.pattern_text if winning_er else "UNREADABLE",
            "hypotheses": [],
            "grammar_influence": GrammarInfluenceReport(
                enabled=cfg.enable_grammar,
                differs_from_unconstrained=False,
                unconstrained_text=winning_er.unconstrained_text if winning_er else "",
                constrained_top_text="",
                changed_positions=[],
                edits=[],
            ),
        }

    gate = determine_plate_status_and_classification(
        quality=best_qual,
        hypotheses=gram["hypotheses"],
        engine_reads=engine_reads,
        winning_route=best_route_name,
        used_neural_ocr=(primary_engine != "tesseract_classic"),
        used_ai_restoration=(best_route_name == "ai_lead_crop"),
        m6_consistency=rest.get("m6_consistency_verdict"),
    )
    if any(item["has_han"] for item in native_script_evidence):
        # The Latin-only grammar cannot confirm or discard a Han-bearing read.
        if gate["status"] == "READ_CONFIDENT_CANDIDATE":
            gate["status"] = "READ_AMBIGUOUS"
        gate["uncertainty_summary"]["native_script_conflict"] = True

    # Save optional crop images to disk for zip exports
    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)
        tag = local_plate_track_id or f"f{best_item['frame_index']}"
        if raw_crop.size > 0:
            cv2.imwrite(str(save_crops_dir / f"{tag}_original.png"), raw_crop)
        if tight_crop is not None:
            cv2.imwrite(str(save_crops_dir / f"{tag}_tight.png"), tight_crop)
        if rect_crop.size > 0:
            cv2.imwrite(str(save_crops_dir / f"{tag}_rectified.png"), rect_crop)
        if conv_crop is not None and conv_crop.size > 0:
            cv2.imwrite(str(save_crops_dir / f"{tag}_conventional.png"), conv_crop)
        if ai_lead_crop is not None and ai_lead_crop.size > 0:
            cv2.imwrite(str(save_crops_dir / f"{tag}_ai_lead.png"), ai_lead_crop)
        if mf_crop is not None and mf_crop.size > 0:
            cv2.imwrite(str(save_crops_dir / f"{tag}_multiframe_fused.png"), mf_crop)

    obs_id = f"plate_{uuid.uuid4().hex[:10]}"
    return M8PlateObservation(
        plate_observation_id=obs_id,
        local_plate_track_id=local_plate_track_id,
        associated_m7_vehicle_track_id=best_item["detection"].associated_m7_vehicle_track_id,
        status=gate["status"],
        source_artifact_sha256=source_sha256,
        frame_indices_used=[int(e["frame_index"]) for e in accepted],
        timestamps_us=[e.get("pts_us") for e in accepted],
        bounding_boxes=[e["detection"].bbox_xyxy for e in evaluated],
        rectification=best_rect,
        quality=best_qual,
        crops_b64={
            "original_crop": encode_crop_png_b64(raw_crop),
            "tight_crop": encode_crop_png_b64(tight_crop),
            "rectified_crop": encode_crop_png_b64(rect_crop),
            "conventional_crop": encode_crop_png_b64(conv_crop),
            "ai_lead_crop": encode_crop_png_b64(ai_lead_crop),
            "multiframe_fused_crop": encode_crop_png_b64(mf_crop),
        },
        candidate_frames=[
            {
                "frame_index": int(e["frame_index"]),
                "pts_us": e.get("pts_us"),
                "bbox_xyxy": e["detection"].bbox_xyxy,
                "det_score": e["detection"].raw_score,
                "quality": e["quality"].model_dump(),
                "crop_b64": encode_crop_png_b64(e["rect_crop"]),
            }
            for e in accepted
        ],
        rejected_frames=[
            {
                "frame_index": int(r["frame_index"]),
                "reasons": r.get("reasons", []),
                "quality": r["quality"].model_dump(),
            }
            for r in rejected
        ],
        candidates=gram["hypotheses"],
        partial_pattern=gram["partial_pattern"],
        unconstrained_read={
            "text": gram["unconstrained_text"],
            "native_text_unverified": winning_er.native_text_unverified if winning_er else None,
            "engine_id": winning_er.engine_id if winning_er else "",
            "raw_score": winning_er.raw_score if winning_er else 0.0,
            "calibrated_confidence": winning_er.calibrated_confidence if winning_er else 0.0,
            "per_char": [c.model_dump() for c in winning_er.per_char] if winning_er else [],
        },
        native_script_evidence=native_script_evidence,
        grammar_influence=gram["grammar_influence"],
        engine_comparison={
            "engines_disagree": gate["engines_disagree"],
            "engines": {k: v.model_dump() for k, v in engine_reads.items()},
        },
        route_comparison=route_comparison,
        uncertainty_summary=gate["uncertainty_summary"],
        classification=gate["classification"],
        provenance={
            "detector_id": best_item["detection"].detector_id,
            "detector_sha256": best_item["detection"].detector_sha256,
            "proposal_source": best_item["detection"].proposal_source,
            "conventional_source": rest.get("conventional_source"),
            "ai_lead_source": rest.get("ai_lead_source"),
            "multiframe_alignment": mf_info,
            "warnings": best_item["detection"].warnings + rest.get("warnings", []),
            "ocr_inference_calls": ocr_inference_calls,
        },
    )


def analyze_frame_alpr(
    frame: np.ndarray,
    cfg: M8AnalysisConfig,
    *,
    frame_index: int = 0,
    pts_us: Optional[int] = None,
    bit_depth: int = 8,
    source_sha256: str = "",
    detector: Optional[M8PlateDetector] = None,
    ocr_suite: Optional[M8OcrEngineSuite] = None,
    m7_vehicle_boxes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run complete standalone single-frame ALPR (plate detection -> rectification -> restoration -> OCR -> grammar)."""
    det_eng = detector or M8PlateDetector()
    suite = ocr_suite or M8OcrEngineSuite(det_eng.mgr)
    bgr8, _ = ensure_bgr_uint8(frame, bit_depth=bit_depth)

    det_recs, det_tel = det_eng.detect_plates_in_frame(
        bgr8, cfg, frame_index=frame_index, pts_us=pts_us, bit_depth=8,
        m7_vehicle_boxes=m7_vehicle_boxes,
    )
    observations: List[M8PlateObservation] = []
    for rec in det_recs:
        obs = evaluate_plate_candidates(
            [{"frame_index": frame_index, "pts_us": pts_us, "frame_bgr": bgr8, "detection": rec}],
            cfg,
            ocr_suite=suite,
            source_sha256=source_sha256,
        )
        observations.append(obs)
    return {
        "frame_index": frame_index,
        "pts_us": pts_us,
        "detections": [d.model_dump() for d in det_recs],
        "observations": [o.model_dump() for o in observations],
        "telemetry": det_tel,
    }


def render_alpr_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[PlateDetectionRecord],
    plate_labels: Optional[Dict[str, str]] = None,
    frame_index: int = 0,
) -> np.ndarray:
    """Render clean non-destructive ALPR bounding boxes and candidate strings onto copy of frame."""
    out = frame_bgr.copy()
    labels = plate_labels or {}
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        cv2.rectangle(out, (x1, y1), (x2, y2), (173, 146, 120), 2, cv2.LINE_AA)
        txt = labels.get(det.plate_det_id, f"PLATE {det.raw_score:.2f}")
        cv2.putText(out, txt, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (232, 234, 237), 2, cv2.LINE_AA)
    cv2.putText(out, f"M8 ALPR · Frame {frame_index}", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (232, 234, 237), 2, cv2.LINE_AA)
    return out


class M8AlprVideoRunner:
    """Streams video frames, detects & tracks plates, performs multi-frame burst ALPR, and exports verified artifacts."""

    def __init__(self, detector: Optional[M8PlateDetector] = None, ocr_suite: Optional[M8OcrEngineSuite] = None) -> None:
        self.detector = detector or M8PlateDetector()
        self.ocr_suite = ocr_suite or M8OcrEngineSuite(self.detector.mgr)

    def process_video(
        self,
        *,
        job_id: str,
        source_path: str | Path,
        output_dir: str | Path,
        cfg: M8AnalysisConfig,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        export_formats: Optional[Sequence[str]] = None,
        vehicle_boxes_by_frame: Optional[Dict[int, List[Dict[str, Any]]]] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        src = Path(source_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = probe_video(src)
        sha_before = meta.sha256

        sf = max(0, min(max(0, meta.frame_count - 1), int(start_frame)))
        ef = min(max(0, meta.frame_count - 1), int(end_frame)) if end_frame is not None else max(0, meta.frame_count - 1)
        total_range = max(1, (ef - sf) + 1)

        tracker = ShortWindowPlateTracker(max_gap_frames=max(6, 2 * cfg.sample_stride))
        dets_by_track: Dict[str, List[Dict[str, Any]]] = {}
        det_to_track: Dict[str, str] = {}
        per_frame_dets: Dict[int, List[Dict[str, Any]]] = {}
        examined_frames: List[int] = []
        skipped_frames: List[int] = []

        ledger_path = out_dir / "frame_ledger.jsonl"
        ledger = M8FrameLedgerWriter(ledger_path)

        fmts = list(export_formats or ["h264_mp4"])
        writers = [
            AnnotatedVideoWriter(out_dir / f"annotated_{fk}.{'mkv' if fk == 'ffv1_mkv' else 'mp4'}", format_kind=fk, width=meta.width, height=meta.height, fps=meta.fps)
            for fk in fmts
        ]

        t0 = time.perf_counter()
        prev_gray = None
        scene_id = 0
        peak_rss = 0.0
        proc = psutil.Process()
        models_seen: Dict[str, Any] = {}
        detector_inference_calls = 0
        detector_roi_inference_calls = 0
        stage_totals = {"decode_ms": 0.0, "detection_ms": 0.0, "ocr_ms": 0.0, "render_ms": 0.0}

        try:
            t_dec = time.perf_counter()
            for idx, pts_us, raw_arr in iter_decoded_frames(src, meta, start_frame=sf, end_frame=ef):
                if cancel_event and cancel_event.is_set():
                    break
                stage_totals["decode_ms"] += (time.perf_counter() - t_dec) * 1000.0
                t_f = time.perf_counter()
                raw_sha = compute_array_sha256(raw_arr)
                bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)

                gray = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) > 42.0:
                    scene_id += 1
                prev_gray = gray

                examined = ((idx - sf) % max(1, cfg.sample_stride)) == 0
                frame_dets: List[PlateDetectionRecord] = []
                if examined:
                    examined_frames.append(idx)
                    t_d0 = time.perf_counter()
                    frame_dets, det_tel = self.detector.detect_plates_in_frame(
                        bgr8, cfg, frame_index=idx, pts_us=pts_us, bit_depth=meta.bit_depth,
                        m7_vehicle_boxes=(vehicle_boxes_by_frame.get(idx, []) if vehicle_boxes_by_frame is not None else None),
                    )
                    detector_inference_calls += int(det_tel.get("inference_calls", 0))
                    detector_roi_inference_calls += int(det_tel.get("roi_inference_calls", 0))
                    stage_totals["detection_ms"] += (time.perf_counter() - t_d0) * 1000.0
                    if det_tel.get("model_id"):
                        models_seen[det_tel["model_id"]] = det_tel
                    assigned = tracker.update(frame_dets, idx, scene_id=scene_id)
                    for tid, drec in assigned:
                        det_to_track[drec.plate_det_id] = tid
                        dets_by_track.setdefault(tid, []).append(
                            _candidate_crop_item(bgr8, drec, idx, pts_us)
                        )
                else:
                    skipped_frames.append(idx)

                per_frame_dets[idx] = [d.model_dump() for d in frame_dets]
                t_r0 = time.perf_counter()
                lbls = {d.plate_det_id: f"#{det_to_track.get(d.plate_det_id, '?')} {d.raw_score:.2f}" for d in frame_dets}
                ann = render_alpr_frame(bgr8, frame_dets, lbls, frame_index=idx)
                for wr in writers:
                    wr.write_frame(ann, pts_us=pts_us)
                stage_totals["render_ms"] += (time.perf_counter() - t_r0) * 1000.0

                ledger.write_record(
                    frame_index=idx,
                    pts_us=pts_us,
                    examined=examined,
                    skip_reason=None if examined else f"sample_stride={cfg.sample_stride}",
                    raw_frame_sha256=raw_sha,
                    plates_detected=len(frame_dets),
                    m7_vehicles_count=sum(1 for d in frame_dets if d.m7_vehicle_bbox_xyxy is not None),
                    elapsed_ms=(time.perf_counter() - t_f) * 1000.0,
                )
                peak_rss = max(peak_rss, _process_peak_memory_mb(proc))
                if progress_cb:
                    done = (idx - sf) + 1
                    el = max(0.01, time.perf_counter() - t0)
                    progress_cb(
                        {
                            "frames_done": done,
                            "frames_total": total_range,
                            "progress_pct": round((done / total_range) * 100.0, 1),
                            "current_frame_index": idx,
                            "elapsed_sec": round(el, 2),
                            "fps": round(done / el, 2),
                            "peak_rss_mb": round(peak_rss, 1),
                        }
                    )
                t_dec = time.perf_counter()
        finally:
            try:
                for wr in writers:
                    wr.close()
            finally:
                ledger.close()

        tracker.finalize()
        crops_dir = out_dir / "plate_crops"
        t_ocr0 = time.perf_counter()
        observations: List[M8PlateObservation] = []
        ocr_inference_calls_total = 0
        for tid, items in dets_by_track.items():
            obs = evaluate_plate_candidates(
                items,
                cfg,
                ocr_suite=self.ocr_suite,
                source_sha256=sha_before,
                local_plate_track_id=tid,
                save_crops_dir=crops_dir,
            )
            observations.append(obs)
            ocr_inference_calls_total += int(obs.provenance.get("ocr_inference_calls", 0))
            peak_rss = max(peak_rss, _process_peak_memory_mb(proc))
            for engine_id, read in obs.engine_comparison.get("engines", {}).items():
                model_hash = read.get("model_sha256")
                models_seen[f"ocr:{engine_id}"] = {
                    "role": "ocr", "model_id": engine_id,
                    "sha256": model_hash if isinstance(model_hash, str) and len(model_hash) == 64 else None,
                    "identity_note": None if isinstance(model_hash, str) and len(model_hash) == 64 else "OCR binary or model data not cryptographically pinned in this manifest",
                }
        stage_totals["ocr_ms"] = round((time.perf_counter() - t_ocr0) * 1000.0, 2)

        artifacts: List[Dict[str, Any]] = []
        for wr in writers:
            if wr.out_path.is_file():
                artifacts.append(
                    {"role": f"ANNOTATED_{wr.format_kind.upper()}", "path": str(wr.out_path), "size_bytes": wr.out_path.stat().st_size, "sha256": compute_file_sha256(wr.out_path)}
                )

        crop_files = sorted(crops_dir.glob("*.png")) if crops_dir.is_dir() else []
        if crop_files:
            czip = out_dir / "plate_crops.zip"
            with zipfile.ZipFile(czip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for cf in crop_files:
                    zf.write(cf, arcname=cf.name)
            artifacts.append({"role": "PLATE_CROPS_ZIP", "path": str(czip), "size_bytes": czip.stat().st_size, "sha256": compute_file_sha256(czip)})

        pjson = out_dir / "plates.json"
        pjson.write_text(json.dumps([o.model_dump() for o in observations], indent=2), encoding="utf-8")
        artifacts.append({"role": "PLATES_JSON", "path": str(pjson), "size_bytes": pjson.stat().st_size, "sha256": compute_file_sha256(pjson)})

        pcsv = out_dir / "plates.csv"
        with open(pcsv, "w", newline="", encoding="utf-8") as cfp:
            cw = csv.writer(cfp)
            cw.writerow(["plate_observation_id", "local_plate_track_id", "status", "top_text", "partial_pattern", "unconstrained_text", "native_text_unverified", "calibrated_confidence", "format_type", "effective_tier", "frame_indices"])
            for o in observations:
                top = o.candidates[0] if o.candidates else None
                cw.writerow([
                    o.plate_observation_id,
                    o.local_plate_track_id,
                    o.status,
                    top.text if top else "",
                    o.partial_pattern,
                    o.unconstrained_read.get("text", ""),
                    o.native_script_evidence[0]["raw_text"] if o.native_script_evidence else "",
                    top.calibrated_confidence if top else 0.0,
                    top.format_type if top else "",
                    o.classification.get("effective_tier", ""),
                    ",".join(map(str, o.frame_indices_used)),
                ])
        artifacts.append({"role": "PLATES_CSV", "path": str(pcsv), "size_bytes": pcsv.stat().st_size, "sha256": compute_file_sha256(pcsv)})

        sha_after = compute_file_sha256(src)
        peak_rss = max(peak_rss, _process_peak_memory_mb(proc))
        coverage = {
            "requested_range": [sf, ef],
            "total_frames_in_range": total_range,
            "sample_stride": cfg.sample_stride,
            "examined_frame_count": len(examined_frames),
            "skipped_frame_count": len(skipped_frames),
            "full_coverage": len(skipped_frames) == 0,
        }
        summary = {
            "total_plate_tracks": len(observations),
            "confident_candidates": sum(1 for o in observations if o.status == "READ_CONFIDENT_CANDIDATE"),
            "partial_reads": sum(1 for o in observations if o.status == "READ_PARTIAL"),
            "ambiguous_reads": sum(1 for o in observations if o.status == "READ_AMBIGUOUS"),
            "unreadable_crops": sum(1 for o in observations if o.status == "UNREADABLE"),
            "peak_rss_mb": round(peak_rss, 1),
            "detector_inference_calls": detector_inference_calls,
            "detector_roi_inference_calls": detector_roi_inference_calls,
            "ocr_inference_calls": ocr_inference_calls_total,
            "total_elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        ledger_info = {
            "path": str(ledger_path),
            "record_count": ledger.count,
            "size_bytes": ledger_path.stat().st_size if ledger_path.is_file() else 0,
            "sha256": compute_file_sha256(ledger_path) if ledger_path.is_file() else "",
        }
        manifest = build_m8_manifest(
            job_id=job_id,
            source_meta=meta.to_dict(),
            sha_before=sha_before,
            sha_after=sha_after,
            config=cfg,
            models_used=list(models_seen.values()),
            coverage=coverage,
            summary=summary,
            stage_timings_ms={k: round(v, 2) for k, v in stage_totals.items()},
            ledger_info=ledger_info,
            artifacts=artifacts,
        )
        mpath = out_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        artifacts.append({"role": "PROVENANCE_MANIFEST", "path": str(mpath), "size_bytes": mpath.stat().st_size, "sha256": compute_file_sha256(mpath)})

        return {
            "job_id": job_id,
            "manifest": manifest,
            "manifest_path": str(mpath),
            "artifacts": artifacts,
            "observations": [o.model_dump() for o in observations],
            "per_frame_detections": per_frame_dets,
            "summary": summary,
            "coverage": coverage,
            "stage_timings_ms": {k: round(v, 2) for k, v in stage_totals.items()},
        }
