"""Shared Two-Pass Adaptive Backend Orchestrator for Goal-Driven M8 (Find Plates) and M9 (Find Faces).

Strictly backend-only, non-biometric, original-evidence preserving:
- Pass 1 streams verified video in bounded memory and searches original imagery first
  (combining direct target detection with optional M7 object/person ROI guidance).
- Pass 2 performs bounded targeted retries (stronger detectors, native-resolution crops,
  neighbor frames across track gaps, conditional M4 alignment reliability checks, crop-only
  M5 illumination correction, and crop-only M6 deblur/sharpening) while retaining originals.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

import cv2
import numpy as np
import psutil

from forensic_workbench.adapters.media_proxy import artifact_url, sha256_file
from forensic_workbench.backend.config import ARTIFACTS_DIR
from forensic_workbench.backend.state import get_evidence


def _process_peak_mb(proc: psutil.Process) -> float:
    info = proc.memory_info()
    return round(float(max(info.rss, getattr(info, "peak_wset", info.rss))) / (1024 ** 2), 1)


def _clip_roi(box: Optional[Sequence[float]], width: int, height: int) -> Optional[List[float]]:
    if not box or len(box) != 4:
        return None
    x1 = max(0.0, min(float(width), float(box[0])))
    y1 = max(0.0, min(float(height), float(box[1])))
    x2 = max(0.0, min(float(width), float(box[2])))
    y2 = max(0.0, min(float(height), float(box[3])))
    if x2 - x1 < 4.0 or y2 - y1 < 4.0:
        return None
    return [x1, y1, x2, y2]


def _box_in_roi(box: Sequence[float], roi: Optional[List[float]]) -> bool:
    if roi is None:
        return True
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    return roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]


def _collapse_intervals(indices: Sequence[int]) -> List[Dict[str, int]]:
    if not indices:
        return []
    s = sorted(set(int(x) for x in indices))
    out: List[Dict[str, int]] = []
    start = prev = s[0]
    for x in s[1:]:
        if x == prev + 1:
            prev = x
        else:
            out.append({"start_frame": start, "end_frame": prev, "count": (prev - start) + 1})
            start = prev = x
    out.append({"start_frame": start, "end_frame": prev, "count": (prev - start) + 1})
    return out


def _build_coverage_summary(
    *,
    sf: int,
    ef: int,
    sample_stride: int,
    decoded_indices: Sequence[int],
    searched_indices: Sequence[int],
    retried_indices: Sequence[int],
    decode_failures: Sequence[int],
) -> Dict[str, Any]:
    total_range = max(1, (ef - sf) + 1)
    searched_set = set(int(x) for x in searched_indices) | set(int(x) for x in retried_indices)
    unsearched = [i for i in range(sf, ef + 1) if i not in searched_set]
    return {
        "requested_range": [sf, ef],
        "total_frames_in_range": total_range,
        "sample_stride": int(sample_stride),
        "decoded_frame_count": len(decoded_indices),
        "searched_frame_count": len(set(searched_indices)),
        "retried_frame_count": len(set(retried_indices)),
        "effective_searched_unique_frames": len(searched_set),
        "coverage_pct": round(100.0 * len(searched_set) / total_range, 2),
        "full_coverage": len(unsearched) == 0 and len(decode_failures) == 0,
        "unsearched_intervals": _collapse_intervals(unsearched)[:40],
        "retried_intervals": _collapse_intervals(retried_indices)[:40],
        "decode_failure_frames": list(decode_failures),
        "time_domain": "presentation_pts_relative",
    }


def _safe_url_under_artifacts(p: Path) -> Optional[str]:
    try:
        return artifact_url(p)
    except Exception:
        return None


def _check_m4_motion_reliability(prev_bgr: Optional[np.ndarray], cur_bgr: np.ndarray) -> Dict[str, Any]:
    """Run lightweight M4 feature registration reliability check before allowing temporal alignment across neighbor frames."""
    if prev_bgr is None or cur_bgr.size == 0:
        return {"checked": False, "reliable": False, "reason": "NO_REFERENCE_FRAME"}
    try:
        from m4_standalone.features import FeatureConfig, detect_features
        from m4_standalone.matching import MatchingConfig, match_features
        from m4_standalone.registration import RegistrationConfig, estimate_homography

        # Fast luminance MAD gate: only spend RANSAC when genuine camera shift or warp exists
        g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
        mad = float(np.mean(np.abs(g2.astype(np.float32) - g1.astype(np.float32))))
        if mad < 4.0:
            return {"checked": True, "reliable": True, "action": "IDENTITY_STABLE", "mad": round(mad, 2), "inliers": 0}
        if mad > 42.0:
            return {"checked": True, "reliable": False, "action": "WITHHELD_SCENE_BOUNDARY", "mad": round(mad, 2), "reason": "SCENE_CUT_MAD_EXCEEDED"}

        cfg = FeatureConfig(detector="orb", max_features=300)
        f1 = detect_features(g1, coordinate_space="frame:prev", config=cfg)
        f2 = detect_features(g2, coordinate_space="frame:cur", config=cfg)
        matches = match_features(f1, f2, config=MatchingConfig(ratio_threshold=0.82))
        match_cnt = len(matches.matches)
        if matches.status != "MATCHED" or match_cnt < 8:
            return {
                "checked": True,
                "reliable": False,
                "action": "WITHHELD_INSUFFICIENT_MATCHES",
                "mad": round(mad, 2),
                "matches": match_cnt,
                "reason": matches.reason,
            }
        reg = estimate_homography(
            matches,
            config=RegistrationConfig(method="RANSAC", reprojection_threshold_px=3.0),
        )
        reproj_err = (
            reg.rmse_inlier_residual_px
            if reg.rmse_inlier_residual_px is not None
            else reg.median_inlier_residual_px
        )
        reliable = bool(
            reg.status == "ESTIMATED"
            and reg.homography is not None
            and int(reg.inlier_count) >= 8
            and reproj_err is not None
            and float(reproj_err) <= 3.5
        )
        action = (
            "M4_MOTION_VERIFIED"
            if reliable
            else ("WITHHELD_REGISTRATION_FAILED" if reg.status != "ESTIMATED" else "WITHHELD_HIGH_REPROJ_ERROR")
        )
        return {
            "checked": True,
            "reliable": reliable,
            "action": action,
            "mad": round(mad, 2),
            "matches": match_cnt,
            "inliers": int(reg.inlier_count),
            "reproj_error_px": round(float(reproj_err), 3) if reproj_err is not None else None,
            "failure_code": reg.failure_code,
        }
    except Exception as exc:
        return {"checked": True, "reliable": False, "action": "WITHHELD_M4_ERROR", "reason": str(exc)}


def _emit_job_progress(
    progress_cb: Optional[Callable[[Dict[str, Any]], None]],
    *,
    stage: str,
    pct: float,
    frames_done: int,
    frames_total: int,
    proc: psutil.Process,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    if not progress_cb:
        return
    payload: Dict[str, Any] = {
        "stage": stage,
        "progress_pct": min(99.0, max(0.0, round(float(pct), 1))),
        "frames_done": int(frames_done),
        "frames_total": max(1, int(frames_total)),
        "rss_mb": _process_peak_mb(proc),
    }
    if extra:
        payload.update(extra)
    progress_cb(payload)


def _check_cancel(cancel_check: Optional[Callable[[], bool]]) -> None:
    if cancel_check and cancel_check():
        raise RuntimeError("Job cancelled by operator")


# ---------------------------------------------------------------------------
# M8 Goal: Find Number Plates (Shared Two-Pass Adaptive Path)
# ---------------------------------------------------------------------------

def _m8_quality_triggers(qual: Any, det_score: float) -> List[str]:
    """Identify objective conditions justifying Pass-2 crop/interval intervention."""
    triggers: List[str] = []
    if det_score < 0.55:
        triggers.append("WEAK_DETECTOR_CONFIDENCE")
    if qual.char_height_est_px < 10.0:
        triggers.append("SMALL_TARGET_CHAR_HEIGHT")
    if qual.underexposed_fraction > 0.30 or qual.contrast_std < 0.09:
        triggers.append("LOCAL_LOW_LIGHT_OR_CONTRAST")
    if qual.glare_fraction > 0.30:
        triggers.append("HIGH_GLARE")
    if qual.motion_blur_score > 0.45:
        triggers.append("RECOVERABLE_BLUR")
    if abs(qual.perspective_skew_deg) >= 6.0:
        triggers.append("OBLIQUE_GEOMETRY")
    return triggers


def _classify_m8_track_failure(
    *,
    status: str,
    native_evidence: Sequence[Dict[str, Any]],
    qual: Any,
    engines_disagree: bool,
    has_vehicle_overlap: bool,
    det_score: float,
) -> str:
    if status == "READ_CONFIDENT_CANDIDATE":
        return "NONE_READABLE_CANDIDATE"
    if any(n.get("has_han") for n in native_evidence):
        return "NON_INDIAN_SCRIPT_DETECTED"
    if has_vehicle_overlap:
        return "AMBIGUOUS_ADJACENT_VEHICLE_ASSOCIATION"
    if qual.usability_verdict == "UNREADABLE" or qual.char_height_est_px < 6.0:
        return "INSUFFICIENT_PIXEL_DETAIL"
    if engines_disagree:
        return "OCR_DISAGREEMENT_OR_AMBIGUOUS_GLYPHS"
    if qual.underexposed_fraction > 0.35 or qual.glare_fraction > 0.35:
        return "ILLUMINATION_OR_GLARE_DEGRADATION"
    if det_score < 0.45:
        return "WEAK_PLATE_LOCALIZATION"
    return "UNDETERMINED_LOW_CONFIDENCE"


def _apply_selective_m5_m6_crop(
    crop_bgr: np.ndarray,
    *,
    triggers: Sequence[str],
    allow_ai_lead: bool,
    frame_index: int,
    pts_us: Optional[int],
    runtime: str,
) -> Dict[str, Any]:
    """Selectively invoke M5 (exposure/contrast) & M6 (sharpen/deblur) on degraded crops only."""
    from m8_standalone.restoration.plate_restorer import restore_plate_crop_branches

    need_m5 = any(t in triggers for t in ("LOCAL_LOW_LIGHT_OR_CONTRAST", "HIGH_GLARE"))
    need_m6 = any(t in triggers for t in ("RECOVERABLE_BLUR", "SMALL_TARGET_CHAR_HEIGHT"))
    if not need_m5 and not need_m6:
        return {
            "conventional_crop": None,
            "ai_lead_crop": None,
            "decisions": {"m5_invoked": False, "m6_invoked": False, "reason": "CLEAR_ORIGINAL_CROP"},
            "m6_consistency_verdict": None,
        }

    is_dark = "LOCAL_LOW_LIGHT_OR_CONTRAST" in triggers
    is_blurry = "RECOVERABLE_BLUR" in triggers
    mode = "compare_all" if allow_ai_lead else "conventional"
    rest = restore_plate_crop_branches(
        crop_bgr,
        restoration_mode=mode,
        is_dark=is_dark,
        is_blurry=is_blurry,
        runtime=runtime,
        device="cpu",
        frame_index=frame_index,
        pts_us=pts_us,
    )
    return {
        "conventional_crop": rest.get("conventional_crop"),
        "ai_lead_crop": rest.get("ai_lead_crop"),
        "conventional_source": rest.get("conventional_source"),
        "ai_lead_source": rest.get("ai_lead_source"),
        "m6_consistency_verdict": rest.get("m6_consistency_verdict"),
        "decisions": {
            "m5_invoked": bool(need_m5),
            "m6_invoked": bool(need_m6),
            "ai_lead_invoked": bool(allow_ai_lead and rest.get("ai_lead_crop") is not None),
            "triggers": list(triggers),
        },
    }


_OSD_TEXT_RE = re.compile(
    r"^(?:\d{6,}(?:AM|PM)?|(?:0?\d|1\d|2[0-3])\d{4,}(?:AM|PM)|"
    r".*(?:BULLET|DOME|PTZ|CCTV|KBPS|FPS|IPC\d+|CAM\d+|CH\d+|\d+MP[A-Z]*).*)$"
)


def _is_supported_m8_read(er_obj: Any) -> bool:
    txt = re.sub(r"[^A-Z0-9]", "", str(getattr(er_obj, "unconstrained_text", "") or "").upper())
    if len(txt) < 4 or getattr(er_obj, "unknown_positions", None) or float(getattr(er_obj, "calibrated_confidence", 0.0)) < 0.84:
        return False
    return bool(re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2}|[A-Z0-9]{5,10}", txt))


def _assess_m8_osd_or_unsupported(
    *,
    frame_w: int,
    frame_h: int,
    assoc_veh: Optional[str],
    items: Sequence[Dict[str, Any]],
    best: Dict[str, Any],
    top_text: str,
    raw_text: str,
    cal_conf: float,
) -> Dict[str, Any]:
    """Detect burnt-in timestamps, camera HUD overlays, and sub-minimum single-char noise without discarding genuine plates."""
    from m8_standalone.recognition.grammar import match_plate_format

    det = best["detection"]
    bb = det.bbox_xyxy
    bw = max(1.0, float(bb[2]) - float(bb[0]))
    bh = max(1.0, float(bb[3]) - float(bb[1]))
    det_sc = float(det.raw_score)
    best_q = best["quality"]
    clean = re.sub(r"[^A-Z0-9]", "", str(top_text or raw_text or "").upper())

    g_ok, _fmt_id, _state_ok = match_plate_format(clean) if clean else (False, "unmatched", False)
    if g_ok and 7 <= len(clean) <= 11:
        # Genuine valid Indian/BH registration format is never treated as OSD/HUD text
        return {"withheld": False, "reason": None, "text": clean, "force_unreadable": False}

    f_indices = [int(it["frame_index"]) for it in items]
    span = (max(f_indices) - min(f_indices)) if f_indices else 0
    cxs = [0.5 * (float(it["detection"].bbox_xyxy[0]) + float(it["detection"].bbox_xyxy[2])) for it in items]
    cys = [0.5 * (float(it["detection"].bbox_xyxy[1]) + float(it["detection"].bbox_xyxy[3])) for it in items]
    static_hud_pos = (
        len(items) >= 3
        and span >= 12
        and (max(cxs) - min(cxs)) <= 2.5
        and (max(cys) - min(cys)) <= 2.5
    )
    in_corner_band = (
        (frame_h > 0 and (float(bb[1]) / frame_h >= 0.80 or float(bb[3]) / frame_h <= 0.18))
    )

    if not assoc_veh and clean:
        if len(clean) >= 12:
            return {"withheld": True, "reason": "OSD_LENGTH_EXCEEDS_PLATE_MAX", "text": clean, "force_unreadable": False}
        if _OSD_TEXT_RE.fullmatch(clean):
            return {"withheld": True, "reason": "OSD_TIMESTAMP_OR_CAMERA_HUD_TEXT", "text": clean, "force_unreadable": False}
        if static_hud_pos and in_corner_band and (len(clean) >= 11 or bool(re.fullmatch(r"\d{6,}(?:AM|PM)?", clean))):
            return {"withheld": True, "reason": "STATIC_CORNER_OVERLAY_WITHHELD", "text": clean, "force_unreadable": False}
        if len(clean) <= 2 and (bw < 38.0 or bh < 14.0) and det_sc < 0.52 and float(best_q.char_height_est_px) < 10.0:
            return {"withheld": True, "reason": "NON_PLATE_MICRO_FRAGMENT_WITHHELD", "text": clean, "force_unreadable": False}

    # Preserve genuine vehicle-associated or edge plates while preventing bogus 1-2 char claims on microscopic specks
    if len(clean) <= 2 and float(best_q.char_height_est_px) < 9.5:
        return {"withheld": False, "reason": "MICRO_CHAR_SPECK_DOWNGRADED_UNREADABLE", "text": clean, "force_unreadable": True}

    return {"withheld": False, "reason": None, "text": clean, "force_unreadable": False}


def _select_timeline_indices(n_items: int, cap: int) -> List[int]:
    """Deterministically sample up to `cap` indices across early/middle/late timeline."""
    if cap <= 0 or n_items <= 0:
        return []
    if n_items <= cap:
        return list(range(n_items))
    if cap == 1:
        return [0]
    chosen: List[int] = []
    used = set()
    for k in range(cap):
        idx = int(round(k * (n_items - 1) / float(cap - 1)))
        while idx in used and idx + 1 < n_items:
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        chosen.append(idx)
    return sorted(chosen)


def _rank_distinct_plate_views(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sorted_by_q = sorted(items, key=lambda x: -float(x["quality"].composite_rank_score))
    distinct_views: List[Dict[str, Any]] = []
    seen_frames: set[int] = set()
    for it in sorted_by_q:
        fi = int(it["frame_index"])
        if fi in seen_frames:
            continue
        if any(abs(fi - sf) < 2 for sf in seen_frames) and len(sorted_by_q) > 4:
            continue
        seen_frames.add(fi)
        distinct_views.append(it)
        if len(distinct_views) >= 4:
            break
    if not distinct_views:
        distinct_views = sorted_by_q[: min(3, len(sorted_by_q))]
    return distinct_views


def _ocr_improved(orig_er: Any, cand_er: Any) -> Tuple[bool, str]:
    """Check strictly whether a retried OCR read improved evidence over original crop."""
    if cand_er is None or not getattr(cand_er, "unconstrained_text", ""):
        return False, "EMPTY_RETRY_OCR"
    o_txt = re.sub(r"[^A-Z0-9]", "", str(getattr(orig_er, "unconstrained_text", "") or "").upper()) if orig_er else ""
    c_txt = re.sub(r"[^A-Z0-9]", "", str(cand_er.unconstrained_text or "").upper())
    o_conf = float(getattr(orig_er, "calibrated_confidence", 0.0) or 0.0) if orig_er else 0.0
    c_conf = float(cand_er.calibrated_confidence or 0.0)
    o_unk = len(getattr(orig_er, "unknown_positions", []) or []) if orig_er else 99
    c_unk = len(cand_er.unknown_positions or [])
    if not o_txt:
        return True, "RECOVERED_FROM_EMPTY_ORIGINAL"
    if c_unk < o_unk and len(c_txt) >= len(o_txt):
        return True, f"FEWER_UNKNOWNS ({c_unk} < {o_unk})"
    if len(c_txt) > len(o_txt) and c_conf >= max(0.55, o_conf - 0.05) and len(c_txt) <= 11:
        return True, f"MORE_CHARACTERS_RECOVERED ({len(c_txt)} > {len(o_txt)})"
    if len(c_txt) >= len(o_txt) and c_conf >= o_conf + 0.02 and c_unk <= o_unk:
        return True, f"HIGHER_CONFIDENCE ({c_conf:.4f} > {o_conf:.4f})"
    return False, f"NO_IMPROVEMENT_OVER_ORIGINAL ({c_conf:.4f} vs {o_conf:.4f})"


def _evaluate_plate_tracks_two_phase(
    *,
    dets_by_track: Dict[str, List[Dict[str, Any]]],
    ocr_calls_budget: int,
    frame_w: int,
    frame_h: int,
    total_frames_hint: int,
    primary_ocr: str,
    secondary_ocr: str,
    use_conditional_second_ocr: bool,
    enable_double_line_split: bool,
    allowed_formats: Sequence[str],
    allow_ai_lead_crop: bool,
    suite: Any,
    detector_runtime: str,
    source_sha256: str,
    crops_dir: Path,
    m4_motion_events: Sequence[Dict[str, Any]],
    cancel_check: Optional[Callable[[], bool]],
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    total_span: int = 1,
    proc: Optional[psutil.Process] = None,
    ocr_early_stop: bool = False,
    job_t0: Optional[float] = None,
) -> Dict[str, Any]:
    """Two-phase OCR allocator: Phase 1 attempts every eligible track's best original crop first; Phase 2 retries needing tracks."""
    from m8_standalone.core.types import EngineReadRecord
    from m8_standalone.plate_geometry.rectifier import split_double_line_plate
    from m8_standalone.recognition.grammar import solve_plate_hypotheses
    from m8_standalone.recognition.native_script import inspect_native_plate_text
    from m8_standalone.recognition.ocr_engines import aggregate_multiframe_ocr
    from m8_standalone.validation.status_gate import determine_plate_status_and_classification

    tid_list = sorted(dets_by_track.keys())
    budget_cap = max(0, int(ocr_calls_budget))
    ocr_calls_total = 0
    obs_ocr_cache: Dict[Tuple[Any, ...], EngineReadRecord] = {}
    cache_reused_hits = 0
    first_supported_internal_ms: Optional[float] = None
    early_stopped_tracks = 0
    reopened_tracks = 0
    skipped_sufficient_steps = 0
    skipped_no_useful_obs_steps = 0

    def _prep_ocr_img(img: Optional[np.ndarray], layout: str) -> Optional[np.ndarray]:
        if img is None or img.size == 0:
            return None
        if enable_double_line_split and layout == "double_line":
            _, _, strip = split_double_line_plate(img)
            return strip
        return img

    # Prepare track views ordered deterministically by earliest/best frame along timeline
    states: List[Dict[str, Any]] = []
    for tid in tid_list:
        items = dets_by_track[tid]
        distinct_views = _rank_distinct_plate_views(items)
        best = distinct_views[0]
        det = best["detection"]
        best_q = best["quality"]
        triggers = _m8_quality_triggers(best_q, det.raw_score)
        states.append({
            "track_id": tid,
            "items": items,
            "distinct_views": distinct_views,
            "best": best,
            "det": det,
            "best_q": best_q,
            "layout_est": best["rect_res"].layout_type,
            "triggers": triggers,
            "selected_for_first_ocr": False,
            "withheld": False,
            "withheld_info": None,
            "clear_original": False,
            "ocr_rt_map": {},
            "distinct_frame_reads": [],
            "attempts": [],
            "retry_decisions": [],
            "m5_m6_res": {"conventional_crop": None, "ai_lead_crop": None, "decisions": {"m5_invoked": False, "m6_invoked": False}, "m6_consistency_verdict": None},
            "calls_used": 0,
            "track_ocr_ms": 0.0,
            "track_m5_m6_ms": 0.0,
            "first_supported_idx": None,
            "subseq_after_supported": 0,
            "phase2_plan": [],
            "phase2_done": False,
            "engine_reads": {},
            "need_second_ocr": False,
        })
    states.sort(key=lambda s: (int(s["best"]["frame_index"]), s["track_id"]))

    def _run_cached_ocr(st_d: Dict[str, Any], img: np.ndarray, eng: str, route: str, f_idx: int, pts_us: Optional[int], bbox: Sequence[float], tier: str = "evidentiary") -> EngineReadRecord:
        nonlocal ocr_calls_total, cache_reused_hits, first_supported_internal_ms
        rt = "pytorch" if "parseq" in eng else ("onnxruntime" if detector_runtime == "openvino" and eng == "ppocr_v4_rec" else detector_runtime)
        ckey = (int(f_idx), tuple(round(float(v), 1) for v in bbox), route, eng, rt)
        t_o0 = time.perf_counter()
        if ckey in obs_ocr_cache:
            er = obs_ocr_cache[ckey]
            cache_reused_hits += 1
        else:
            er = suite.run_single_engine(img, eng, runtime=rt, device="cpu", temperature=1.15)
            obs_ocr_cache[ckey] = er
            ocr_calls_total += 1
            st_d["calls_used"] += 1
        st_d["track_ocr_ms"] += (time.perf_counter() - t_o0) * 1000.0
        a_idx = len(st_d["attempts"])
        if st_d["first_supported_idx"] is not None:
            st_d["subseq_after_supported"] += 1
        elif _is_supported_m8_read(er):
            st_d["first_supported_idx"] = a_idx
            if first_supported_internal_ms is None and job_t0 is not None:
                first_supported_internal_ms = round((time.perf_counter() - job_t0) * 1000.0, 2)
        st_d["attempts"].append({
            "frame_index": f_idx,
            "pts_us": pts_us,
            "route": route,
            "engine_id": er.engine_id,
            "model_sha256": er.model_sha256,
            "runtime": rt,
            "tier": tier,
            "raw_text": er.unconstrained_text,
            "native_text_unverified": er.native_text_unverified,
            "raw_score": round(float(er.raw_score), 4),
            "calibrated_confidence": round(float(er.calibrated_confidence), 4),
            "unknown_count": len(er.unknown_positions),
            "elapsed_ms": er.elapsed_ms,
        })
        return er

    def _check_early_stop_candidate(st_d: Dict[str, Any]) -> Tuple[bool, str]:
        """Check whether accumulated track OCR evidence meets READ_CONFIDENT_CANDIDATE without contradiction or uncertain M7 track."""
        if not ocr_early_stop:
            return False, "EARLY_STOP_DISABLED"
        if any("AMBIGUOUS_M7_VEHICLE_ASSOCIATION" in w for w in (st_d["det"].warnings or [])):
            return False, "UNCERTAIN_M7_TRACK_ASSOCIATION"
        ev_reads = [v[0] for v in st_d["ocr_rt_map"].values() if v[2] == "evidentiary" and v[0] is not None]
        if not ev_reads:
            return False, "NO_EVIDENCE"
        norm_texts = {
            re.sub(r"[^A-Z0-9]", "", str(r.unconstrained_text or "").upper())
            for r in ev_reads
            if str(r.unconstrained_text or "").strip() and float(r.calibrated_confidence) >= 0.65
        }
        if len(norm_texts) > 1:
            return False, "MATERIAL_CONTRADICTORY_EVIDENCE"
        for att in st_d["attempts"]:
            nt = att.get("native_text_unverified")
            if nt and inspect_native_plate_text(nt).get("has_han"):
                return False, "NATIVE_SCRIPT_CONFLICT"
        best_ev_er = max(
            ev_reads,
            key=lambda r: float(r.calibrated_confidence) if str(r.unconstrained_text or "").strip() else -1.0,
        )
        if not _is_supported_m8_read(best_ev_er):
            return False, "BELOW_SUPPORTED_THRESHOLD"
        if float(best_ev_er.calibrated_confidence) < 0.88 or not best_ev_er.per_char or st_d["best_q"].usability_verdict == "UNREADABLE":
            return False, "BELOW_EARLY_STOP_CONFIDENCE"
        gram_chk = solve_plate_hypotheses(
            best_ev_er.per_char,
            enable_grammar=True,
            allowed_formats=allowed_formats,
            top_n=3,
            unknown_char_threshold=0.45,
            unknown_margin_threshold=0.15,
        )
        gate_chk = determine_plate_status_and_classification(
            quality=st_d["best_q"],
            hypotheses=gram_chk["hypotheses"],
            engine_reads=dict(st_d["engine_reads"], **{primary_ocr: best_ev_er}),
            winning_route="early_stop_check",
            used_neural_ocr=True,
            used_ai_restoration=False,
            m6_consistency=None,
        )
        if gate_chk["status"] != "READ_CONFIDENT_CANDIDATE":
            return False, f"GATE_NOT_CONFIDENT ({gate_chk['status']})"
        top_h = gram_chk["hypotheses"][0] if gram_chk["hypotheses"] else None
        if top_h is None or float(top_h.calibrated_confidence) < 0.88:
            return False, "TOP_HYPOTHESIS_BELOW_0.88"
        return True, f"EVIDENCE_SUFFICIENT ({top_h.text} conf={top_h.calibrated_confidence:.4f})"

    # Step A: Guarantee representative first-attempt allocation across the timeline
    sel_indices = set(_select_timeline_indices(len(states), budget_cap))
    for i, st_d in enumerate(states):
        if i in sel_indices:
            st_d["selected_for_first_ocr"] = True

    # Step B: Phase 1 — One primary OCR attempt on each selected track's best original crop
    for st_d in states:
        _check_cancel(cancel_check)
        if not st_d["selected_for_first_ocr"] or ocr_calls_total >= budget_cap:
            continue
        best = st_d["best"]
        orig_in = _prep_ocr_img(best["raw_crop"], st_d["layout_est"])
        if orig_in is None:
            continue
        er_o = _run_cached_ocr(st_d, orig_in, primary_ocr, "original_crop", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy)
        st_d["ocr_rt_map"]["original_crop"] = (er_o, orig_in, "evidentiary")
        st_d["distinct_frame_reads"].append((er_o, float(st_d["best_q"].composite_rank_score) + 0.1))

        # Check early OSD/HUD suppression right after Phase 1 so HUD overlays waste ZERO retries
        osd_chk = _assess_m8_osd_or_unsupported(
            frame_w=frame_w, frame_h=frame_h, assoc_veh=st_d["det"].associated_m7_vehicle_track_id,
            items=st_d["items"], best=best, top_text=er_o.unconstrained_text, raw_text=er_o.unconstrained_text,
            cal_conf=float(er_o.calibrated_confidence),
        )
        if osd_chk["withheld"]:
            st_d["withheld"] = True
            st_d["withheld_info"] = osd_chk
            st_d["retry_decisions"].append({"trigger": osd_chk["reason"], "action": "WITHHOLD_NON_PLATE_OVERLAY", "frame_index": int(best["frame_index"]), "crop_route": "original_crop", "model": primary_ocr, "outcome": "withheld"})
            continue

        # Clear supported original with zero quality triggers skips unnecessary retries cleanly
        is_clear = _is_supported_m8_read(er_o) and not st_d["triggers"]
        es_ok, es_reason = _check_early_stop_candidate(st_d) if not is_clear else (True, "CLEAR_SUPPORTED_ORIGINAL_NO_TRIGGERS")
        # If there is a materially distinct sharper/much cleaner view waiting, check contradiction unless already clear original
        has_sharper_dv = (
            len(st_d["distinct_views"]) > 1
            and abs(int(st_d["distinct_views"][1]["frame_index"]) - int(best["frame_index"])) >= 3
            and float(st_d["distinct_views"][1]["quality"].composite_rank_score) > float(st_d["best_q"].composite_rank_score) - 0.02
            and st_d["distinct_views"][1]["quality"].usability_verdict != "UNREADABLE"
        )
        if is_clear or (ocr_early_stop and es_ok and not has_sharper_dv):
            st_d["clear_original"] = True
            st_d["phase2_done"] = True
            if not is_clear:
                early_stopped_tracks += 1
            st_d["retry_decisions"].append({
                "trigger": "NONE_CLEAR_ORIGINAL" if is_clear else "SUFFICIENT_READ_CONFIDENT_EVIDENCE",
                "action": "RETAIN_ORIGINAL_OBSERVATION" if is_clear else "EARLY_STOP_SUFFICIENT_EVIDENCE",
                "frame_index": int(best["frame_index"]),
                "crop_route": "original_crop",
                "model": primary_ocr,
                "settings": {"reason": es_reason},
                "outcome": "skipped_unnecessary" if is_clear else "skipped_sufficient_evidence",
            })
            continue

        # Build failure-responsive Phase-2 plan tailored to this track's actual triggers & Phase-1 result
        trigs = st_d["triggers"]
        plan: List[str] = []
        need_retry = (not er_o.unconstrained_text or float(er_o.calibrated_confidence) < 0.84 or len(er_o.unknown_positions) > 0 or bool(trigs))
        blur_or_oblique = any(t in trigs for t in ("RECOVERABLE_BLUR", "SMALL_TARGET_CHAR_HEIGHT", "OBLIQUE_GEOMETRY"))
        if blur_or_oblique and len(st_d["distinct_views"]) > 1:
            plan.append("distinct_view_1")
        if need_retry and best.get("padded_crop") is not None:
            plan.append("padded_crop")
        if best["rect_res"].applied and ("OBLIQUE_GEOMETRY" in trigs or st_d["layout_est"] == "double_line" or need_retry):
            plan.append("rectified_crop")
        if not blur_or_oblique and len(st_d["distinct_views"]) > 1:
            plan.append("distinct_view_1")
        if trigs and need_retry and any(t in trigs for t in ("LOCAL_LOW_LIGHT_OR_CONTRAST", "HIGH_GLARE", "RECOVERABLE_BLUR", "SMALL_TARGET_CHAR_HEIGHT")):
            plan.append("m5_m6_restore")
        if len(st_d["distinct_views"]) > 2 and need_retry:
            plan.append("distinct_view_2")
        if use_conditional_second_ocr and secondary_ocr and secondary_ocr != primary_ocr:
            plan.append("secondary_ocr_check")
        st_d["phase2_plan"] = plan
        if not plan:
            st_d["phase2_done"] = True

    # Step C: Phase 2 — Round-robin failure-responsive retries across active tracks until drained or budget exhausted
    active_retry_states = [s for s in states if s["selected_for_first_ocr"] and not s["withheld"] and not s["clear_original"] and s["phase2_plan"]]
    round_idx = 0
    while active_retry_states and ocr_calls_total < budget_cap:
        _check_cancel(cancel_check)
        progressed = False
        next_active: List[Dict[str, Any]] = []
        for st_d in active_retry_states:
            if ocr_calls_total >= budget_cap:
                next_active.append(st_d)
                continue
            plan = st_d["phase2_plan"]
            if not plan:
                st_d["phase2_done"] = True
                continue
            step = plan.pop(0)
            best = st_d["best"]
            layout = st_d["layout_est"]
            orig_er = st_d["ocr_rt_map"].get("original_crop", (None,))[0]

            if step == "padded_crop":
                pad_in = _prep_ocr_img(best.get("padded_crop"), layout)
                if pad_in is not None:
                    er_p = _run_cached_ocr(st_d, pad_in, primary_ocr, "padded_crop", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy)
                    st_d["ocr_rt_map"]["padded_crop"] = (er_p, pad_in, "evidentiary")
                    imp, rs = _ocr_improved(orig_er, er_p)
                    st_d["retry_decisions"].append({"trigger": ",".join(st_d["triggers"]) or "WEAK_OR_PARTIAL_ORIGINAL", "action": "PADDED_CROP_RETRY", "frame_index": int(best["frame_index"]), "crop_route": "padded_crop", "model": primary_ocr, "outcome": "accepted" if imp else "rejected", "reason": rs})
                    progressed = True
            elif step == "rectified_crop":
                r_in = _prep_ocr_img(best["rect_crop"], layout)
                if r_in is not None:
                    er_r = _run_cached_ocr(st_d, r_in, primary_ocr, "rectified_crop", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy)
                    st_d["ocr_rt_map"]["rectified_crop"] = (er_r, r_in, "evidentiary")
                    imp, rs = _ocr_improved(orig_er, er_r)
                    st_d["retry_decisions"].append({"trigger": "OBLIQUE_OR_DOUBLE_LINE" if ("OBLIQUE_GEOMETRY" in st_d["triggers"] or layout == "double_line") else "GEOMETRY_ALIGNMENT", "action": "HOMOGRAPHY_RECTIFIED_RETRY", "frame_index": int(best["frame_index"]), "crop_route": "rectified_crop", "model": primary_ocr, "outcome": "accepted" if imp else "rejected", "reason": rs})
                    progressed = True
            elif step in ("distinct_view_1", "distinct_view_2"):
                v_i = 1 if step == "distinct_view_1" else 2
                if v_i < len(st_d["distinct_views"]):
                    dv = st_d["distinct_views"][v_i]
                    if ocr_early_stop and dv["quality"].usability_verdict == "UNREADABLE" and float(dv["quality"].composite_rank_score) < float(st_d["best_q"].composite_rank_score) - 0.15:
                        skipped_no_useful_obs_steps += 1
                        st_d["retry_decisions"].append({
                            "trigger": "NO_USEFUL_NEW_OBSERVATION",
                            "action": f"SKIP_{step.upper()}",
                            "frame_index": int(dv["frame_index"]),
                            "crop_route": f"distinct_original_f{dv['frame_index']}",
                            "model": primary_ocr,
                            "outcome": "skipped_no_useful_observation",
                            "reason": "DISTINCT_VIEW_UNREADABLE_WORSE_THAN_BEST",
                        })
                    else:
                        dv_in = _prep_ocr_img(dv["raw_crop"], dv["rect_res"].layout_type)
                        if dv_in is not None:
                            rt_lbl = f"distinct_original_f{dv['frame_index']}"
                            prev_txt = re.sub(r"[^A-Z0-9]", "", str(orig_er.unconstrained_text or "").upper()) if orig_er else ""
                            er_dv = _run_cached_ocr(st_d, dv_in, primary_ocr, rt_lbl, int(dv["frame_index"]), dv.get("pts_us"), dv["detection"].bbox_xyxy)
                            st_d["ocr_rt_map"][rt_lbl] = (er_dv, dv_in, "evidentiary")
                            st_d["distinct_frame_reads"].append((er_dv, float(dv["quality"].composite_rank_score) + 0.1))
                            dv_txt = re.sub(r"[^A-Z0-9]", "", str(er_dv.unconstrained_text or "").upper())
                            if prev_txt and dv_txt and dv_txt != prev_txt and float(er_dv.calibrated_confidence) >= 0.65:
                                reopened_tracks += 1
                                st_d["retry_decisions"].append({
                                    "trigger": "MATERIAL_CONTRADICTORY_EVIDENCE",
                                    "action": "REOPEN_AND_KEEP_RESOLUTION_PLAN",
                                    "frame_index": int(dv["frame_index"]),
                                    "crop_route": rt_lbl,
                                    "model": primary_ocr,
                                    "outcome": "reopened",
                                    "reason": f"CONTRADICTION ({prev_txt} vs {dv_txt})",
                                })
                            imp, rs = _ocr_improved(orig_er, er_dv)
                            st_d["retry_decisions"].append({"trigger": "BLUR_OBLIQUE_OR_CONFLICT_CHECK_CLEARER_VIEW", "action": "CHECK_CLEARER_ORIGINAL_FRAME", "frame_index": int(dv["frame_index"]), "crop_route": rt_lbl, "model": primary_ocr, "outcome": "accepted" if imp else "rejected", "reason": rs})
                            progressed = True
            elif step == "m5_m6_restore":
                target_for_rest = best["rect_crop"] if ("OBLIQUE_GEOMETRY" in st_d["triggers"] and best["rect_crop"].size > 0) else best["raw_crop"]
                t_m50 = time.perf_counter()
                m5_m6_res = _apply_selective_m5_m6_crop(
                    target_for_rest, triggers=st_d["triggers"], allow_ai_lead=allow_ai_lead_crop,
                    frame_index=int(best["frame_index"]), pts_us=best.get("pts_us"), runtime=detector_runtime,
                )
                st_d["track_m5_m6_ms"] += (time.perf_counter() - t_m50) * 1000.0
                st_d["m5_m6_res"] = m5_m6_res
                if m5_m6_res.get("conventional_crop") is not None and ocr_calls_total < budget_cap:
                    conv_in = _prep_ocr_img(m5_m6_res["conventional_crop"], layout)
                    if conv_in is not None:
                        er_c = _run_cached_ocr(st_d, conv_in, primary_ocr, "conventional_m5_m6_crop", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy)
                        imp, rs = _ocr_improved(orig_er, er_c)
                        if imp:
                            st_d["ocr_rt_map"]["conventional_m5_m6_crop"] = (er_c, conv_in, "evidentiary")
                        st_d["retry_decisions"].append({
                            "trigger": ",".join(st_d["triggers"]),
                            "action": f"M5_M6_RESTORE(m5={m5_m6_res['decisions'].get('m5_invoked')},m6={m5_m6_res['decisions'].get('m6_invoked')})",
                            "frame_index": int(best["frame_index"]),
                            "crop_route": "conventional_m5_m6_crop",
                            "model": primary_ocr,
                            "settings": m5_m6_res["decisions"],
                            "outcome": "accepted" if imp else "rejected",
                            "reason": rs if imp else f"ORIGINAL_PREFERRED ({rs})",
                        })
                        progressed = True
                if m5_m6_res.get("ai_lead_crop") is not None and ocr_calls_total < budget_cap:
                    lead_in = _prep_ocr_img(m5_m6_res["ai_lead_crop"], layout)
                    if lead_in is not None:
                        er_l = _run_cached_ocr(st_d, lead_in, primary_ocr, "ai_lead_crop", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy, tier="lead")
                        st_d["ocr_rt_map"]["ai_lead_crop"] = (er_l, lead_in, "lead")
                        progressed = True
            elif step == "secondary_ocr_check":
                rt_map = st_d["ocr_rt_map"]
                best_ev = max(((k, v) for k, v in rt_map.items() if v[2] == "evidentiary"), key=lambda kv: (kv[1][0].calibrated_confidence if kv[1][0].unconstrained_text else -1.0), default=None)
                cur_er = best_ev[1][0] if best_ev else None
                unique_reads = {v[0].unconstrained_text for v in rt_map.values() if v[0].unconstrained_text}
                need_sec = (cur_er is None or not cur_er.unconstrained_text or float(cur_er.calibrated_confidence) < 0.88 or len(cur_er.unknown_positions) > 0 or bool(st_d["triggers"]) or len(unique_reads) > 1)
                if need_sec:
                    sec_img = rt_map["original_crop"][1] if "original_crop" in rt_map else (best_ev[1][1] if best_ev else best["raw_crop"])
                    er_sec = _run_cached_ocr(st_d, sec_img, secondary_ocr, "secondary_ocr_original", int(best["frame_index"]), best.get("pts_us"), st_d["det"].bbox_xyxy)
                    st_d["engine_reads"][secondary_ocr] = er_sec
                    st_d["need_second_ocr"] = True
                    imp, rs = _ocr_improved(cur_er, er_sec)
                    st_d["retry_decisions"].append({"trigger": "CONFLICT_OR_LOW_CONF_PRIMARY", "action": f"SECONDARY_OCR:{secondary_ocr}", "frame_index": int(best["frame_index"]), "crop_route": "secondary_ocr_original", "model": secondary_ocr, "outcome": "accepted" if imp else "rejected", "reason": rs})
                    progressed = True
                else:
                    st_d["retry_decisions"].append({"trigger": "PRIMARY_HIGH_CONF_NO_CONFLICT", "action": f"SECONDARY_OCR:{secondary_ocr}", "frame_index": int(best["frame_index"]), "crop_route": "original_crop", "model": secondary_ocr, "outcome": "skipped_unnecessary"})

            # After each Phase-2 OCR step, stop retrying early once READ_CONFIDENT_CANDIDATE
            # criteria are met without contradiction or uncertain M7 track association.
            if ocr_early_stop and plan and step != "secondary_ocr_check":
                es_ok2, es_reason2 = _check_early_stop_candidate(st_d)
                if es_ok2:
                    early_stopped_tracks += 1
                    for sk_step in plan:
                        skipped_sufficient_steps += 1
                        st_d["retry_decisions"].append({
                            "trigger": "EVIDENCE_ALREADY_SUFFICIENT",
                            "action": f"EARLY_STOP_SKIP_{sk_step.upper()}",
                            "frame_index": int(best["frame_index"]),
                            "crop_route": sk_step,
                            "model": primary_ocr if sk_step != "secondary_ocr_check" else secondary_ocr,
                            "outcome": "skipped_sufficient_evidence",
                            "reason": es_reason2,
                        })
                    plan.clear()

            if plan:
                next_active.append(st_d)
            else:
                st_d["phase2_done"] = True
        active_retry_states = next_active
        round_idx += 1
        if not progressed and ocr_calls_total < budget_cap and active_retry_states:
            # Avoid spin if nothing consumed a call in a pass
            active_retry_states = [s for s in active_retry_states if s["phase2_plan"]]

    # Log any unexecuted queued Phase-2 actions as exhausted when cap hit
    for st_d in states:
        for rem_step in st_d["phase2_plan"]:
            st_d["retry_decisions"].append({"trigger": "GLOBAL_OCR_CAP_REACHED", "action": f"DEFERRED_{rem_step.upper()}", "frame_index": int(st_d["best"]["frame_index"]), "outcome": "exhausted"})

    # Step D: Finalize each track (supporting Stage 2-4 telemetry + OSD gating + OCR_NOT_ATTEMPTED_BUDGET)
    track_results: List[Dict[str, Any]] = []
    withheld_false_tracks: List[Dict[str, Any]] = []
    ocr_ms_sum = 0.0
    m5_m6_ms_sum = 0.0
    grammar_ms_sum = 0.0
    art_ms_sum = 0.0
    deferred_track_ids: List[str] = []

    for ti, st_d in enumerate(states):
        _check_cancel(cancel_check)
        tid = st_d["track_id"]
        best = st_d["best"]
        det = st_d["det"]
        best_q = st_d["best_q"]
        m5_m6_res = st_d["m5_m6_res"]

        if st_d["withheld"]:
            withheld_false_tracks.append({
                "local_plate_track_id": tid,
                "best_source_frame_index": int(best["frame_index"]),
                "best_bbox_xyxy": [round(float(v), 2) for v in det.bbox_xyxy],
                "associated_m7_vehicle_track_id": det.associated_m7_vehicle_track_id,
                **st_d["withheld_info"],
            })
            continue

        if len(st_d["distinct_frame_reads"]) >= 2:
            seq_fused = aggregate_multiframe_ocr(st_d["distinct_frame_reads"], unknown_char_threshold=0.45, unknown_margin_threshold=0.15)
            if seq_fused is not None and seq_fused.unconstrained_text:
                st_d["ocr_rt_map"]["multiframe_distinct_seq"] = (seq_fused, best["raw_crop"], "evidentiary")

        rt_map = st_d["ocr_rt_map"]
        engine_reads = dict(st_d["engine_reads"])
        if rt_map:
            best_evid = max(
                ((k, v) for k, v in rt_map.items() if v[2] == "evidentiary"),
                key=lambda kv: (kv[1][0].calibrated_confidence if kv[1][0].unconstrained_text else -1.0),
                default=next(iter(rt_map.items())),
            )
            best_route_name, (best_er, _, best_tier) = best_evid
            engine_reads[primary_ocr] = best_er
        else:
            best_route_name, best_er, best_tier = "none_budget_deferred", None, "evidentiary"

        winning_er = best_er
        if secondary_ocr in engine_reads:
            sec_r = engine_reads[secondary_ocr]
            if winning_er is None or (sec_r.unconstrained_text and sec_r.calibrated_confidence > winning_er.calibrated_confidence + 0.03):
                winning_er = sec_r
                best_route_name = "secondary_ocr_original"

        # Final post-Phase-2 OSD / HUD check
        final_top_raw = winning_er.unconstrained_text if winning_er else ""
        osd_final = _assess_m8_osd_or_unsupported(
            frame_w=frame_w, frame_h=frame_h, assoc_veh=det.associated_m7_vehicle_track_id,
            items=st_d["items"], best=best, top_text=final_top_raw, raw_text=final_top_raw,
            cal_conf=float(winning_er.calibrated_confidence) if winning_er else 0.0,
        )
        if osd_final["withheld"]:
            withheld_false_tracks.append({
                "local_plate_track_id": tid,
                "best_source_frame_index": int(best["frame_index"]),
                "best_bbox_xyxy": [round(float(v), 2) for v in det.bbox_xyxy],
                "associated_m7_vehicle_track_id": det.associated_m7_vehicle_track_id,
                **osd_final,
            })
            continue

        native_script_evidence: List[Dict[str, Any]] = []
        for att in st_d["attempts"]:
            if att.get("engine_id") == "ppocr_v4_rec" and att.get("native_text_unverified"):
                native_script_evidence.append({
                    **inspect_native_plate_text(att["native_text_unverified"]),
                    "route": att["route"],
                    "frame_index": att["frame_index"],
                })

        t_gg0 = time.perf_counter()
        if not st_d["attempts"]:
            # Explicitly distinguish OCR not attempted because global budget ran out!
            deferred_track_ids.append(tid)
            gram = {"unconstrained_text": "", "partial_pattern": "NOT_ATTEMPTED_BUDGET", "hypotheses": [], "grammar_influence": None}
            gate = {
                "status": "OCR_NOT_ATTEMPTED_BUDGET",
                "engines_disagree": False,
                "uncertainty_summary": {"reason": "GLOBAL_OCR_CAP_EXHAUSTED_IN_TIMELINE_ALLOCATION"},
            }
            typed_outcome = "CANDIDATE_FOUND_UNREADABLE"
            failure_cls = "OCR_BUDGET_DEFERRED_BEFORE_FIRST_ATTEMPT"
        else:
            if winning_er is not None and winning_er.per_char and best_q.usability_verdict != "UNREADABLE":
                gram = solve_plate_hypotheses(
                    winning_er.per_char,
                    enable_grammar=True,
                    allowed_formats=allowed_formats,
                    top_n=5,
                    unknown_char_threshold=0.45,
                    unknown_margin_threshold=0.15,
                )
            else:
                gram = {"unconstrained_text": final_top_raw, "partial_pattern": "UNREADABLE", "hypotheses": [], "grammar_influence": None}

            gate = determine_plate_status_and_classification(
                quality=best_q,
                hypotheses=gram["hypotheses"],
                engine_reads=engine_reads,
                winning_route=best_route_name,
                used_neural_ocr=True,
                used_ai_restoration=(best_tier == "lead"),
                m6_consistency=m5_m6_res.get("m6_consistency_verdict"),
            )
            if any(n.get("has_han") for n in native_script_evidence):
                if gate["status"] == "READ_CONFIDENT_CANDIDATE":
                    gate["status"] = "READ_AMBIGUOUS"
                gate["uncertainty_summary"]["native_script_conflict"] = True

            if osd_final["force_unreadable"] and gate["status"] in ("READ_PARTIAL", "NON_STANDARD", "READ_AMBIGUOUS"):
                gate["status"] = "UNREADABLE"
                gate["uncertainty_summary"]["downgraded_reason"] = osd_final["reason"]

            st = gate["status"]
            if st == "READ_CONFIDENT_CANDIDATE":
                typed_outcome = "READABLE_CANDIDATE"
            elif st == "UNREADABLE":
                typed_outcome = "CANDIDATE_FOUND_UNREADABLE"
            else:
                typed_outcome = "PARTIAL_OR_CONFLICTING"

            overlap_warns = any("AMBIGUOUS_M7_VEHICLE_ASSOCIATION" in w for w in (det.warnings or []))
            failure_cls = _classify_m8_track_failure(
                status=st,
                native_evidence=native_script_evidence,
                qual=best_q,
                engines_disagree=bool(gate["engines_disagree"]),
                has_vehicle_overlap=overlap_warns,
                det_score=float(det.raw_score),
            )
        track_gg_ms = (time.perf_counter() - t_gg0) * 1000.0

        t_art0 = time.perf_counter()
        crops_dir.mkdir(parents=True, exist_ok=True)
        saved_crops: Dict[str, Dict[str, Any]] = {}
        for variant_name, img_arr, tier_lbl in [
            ("original", best["raw_crop"], "evidentiary"),
            ("tight", best["tight_crop"], "evidentiary"),
            ("padded", best.get("padded_crop"), "evidentiary"),
            ("rectified", best["rect_crop"] if best["rect_res"].applied else None, "evidentiary"),
            ("conventional_m5_m6", m5_m6_res.get("conventional_crop"), "evidentiary"),
            ("ai_lead", m5_m6_res.get("ai_lead_crop"), "lead"),
        ]:
            if img_arr is None or not isinstance(img_arr, np.ndarray) or img_arr.size == 0:
                continue
            p = crops_dir / f"{tid}_{variant_name}.png"
            cv2.imwrite(str(p), img_arr)
            saved_crops[variant_name] = {
                "role": f"M8_CROP_{tid.upper()}_{variant_name.upper()}",
                "path": str(p),
                "url": _safe_url_under_artifacts(p),
                "sha256": sha256_file(p),
                "tier": tier_lbl,
                "shape_hw": [int(img_arr.shape[0]), int(img_arr.shape[1])],
            }
        track_art_ms = (time.perf_counter() - t_art0) * 1000.0

        ocr_ms_sum += st_d["track_ocr_ms"]
        m5_m6_ms_sum += st_d["track_m5_m6_ms"]
        grammar_ms_sum += track_gg_ms
        art_ms_sum += track_art_ms

        top_hyp = gram["hypotheses"][0] if gram["hypotheses"] else None
        obs_rec = {
            "local_plate_track_id": tid,
            "typed_outcome": typed_outcome,
            "status": gate["status"],
            "ocr_attempted": bool(st_d["attempts"]),
            "failure_classification": failure_cls,
            "associated_m7_vehicle_track_id": det.associated_m7_vehicle_track_id,
            "m7_vehicle_bbox_xyxy": det.m7_vehicle_bbox_xyxy,
            "best_source_frame_index": int(best["frame_index"]),
            "best_source_pts_us": best.get("pts_us"),
            "best_bbox_xyxy": [round(float(v), 2) for v in det.bbox_xyxy],
            "distinct_source_frames": [
                {
                    "frame_index": int(v["frame_index"]),
                    "pts_us": v.get("pts_us"),
                    "bbox_xyxy": [round(float(x), 2) for x in v["detection"].bbox_xyxy],
                    "detector_id": v["detection"].detector_id,
                    "proposal_source": v["detection"].proposal_source,
                    "det_score": round(float(v["detection"].raw_score), 4),
                    "quality_score": v["quality"].composite_rank_score,
                    "usability_verdict": v["quality"].usability_verdict,
                }
                for v in st_d["distinct_views"]
            ],
            "raw_ocr_text": winning_er.unconstrained_text if winning_er else "",
            "native_text_unverified": next((n["raw_text"] for n in native_script_evidence if n.get("has_han")), None),
            "partial_pattern": gram["partial_pattern"],
            "normalized_candidates": [h.model_dump() for h in gram["hypotheses"]],
            "top_candidate_text": "" if gate["status"] == "UNREADABLE" else (top_hyp.text if top_hyp else ""),
            "top_candidate_format": top_hyp.format_type if top_hyp else "",
            "calibrated_confidence": round(float(top_hyp.calibrated_confidence), 4) if top_hyp else (round(float(winning_er.calibrated_confidence), 4) if winning_er else 0.0),
            "winning_route": best_route_name,
            "quality_indicators": best_q.model_dump(),
            "rectification": best["rect_res"].model_dump(),
            "selective_decisions": {
                "triggers": st_d["triggers"],
                **m5_m6_res["decisions"],
                "m4_motion_check": m4_motion_events[0] if m4_motion_events else None,
                "conditional_second_ocr_invoked": bool(st_d["need_second_ocr"] and secondary_ocr in engine_reads),
                "retry_decisions": st_d["retry_decisions"],
            },
            "ocr_attempts": st_d["attempts"],
            "uncertainty_summary": gate["uncertainty_summary"],
            "saved_crops": saved_crops,
            "source_artifact_sha256": source_sha256,
            "track_timings_ms": {
                "ocr_ms": round(st_d["track_ocr_ms"], 2),
                "m5_m6_ms": round(st_d["track_m5_m6_ms"], 2),
                "grammar_gate_ms": round(track_gg_ms, 2),
                "artifact_write_ms": round(track_art_ms, 2),
                "first_supported_attempt_index": st_d["first_supported_idx"],
                "subsequent_ocr_calls_after_supported": st_d["subseq_after_supported"],
            },
        }
        track_results.append(obs_rec)
        if progress_cb and proc is not None:
            _emit_job_progress(
                progress_cb,
                stage=f"OCR evaluated track {ti + 1}/{max(1, len(states))}",
                pct=80.0 + 16.0 * ((ti + 1) / max(1, len(states))),
                frames_done=total_span, frames_total=total_span, proc=proc,
            )

    # Interval coverage (early / middle / late thirds of timeline)
    span_len = max(1, total_frames_hint)
    t1 = span_len / 3.0
    t2 = 2.0 * span_len / 3.0
    interval_cov = {
        "early": {"eligible": 0, "attempted": 0},
        "middle": {"eligible": 0, "attempted": 0},
        "late": {"eligible": 0, "attempted": 0},
    }
    for t in track_results:
        fi = float(t["best_source_frame_index"])
        bucket = "early" if fi < t1 else ("middle" if fi < t2 else "late")
        interval_cov[bucket]["eligible"] += 1
        if t["ocr_attempted"]:
            interval_cov[bucket]["attempted"] += 1

    timeline_audit = {
        "eligible_tracks_total": len(track_results),
        "tracks_with_any_ocr": sum(1 for t in track_results if t["ocr_attempted"]),
        "tracks_with_first_attempt": sum(1 for t in track_results if t["ocr_attempted"]),
        "tracks_with_zero_ocr_budget_exhausted": len(deferred_track_ids),
        "deferred_track_ids": deferred_track_ids,
        "withheld_false_tracks_count": len(withheld_false_tracks),
        "ocr_cache_reused_hits": cache_reused_hits,
        "ocr_early_stop_enabled": bool(ocr_early_stop),
        "early_stopped_tracks": early_stopped_tracks,
        "reopened_contradiction_tracks": reopened_tracks,
        "skipped_sufficient_evidence_steps": skipped_sufficient_steps,
        "skipped_no_useful_observation_steps": skipped_no_useful_obs_steps,
        "served_track_best_frames": [t["best_source_frame_index"] for t in track_results if t["ocr_attempted"]],
        "starved_track_best_frames": [t["best_source_frame_index"] for t in track_results if not t["ocr_attempted"]],
        "tracks_with_subsequent_calls_after_supported": sum(1 for t in track_results if int((t.get("track_timings_ms") or {}).get("subsequent_ocr_calls_after_supported", 0)) > 0),
        "total_subsequent_ocr_calls_after_supported": sum(int((t.get("track_timings_ms") or {}).get("subsequent_ocr_calls_after_supported", 0)) for t in track_results),
        "interval_coverage": interval_cov,
    }
    return {
        "track_results": track_results,
        "withheld_false_tracks": withheld_false_tracks,
        "ocr_calls_total": ocr_calls_total,
        "timeline_budget_audit": timeline_audit,
        "first_supported_internal_ms": first_supported_internal_ms,
        "stage_timings": {
            "track_ocr_ms": ocr_ms_sum,
            "track_m5_m6_ms": m5_m6_ms_sum,
            "track_grammar_gate_ms": grammar_ms_sum,
            "track_artifact_write_ms": art_ms_sum,
        },
    }


def _evaluate_plate_track_adaptive(
    *,
    track_id: str,
    items: List[Dict[str, Any]],
    primary_ocr: str,
    secondary_ocr: str,
    use_conditional_second_ocr: bool,
    enable_double_line_split: bool,
    allowed_formats: Sequence[str],
    allow_ai_lead_crop: bool,
    suite: Any,
    detector_runtime: str,
    source_sha256: str,
    crops_dir: Path,
    ocr_calls_budget_rem: int,
    m4_motion_summary: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], int]:
    """Evaluate one defensible plate track: rank distinct frames, original-first OCR, conditional derivatives & 2nd OCR."""
    from m8_standalone.core.types import EngineReadRecord
    from m8_standalone.core.validation import ensure_bgr_uint8, safe_crop_xyxy
    from m8_standalone.frame_selection.quality import assess_plate_crop_quality
    from m8_standalone.fusion.multiframe_plate import fuse_aligned_plate_crops
    from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify, split_double_line_plate
    from m8_standalone.recognition.grammar import solve_plate_hypotheses
    from m8_standalone.recognition.native_script import inspect_native_plate_text
    from m8_standalone.recognition.ocr_engines import aggregate_multiframe_ocr
    from m8_standalone.validation.status_gate import determine_plate_status_and_classification

    # Rank distinct source observations (prefer distinct frame indices separated in time + high quality)
    # Near-duplicate consecutive frames do not flood top-K slots when diverse frames exist.
    sorted_by_q = sorted(items, key=lambda x: -float(x["quality"].composite_rank_score))
    distinct_views: List[Dict[str, Any]] = []
    seen_frames: set[int] = set()
    for it in sorted_by_q:
        fi = int(it["frame_index"])
        if fi in seen_frames:
            continue
        if any(abs(fi - sf) < 2 for sf in seen_frames) and len(sorted_by_q) > 4:
            continue
        seen_frames.add(fi)
        distinct_views.append(it)
        if len(distinct_views) >= 4:
            break
    if not distinct_views:
        distinct_views = sorted_by_q[: min(3, len(sorted_by_q))]

    best = distinct_views[0]
    raw_crop = best["raw_crop"]
    tight_crop = best["tight_crop"]
    padded_crop = best.get("padded_crop")
    best_q = best["quality"]
    det = best["detection"]

    t_track0 = time.perf_counter()
    track_ocr_ms = 0.0
    track_m5_m6_ms = 0.0
    track_grammar_gate_ms = 0.0
    track_artifact_ms = 0.0
    first_supported_attempt_idx: Optional[int] = None
    subsequent_calls_after_supported = 0

    def _is_supported_read(er_obj: EngineReadRecord) -> bool:
        import re as _re
        txt = _re.sub(r"[^A-Z0-9]", "", str(er_obj.unconstrained_text or "").upper())
        if len(txt) < 4 or er_obj.unknown_positions or float(er_obj.calibrated_confidence) < 0.84:
            return False
        return bool(_re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2}|[A-Z0-9]{5,10}", txt))

    def _prep_ocr_img(img: Optional[np.ndarray], layout: str) -> Optional[np.ndarray]:
        if img is None or img.size == 0:
            return None
        if enable_double_line_split and layout == "double_line":
            _, _, strip = split_double_line_plate(img)
            return strip
        return img

    layout_est = best["rect_res"].layout_type
    triggers = _m8_quality_triggers(best_q, det.raw_score)
    calls_used = 0
    attempts: List[Dict[str, Any]] = []

    def _run_ocr(img: np.ndarray, eng: str, route: str, f_idx: int, pts_us: Optional[int], tier: str = "evidentiary") -> EngineReadRecord:
        nonlocal calls_used, track_ocr_ms, first_supported_attempt_idx, subsequent_calls_after_supported
        rt = "pytorch" if "parseq" in eng else ("onnxruntime" if detector_runtime == "openvino" and eng == "ppocr_v4_rec" else detector_runtime)
        t_ocr0 = time.perf_counter()
        er = suite.run_single_engine(img, eng, runtime=rt, device="cpu", temperature=1.15)
        track_ocr_ms += (time.perf_counter() - t_ocr0) * 1000.0
        attempt_idx = calls_used
        if first_supported_attempt_idx is not None:
            subsequent_calls_after_supported += 1
        elif _is_supported_read(er):
            first_supported_attempt_idx = attempt_idx
        calls_used += 1
        attempts.append({
            "frame_index": f_idx,
            "pts_us": pts_us,
            "route": route,
            "engine_id": er.engine_id,
            "model_sha256": er.model_sha256,
            "runtime": rt,
            "tier": tier,
            "raw_text": er.unconstrained_text,
            "native_text_unverified": er.native_text_unverified,
            "raw_score": round(float(er.raw_score), 4),
            "calibrated_confidence": round(float(er.calibrated_confidence), 4),
            "unknown_count": len(er.unknown_positions),
            "elapsed_ms": er.elapsed_ms,
        })
        return er

    # PASS 1 OCR: Original imagery FIRST (no forced rectification / enhancement unless justified!)
    ocr_rt_map: Dict[str, Tuple[EngineReadRecord, np.ndarray, str]] = {}
    if ocr_calls_budget_rem > calls_used:
        orig_in = _prep_ocr_img(raw_crop, layout_est)
        if orig_in is not None:
            er_o = _run_ocr(orig_in, primary_ocr, "original_crop", int(best["frame_index"]), best.get("pts_us"))
            ocr_rt_map["original_crop"] = (er_o, orig_in, "evidentiary")

    # Padded boundary comparison if original uncertain/weak or triggers exist
    need_retry_ocr = (
        "original_crop" not in ocr_rt_map
        or not ocr_rt_map["original_crop"][0].unconstrained_text
        or ocr_rt_map["original_crop"][0].calibrated_confidence < 0.84
        or len(ocr_rt_map["original_crop"][0].unknown_positions) > 0
        or bool(triggers)
    )
    if need_retry_ocr and padded_crop is not None and ocr_calls_budget_rem > calls_used:
        pad_in = _prep_ocr_img(padded_crop, layout_est)
        if pad_in is not None:
            er_p = _run_ocr(pad_in, primary_ocr, "padded_crop", int(best["frame_index"]), best.get("pts_us"))
            ocr_rt_map["padded_crop"] = (er_p, pad_in, "evidentiary")

    # Conditional rectification only when oblique or double-line
    rect_crop = best["rect_crop"]
    if (best["rect_res"].applied and ("OBLIQUE_GEOMETRY" in triggers or layout_est == "double_line" or need_retry_ocr)) and ocr_calls_budget_rem > calls_used:
        r_in = _prep_ocr_img(rect_crop, layout_est)
        if r_in is not None:
            er_r = _run_ocr(r_in, primary_ocr, "rectified_crop", int(best["frame_index"]), best.get("pts_us"))
            ocr_rt_map["rectified_crop"] = (er_r, r_in, "evidentiary")

    # Conditional M5/M6 selective enhancement (on crop ONLY, retaining original!)
    m5_m6_res = {"conventional_crop": None, "ai_lead_crop": None, "decisions": {"m5_invoked": False, "m6_invoked": False}, "m6_consistency_verdict": None}
    if triggers and need_retry_ocr:
        target_for_rest = rect_crop if ("OBLIQUE_GEOMETRY" in triggers and rect_crop.size > 0) else raw_crop
        t_m50 = time.perf_counter()
        m5_m6_res = _apply_selective_m5_m6_crop(
            target_for_rest,
            triggers=triggers,
            allow_ai_lead=allow_ai_lead_crop,
            frame_index=int(best["frame_index"]),
            pts_us=best.get("pts_us"),
            runtime=detector_runtime,
        )
        track_m5_m6_ms += (time.perf_counter() - t_m50) * 1000.0
        if m5_m6_res.get("conventional_crop") is not None and ocr_calls_budget_rem > calls_used:
            conv_in = _prep_ocr_img(m5_m6_res["conventional_crop"], layout_est)
            if conv_in is not None:
                er_c = _run_ocr(conv_in, primary_ocr, "conventional_m5_m6_crop", int(best["frame_index"]), best.get("pts_us"))
                ocr_rt_map["conventional_m5_m6_crop"] = (er_c, conv_in, "evidentiary")
        if m5_m6_res.get("ai_lead_crop") is not None and ocr_calls_budget_rem > calls_used:
            lead_in = _prep_ocr_img(m5_m6_res["ai_lead_crop"], layout_est)
            if lead_in is not None:
                er_l = _run_ocr(lead_in, primary_ocr, "ai_lead_crop", int(best["frame_index"]), best.get("pts_us"), tier="lead")
                ocr_rt_map["ai_lead_crop"] = (er_l, lead_in, "lead")

    # Cross-frame distinct original views (additional frames only, bounded)
    distinct_frame_reads: List[Tuple[EngineReadRecord, float]] = []
    if "original_crop" in ocr_rt_map:
        distinct_frame_reads.append((ocr_rt_map["original_crop"][0], float(best_q.composite_rank_score) + 0.1))
    for dv in distinct_views[1:3]:
        if ocr_calls_budget_rem <= calls_used:
            break
        dv_in = _prep_ocr_img(dv["raw_crop"], dv["rect_res"].layout_type)
        if dv_in is not None:
            er_dv = _run_ocr(dv_in, primary_ocr, f"distinct_original_f{dv['frame_index']}", int(dv["frame_index"]), dv.get("pts_us"))
            distinct_frame_reads.append((er_dv, float(dv["quality"].composite_rank_score) + 0.1))

    if len(distinct_frame_reads) >= 2:
        seq_fused = aggregate_multiframe_ocr(distinct_frame_reads, unknown_char_threshold=0.45, unknown_margin_threshold=0.15)
        if seq_fused is not None and seq_fused.unconstrained_text:
            ocr_rt_map["multiframe_distinct_seq"] = (seq_fused, raw_crop, "evidentiary")

    # Conditional Second Recognizer (PARSeq-Base) when primary unsure / degraded / empty / conflicting
    engine_reads: Dict[str, EngineReadRecord] = {}
    if ocr_rt_map:
        best_evid = max(
            ((k, v) for k, v in ocr_rt_map.items() if v[2] == "evidentiary"),
            key=lambda kv: (kv[1][0].calibrated_confidence if kv[1][0].unconstrained_text else -1.0),
            default=next(iter(ocr_rt_map.items())),
        )
        best_route_name, (best_er, best_img_for_sec, best_tier) = best_evid
        engine_reads[primary_ocr] = best_er
    else:
        best_route_name, best_er, best_img_for_sec, best_tier = "original_crop", None, raw_crop, "evidentiary"

    need_second_ocr = (
        use_conditional_second_ocr
        and secondary_ocr
        and secondary_ocr != primary_ocr
        and (
            best_er is None
            or not best_er.unconstrained_text
            or best_er.calibrated_confidence < 0.88
            or len(best_er.unknown_positions) > 0
            or bool(triggers)
            or len({v[0].unconstrained_text for v in ocr_rt_map.values() if v[0].unconstrained_text}) > 1
        )
    )
    if need_second_ocr and ocr_calls_budget_rem > calls_used:
        sec_target = ocr_rt_map["original_crop"][1] if "original_crop" in ocr_rt_map else best_img_for_sec
        er_sec_orig = _run_ocr(sec_target, secondary_ocr, "secondary_ocr_original", int(best["frame_index"]), best.get("pts_us"))
        engine_reads[secondary_ocr] = er_sec_orig
        # If padded or conventional crop differed, compare 2nd OCR there too if budget remains
        if "padded_crop" in ocr_rt_map and ocr_calls_budget_rem > calls_used and er_sec_orig.calibrated_confidence < 0.85:
            er_sec_pad = _run_ocr(ocr_rt_map["padded_crop"][1], secondary_ocr, "secondary_ocr_padded", int(best["frame_index"]), best.get("pts_us"))
            if er_sec_pad.calibrated_confidence > er_sec_orig.calibrated_confidence:
                engine_reads[secondary_ocr] = er_sec_pad

    # Pick winning evidentiary record vs lead record carefully (never promote lead above clear evidentiary match)
    winning_er = best_er
    if secondary_ocr in engine_reads:
        sec_r = engine_reads[secondary_ocr]
        if winning_er is None or (sec_r.unconstrained_text and sec_r.calibrated_confidence > winning_er.calibrated_confidence + 0.03):
            winning_er = sec_r
            best_route_name = "secondary_ocr_original"

    native_script_evidence: List[Dict[str, Any]] = []
    for att in attempts:
        if att.get("engine_id") == "ppocr_v4_rec" and att.get("native_text_unverified"):
            native_script_evidence.append({
                **inspect_native_plate_text(att["native_text_unverified"]),
                "route": att["route"],
                "frame_index": att["frame_index"],
            })

    t_gg0 = time.perf_counter()
    if winning_er is not None and winning_er.per_char and best_q.usability_verdict != "UNREADABLE":
        gram = solve_plate_hypotheses(
            winning_er.per_char,
            enable_grammar=True,
            allowed_formats=allowed_formats,
            top_n=5,
            unknown_char_threshold=0.45,
            unknown_margin_threshold=0.15,
        )
    else:
        gram = {"unconstrained_text": winning_er.unconstrained_text if winning_er else "", "partial_pattern": "UNREADABLE", "hypotheses": [], "grammar_influence": None}

    gate = determine_plate_status_and_classification(
        quality=best_q,
        hypotheses=gram["hypotheses"],
        engine_reads=engine_reads,
        winning_route=best_route_name,
        used_neural_ocr=True,
        used_ai_restoration=(best_tier == "lead"),
        m6_consistency=m5_m6_res.get("m6_consistency_verdict"),
    )
    track_grammar_gate_ms += (time.perf_counter() - t_gg0) * 1000.0
    if any(n.get("has_han") for n in native_script_evidence):
        if gate["status"] == "READ_CONFIDENT_CANDIDATE":
            gate["status"] = "READ_AMBIGUOUS"
        gate["uncertainty_summary"]["native_script_conflict"] = True

    # Save traceable PNG crop variants on disk
    t_art0 = time.perf_counter()
    crops_dir.mkdir(parents=True, exist_ok=True)
    saved_crops: Dict[str, Dict[str, Any]] = {}
    for variant_name, img_arr, tier_lbl in [
        ("original", raw_crop, "evidentiary"),
        ("tight", tight_crop, "evidentiary"),
        ("padded", padded_crop, "evidentiary"),
        ("rectified", rect_crop if best["rect_res"].applied else None, "evidentiary"),
        ("conventional_m5_m6", m5_m6_res.get("conventional_crop"), "evidentiary"),
        ("ai_lead", m5_m6_res.get("ai_lead_crop"), "lead"),
    ]:
        if img_arr is None or not isinstance(img_arr, np.ndarray) or img_arr.size == 0:
            continue
        p = crops_dir / f"{track_id}_{variant_name}.png"
        cv2.imwrite(str(p), img_arr)
        saved_crops[variant_name] = {
            "role": f"M8_CROP_{track_id.upper()}_{variant_name.upper()}",
            "path": str(p),
            "url": _safe_url_under_artifacts(p),
            "sha256": sha256_file(p),
            "tier": tier_lbl,
            "shape_hw": [int(img_arr.shape[0]), int(img_arr.shape[1])],
        }
    track_artifact_ms += (time.perf_counter() - t_art0) * 1000.0

    # Typed outcome mapping
    st = gate["status"]
    if st == "READ_CONFIDENT_CANDIDATE":
        typed_outcome = "READABLE_CANDIDATE"
    elif st == "UNREADABLE":
        typed_outcome = "CANDIDATE_FOUND_UNREADABLE"
    else:
        typed_outcome = "PARTIAL_OR_CONFLICTING"

    overlap_warns = any("AMBIGUOUS_M7_VEHICLE_ASSOCIATION" in w for w in (det.warnings or []))
    failure_cls = _classify_m8_track_failure(
        status=st,
        native_evidence=native_script_evidence,
        qual=best_q,
        engines_disagree=bool(gate["engines_disagree"]),
        has_vehicle_overlap=overlap_warns,
        det_score=float(det.raw_score),
    )

    obs_record = {
        "local_plate_track_id": track_id,
        "typed_outcome": typed_outcome,
        "status": st,
        "failure_classification": failure_cls,
        "associated_m7_vehicle_track_id": det.associated_m7_vehicle_track_id,
        "m7_vehicle_bbox_xyxy": det.m7_vehicle_bbox_xyxy,
        "best_source_frame_index": int(best["frame_index"]),
        "best_source_pts_us": best.get("pts_us"),
        "best_bbox_xyxy": [round(float(v), 2) for v in det.bbox_xyxy],
        "distinct_source_frames": [
            {
                "frame_index": int(v["frame_index"]),
                "pts_us": v.get("pts_us"),
                "bbox_xyxy": [round(float(x), 2) for x in v["detection"].bbox_xyxy],
                "detector_id": v["detection"].detector_id,
                "proposal_source": v["detection"].proposal_source,
                "det_score": round(float(v["detection"].raw_score), 4),
                "quality_score": v["quality"].composite_rank_score,
                "usability_verdict": v["quality"].usability_verdict,
            }
            for v in distinct_views
        ],
        "raw_ocr_text": winning_er.unconstrained_text if winning_er else "",
        "native_text_unverified": next((n["raw_text"] for n in native_script_evidence if n.get("has_han")), None),
        "partial_pattern": gram["partial_pattern"],
        "normalized_candidates": [h.model_dump() for h in gram["hypotheses"]],
        "top_candidate_text": gram["hypotheses"][0].text if gram["hypotheses"] else "",
        "top_candidate_format": gram["hypotheses"][0].format_type if gram["hypotheses"] else "",
        "calibrated_confidence": round(float(winning_er.calibrated_confidence), 4) if winning_er else 0.0,
        "winning_route": best_route_name,
        "quality_indicators": best_q.model_dump(),
        "rectification": best["rect_res"].model_dump(),
        "selective_decisions": {
            "triggers": triggers,
            **m5_m6_res["decisions"],
            "m4_motion_check": m4_motion_summary,
            "conditional_second_ocr_invoked": bool(need_second_ocr and secondary_ocr in engine_reads),
        },
        "ocr_attempts": attempts,
        "uncertainty_summary": gate["uncertainty_summary"],
        "saved_crops": saved_crops,
        "source_artifact_sha256": source_sha256,
        "track_timings_ms": {
            "ocr_ms": round(track_ocr_ms, 2),
            "m5_m6_ms": round(track_m5_m6_ms, 2),
            "grammar_gate_ms": round(track_grammar_gate_ms, 2),
            "artifact_write_ms": round(track_artifact_ms, 2),
            "total_track_eval_ms": round((time.perf_counter() - t_track0) * 1000.0, 2),
            "first_supported_attempt_index": first_supported_attempt_idx,
            "subsequent_ocr_calls_after_supported": subsequent_calls_after_supported,
        },
    }
    return obs_record, calls_used


def _resolve_m8_plate_detector_id(requested_id: str, fallback_id: str = "yolov9_t384_plate") -> str:
    """Return requested M8 plate detector if its checkpoint exists locally, else fall back cleanly."""
    try:
        from m8_standalone.models.registry import BUILTIN_M8_MODELS
        req_spec = BUILTIN_M8_MODELS.get(requested_id)
        if req_spec is not None and req_spec.file_path.is_file():
            return requested_id
        for cand in ("plate_rtdetr", fallback_id, "yolov9_t384_plate"):
            if cand and cand != requested_id:
                cand_spec = BUILTIN_M8_MODELS.get(cand)
                if cand_spec is not None and cand_spec.file_path.is_file():
                    return cand
    except Exception:
        pass
    return fallback_id or requested_id


def run_m8_find_plates_goal(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    roi_xyxy: Optional[List[float]] = None,
    retry_policy: str = "adaptive",
    retry_budget_intervals: int = 12,
    retry_budget_crops: int = 36,
    retry_budget_ocr_calls: int = 96,
    primary_detector_id: str = "yolov9_t384_plate",
    strong_detector_id: str = "yolov9_s608_plate",
    primary_ocr_engine: str = "ppocr_v4_rec",
    secondary_ocr_engine: str = "parseq_base",
    use_conditional_second_ocr: bool = True,
    enable_double_line_split: bool = True,
    allowed_indian_formats: Optional[List[str]] = None,
    allow_ai_lead_crop: bool = False,
    enable_m4_check: bool = True,
    enable_m7_guidance: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute goal-driven Find Number Plates backend (Pass 1 original-first -> Pass 2 bounded retry)."""
    from m8_standalone.core.types import M8AnalysisConfig, PlateDetectionRecord
    from m8_standalone.core.validation import ensure_bgr_uint8, safe_crop_xyxy
    from m8_standalone.detection.detector import M8PlateDetector
    from m8_standalone.frame_selection.quality import assess_plate_crop_quality
    from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify
    from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
    from m8_standalone.tracking.plate_tracker import ShortWindowPlateTracker
    from m8_standalone.video.io import iter_decoded_frames, probe_video

    ev = get_evidence(session_id, evidence_id)
    src = Path(source_path_override) if source_path_override else Path(ev["source_path"])
    if not src.is_file():
        raise FileNotFoundError(f"Evidence source file missing: {src}")
    reg_sha = str(ev["sha256"])

    meta = probe_video(src)
    sha_before = meta.sha256
    if not source_path_override and sha_before.lower() != reg_sha.lower():
        raise ValueError("Source SHA-256 mismatch against registered evidence before search")

    fmt_list = list(allowed_indian_formats or ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"])
    if int(start_frame) < 0 or (meta.frame_count > 0 and int(start_frame) >= meta.frame_count) or (end_frame is not None and int(end_frame) < int(start_frame)):
        raise ValueError(f"Invalid frame range [{start_frame}, {end_frame}] for video with {meta.frame_count} frames")
    sf = max(0, int(start_frame))
    ef = min(max(0, meta.frame_count - 1), int(end_frame)) if end_frame is not None else max(0, meta.frame_count - 1)
    stride = max(1, int(sample_stride))
    roi = _clip_roi(roi_xyxy, meta.width, meta.height)

    out_dir = ARTIFACTS_DIR / f"goal_m8_{uuid.uuid4().hex[:10]}"
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    t0 = time.perf_counter()
    stage_ms: Dict[str, float] = {
        "probe_verify_ms": 0.0,
        "model_init_ms": 0.0,
        "pass1_decode_ms": 0.0,
        "pass1_m7_ms": 0.0,
        "pass1_detector_ms": 0.0,
        "pass1_crop_quality_ms": 0.0,
        "pass1_m4_ms": 0.0,
        "pass2_decode_ms": 0.0,
        "pass2_detector_ms": 0.0,
        "pass2_crop_quality_ms": 0.0,
        "tracking_ms": 0.0,
        "track_eval_ms": 0.0,
        "track_ocr_ms": 0.0,
        "track_m5_m6_ms": 0.0,
        "track_grammar_gate_ms": 0.0,
        "track_artifact_write_ms": 0.0,
        "report_write_ms": 0.0,
    }
    empty_frames_count = 0
    empty_frame_m7_ms = 0.0
    empty_frame_detector_ms = 0.0
    empty_frame_m7_calls = 0
    empty_frame_detector_calls = 0

    t_init0 = time.perf_counter()
    primary_detector_id = _resolve_m8_plate_detector_id(primary_detector_id, "yolov9_t384_plate")
    strong_detector_id = _resolve_m8_plate_detector_id(strong_detector_id, primary_detector_id)
    detector = M8PlateDetector()
    suite = M8OcrEngineSuite(detector.mgr)
    detector_runtime = "onnxruntime"

    m7_adapter = detector._get_m7_adapter() if enable_m7_guidance else None
    stage_ms["model_init_ms"] = (time.perf_counter() - t_init0) * 1000.0
    m7_vehicle_boxes_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    decoded_indices: List[int] = []
    searched_indices: List[int] = []
    decode_failures: List[int] = []
    retried_indices: List[int] = []
    raw_items: List[Dict[str, Any]] = []
    tiny_noise_rejected: List[Dict[str, Any]] = []
    m4_motion_events: List[Dict[str, Any]] = []

    cfg_pass1 = M8AnalysisConfig(
        detector_id=primary_detector_id,
        detector_runtime=detector_runtime,
        detector_conf=0.22,
        use_m7_vehicle_proposals=False,  # we run direct M7 once cleanly so we can log M7 misses!
        sample_stride=stride,
        allowed_formats=fmt_list,
    )

    total_span = max(1, (ef - sf) + 1)
    prev_small_gray: Optional[np.ndarray] = None
    prev_m4_bgr: Optional[np.ndarray] = None
    scene_cuts: List[int] = []
    detector_calls = 0
    m7_calls = 0
    weak_or_degraded_frames: Dict[int, List[str]] = {}
    m7_missed_plate_frames: set[int] = set()
    detected_plate_frames: set[int] = set()
    detected_m7_vehicle_frames: set[int] = set()
    ambiguous_overlap_count = 0

    # --- PASS 1: Search Original Imagery First ---
    _emit_job_progress(progress_cb, stage="Pass 1: Searching original video frames", pct=2.0, frames_done=0, frames_total=total_span, proc=proc)
    try:
        from m7_standalone.integration import M7DetectionConfig, M7FrameInput
        from m7_standalone.tracking.tracker import MultiObjectTracker
        from m8_standalone.core.validation import bbox_iou_xyxy
        m7_tracker = MultiObjectTracker(tracker_type="bytetrack")
    except Exception:
        M7DetectionConfig = None  # type: ignore
        M7FrameInput = None  # type: ignore
        m7_tracker = None
        bbox_iou_xyxy = None  # type: ignore

    it_p1 = iter(iter_decoded_frames(src, meta, start_frame=sf, end_frame=ef))
    while True:
        t_dec0 = time.perf_counter()
        try:
            idx, pts_us, raw_arr = next(it_p1)
        except StopIteration:
            stage_ms["pass1_decode_ms"] += (time.perf_counter() - t_dec0) * 1000.0
            break
        stage_ms["pass1_decode_ms"] += (time.perf_counter() - t_dec0) * 1000.0
        _check_cancel(cancel_check)
        decoded_indices.append(idx)
        if ((idx - sf) % stride) != 0:
            continue

        bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)
        gray = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
        if prev_small_gray is not None and float(np.mean(np.abs(gray.astype(np.float32) - prev_small_gray.astype(np.float32)))) > 42.0:
            scene_cuts.append(idx)
        prev_small_gray = gray

        searched_indices.append(idx)
        search_frame = bgr8
        roi_ox, roi_oy = 0, 0
        if roi is not None:
            rx1, ry1, rx2, ry2 = [int(round(v)) for v in roi]
            search_frame = bgr8[ry1:ry2, rx1:rx2]
            roi_ox, roi_oy = rx1, ry1

        # Optional M7 vehicle proposals with stateful ByteTrack + same-object duplicate-class suppression
        veh_props: List[Dict[str, Any]] = []
        f_m7_ms = 0.0
        f_m7_calls = 0
        if enable_m7_guidance and m7_adapter is not None and M7DetectionConfig is not None:
            t_m70 = time.perf_counter()
            try:
                m7_res = m7_adapter.analyze_frame(
                    M7FrameInput(frame=bgr8, frame_index=idx, pts_us=pts_us),
                    M7DetectionConfig(model_id="yolox_nano", runtime="onnxruntime", target_group="vehicles", conf_threshold=0.35),
                )
                m7_calls += 1
                f_m7_calls += 1
                # Suppress duplicate class boxes (e.g. car + truck) on the exact same physical object
                dedup_dets = []
                for vd in sorted(m7_res.detections, key=lambda d: -float(d.raw_score)):
                    if not _box_in_roi(vd.bbox_xyxy, roi):
                        continue
                    if bbox_iou_xyxy and any(bbox_iou_xyxy(vd.bbox_xyxy, kept.bbox_xyxy) > 0.70 for kept in dedup_dets):
                        continue
                    dedup_dets.append(vd)
                if m7_tracker is not None and dedup_dets:
                    m7_tracker.update(dedup_dets, bgr8, idx, pts_us, scene_id=len(scene_cuts))
                    for tr in getattr(m7_tracker, "_active", []):
                        if tr.observations and tr.observations[-1].frame_index == idx and not tr.observations[-1].is_predicted:
                            veh_props.append({
                                "track_id": f"track_{tr.track_id}",
                                "class_name": tr.class_name,
                                "bbox_xyxy": list(tr.observations[-1].bbox_xyxy),
                            })
                else:
                    for vd in dedup_dets:
                        veh_props.append({"track_id": None, "class_name": vd.class_name, "bbox_xyxy": vd.bbox_xyxy})
                if veh_props:
                    detected_m7_vehicle_frames.add(idx)
                    m7_vehicle_boxes_by_frame[idx] = veh_props
            except Exception:
                pass
            f_m7_ms = (time.perf_counter() - t_m70) * 1000.0
            stage_ms["pass1_m7_ms"] += f_m7_ms

        # If operator specified a tight ROI, run primary detector directly inside the ROI (native crop boost)
        t_det0 = time.perf_counter()
        recs, tel = detector.detect_plates_in_frame(
            search_frame, cfg_pass1, frame_index=idx, pts_us=pts_us, bit_depth=meta.bit_depth,
            m7_vehicle_boxes=(
                [{"track_id": vp["track_id"], "class_name": vp["class_name"],
                  "bbox_xyxy": [max(0.0, vp["bbox_xyxy"][0] - roi_ox), max(0.0, vp["bbox_xyxy"][1] - roi_oy),
                                min(float(search_frame.shape[1]), vp["bbox_xyxy"][2] - roi_ox), min(float(search_frame.shape[0]), vp["bbox_xyxy"][3] - roi_oy)]}
                 for vp in veh_props if (vp["bbox_xyxy"][2] - roi_ox) > (vp["bbox_xyxy"][0] - roi_ox) and (vp["bbox_xyxy"][3] - roi_oy) > (vp["bbox_xyxy"][1] - roi_oy)]
                if veh_props and roi is not None else (veh_props if veh_props else None)
            ),
        )
        f_det_ms = (time.perf_counter() - t_det0) * 1000.0
        stage_ms["pass1_detector_ms"] += f_det_ms
        f_det_calls = int(tel.get("inference_calls", 1))
        if roi_ox or roi_oy:
            for r in recs:
                r.bbox_xyxy = [r.bbox_xyxy[0] + roi_ox, r.bbox_xyxy[1] + roi_oy, r.bbox_xyxy[2] + roi_ox, r.bbox_xyxy[3] + roi_oy]
                if r.m7_vehicle_bbox_xyxy:
                    r.m7_vehicle_bbox_xyxy = [r.m7_vehicle_bbox_xyxy[0] + roi_ox, r.m7_vehicle_bbox_xyxy[1] + roi_oy, r.m7_vehicle_bbox_xyxy[2] + roi_ox, r.m7_vehicle_bbox_xyxy[3] + roi_oy]
        detector_calls += f_det_calls
        recs = [r for r in recs if _box_in_roi(r.bbox_xyxy, roi)]

        if not veh_props and not recs:
            empty_frames_count += 1
            empty_frame_m7_ms += f_m7_ms
            empty_frame_detector_ms += f_det_ms
            empty_frame_m7_calls += f_m7_calls
            empty_frame_detector_calls += f_det_calls

        if veh_props and not recs:
            m7_missed_plate_frames.add(idx)
            weak_or_degraded_frames.setdefault(idx, []).append("M7_VEHICLE_NO_PLATE")

        t_cq0 = time.perf_counter()
        for r in recs:
            if any("AMBIGUOUS_M7_VEHICLE_ASSOCIATION" in w for w in r.warnings):
                ambiguous_overlap_count += 1
            bw = r.bbox_xyxy[2] - r.bbox_xyxy[0]
            bh = r.bbox_xyxy[3] - r.bbox_xyxy[1]
            # Keep tiny/noise telemetry separate if far too small (< 14x5 px)
            if bw < 14 or bh < 5:
                tiny_noise_rejected.append({"frame_index": idx, "bbox": r.bbox_xyxy, "score": r.raw_score, "reason": "TINY_SUBMIN_DETECTION"})
                if r.raw_score >= 0.30:
                    weak_or_degraded_frames.setdefault(idx, []).append("TINY_CANDIDATE_RETRY")
                continue

            detected_plate_frames.add(idx)
            raw_crop = safe_crop_xyxy(bgr8, r.bbox_xyxy, pad_ratio=0.06)
            tight_crop = safe_crop_xyxy(bgr8, r.bbox_xyxy, pad_ratio=0.0)
            padded_crop = safe_crop_xyxy(bgr8, r.bbox_xyxy, pad_ratio=0.16)
            rect_crop, rect_res = detect_plate_quad_and_rectify(raw_crop, apply_homography=True)
            qual = assess_plate_crop_quality(rect_crop if rect_crop.size > 0 else raw_crop, layout_type=rect_res.layout_type, perspective_skew_deg=rect_res.perspective_skew_deg)
            trigs = _m8_quality_triggers(qual, r.raw_score)
            if trigs:
                weak_or_degraded_frames.setdefault(idx, []).extend(trigs)
            raw_items.append({
                "frame_index": idx, "pts_us": pts_us, "detection": r,
                "raw_crop": raw_crop, "tight_crop": tight_crop, "padded_crop": padded_crop,
                "rect_crop": rect_crop, "rect_res": rect_res, "quality": qual,
            })
        stage_ms["pass1_crop_quality_ms"] += (time.perf_counter() - t_cq0) * 1000.0

        # Periodic light M4 reliability sample on motion intervals (bounded to max 6 checks in Pass 1)
        if enable_m4_check and (idx % max(10, stride * 10)) == 0 and len(m4_motion_events) < 6:
            t_m40 = time.perf_counter()
            if prev_m4_bgr is not None:
                m4_motion_events.append({"frame_index": idx, **_check_m4_motion_reliability(prev_m4_bgr, bgr8)})
            prev_m4_bgr = bgr8
            stage_ms["pass1_m4_ms"] += (time.perf_counter() - t_m40) * 1000.0

        if progress_cb and (len(searched_indices) % max(1, min(15, total_span // 12)) == 0 or idx == ef):
            done = (idx - sf) + 1
            _emit_job_progress(
                progress_cb,
                stage=f"Pass 1: Original search frame {idx}/{ef}",
                pct=2.0 + 56.0 * (done / total_span),
                frames_done=done,
                frames_total=total_span,
                proc=proc,
                extra={"counts": {"decoded": len(decoded_indices), "searched": len(searched_indices), "raw_candidates": len(raw_items)}},
            )

    # Identify track gap frames (e.g. f578 between f577 & f579)
    sorted_plate_f = sorted(detected_plate_frames)
    gap_frames: set[int] = set()
    for a, b in zip(sorted_plate_f, sorted_plate_f[1:]):
        if 1 < (b - a) <= 3:
            for gf in range(a + 1, b):
                if gf not in detected_plate_frames and sf <= gf <= ef:
                    gap_frames.add(gf)
                    weak_or_degraded_frames.setdefault(gf, []).append("TRACK_GAP_DROPOUT")

    # --- PASS 2: Bounded Targeted Retry ---
    retry_log: List[Dict[str, Any]] = []
    budget_exhausted: List[str] = []
    pass2_decodes_cnt = 0
    if retry_policy.lower() == "adaptive" and retry_budget_intervals > 0 and retry_budget_crops > 0:
        # Prioritize gaps & M7-missed frames first, then degraded/weak frames, bounded by budget
        prio_items: List[Tuple[int, int, List[str]]] = []
        for fi, reasons in weak_or_degraded_frames.items():
            uniq_r = sorted(set(reasons))
            prio = 0 if ("TRACK_GAP_DROPOUT" in uniq_r or "M7_VEHICLE_NO_PLATE" in uniq_r) else (1 if "WEAK_DETECTOR_CONFIDENCE" in uniq_r else 2)
            prio_items.append((prio, fi, uniq_r))
        prio_items.sort(key=lambda x: (x[0], x[1]))

        max_retry_frames = min(len(prio_items), retry_budget_intervals * 2)
        if len(prio_items) > max_retry_frames:
            budget_exhausted.append(f"RETRY_INTERVAL_BUDGET_REACHED ({max_retry_frames}/{len(prio_items)} candidate frames examined)")
        chosen_retries = prio_items[:max_retry_frames]
        chosen_map = {fi: rs for _, fi, rs in chosen_retries}

        if chosen_map:
            _emit_job_progress(progress_cb, stage=f"Pass 2: Retrying {len(chosen_map)} promising frames with {strong_detector_id}", pct=60.0, frames_done=total_span, frames_total=total_span, proc=proc)
            cfg_pass2 = M8AnalysisConfig(
                detector_id=strong_detector_id,
                detector_runtime="onnxruntime",
                detector_conf=0.22,
                use_m7_vehicle_proposals=False,
                allowed_formats=fmt_list,
            )
            min_rf, max_rf = min(chosen_map.keys()), max(chosen_map.keys())
            existing_by_frame = {}
            for it in raw_items:
                existing_by_frame.setdefault(int(it["frame_index"]), []).append(it)

            it_p2 = iter(iter_decoded_frames(src, meta, start_frame=min_rf, end_frame=max_rf))
            while True:
                t_dec2 = time.perf_counter()
                try:
                    ridx, rpts_us, rarr = next(it_p2)
                except StopIteration:
                    stage_ms["pass2_decode_ms"] += (time.perf_counter() - t_dec2) * 1000.0
                    break
                stage_ms["pass2_decode_ms"] += (time.perf_counter() - t_dec2) * 1000.0
                pass2_decodes_cnt += 1
                _check_cancel(cancel_check)
                if ridx not in chosen_map:
                    continue
                if len(retried_indices) >= retry_budget_crops:
                    budget_exhausted.append(f"RETRY_CROP_BUDGET_REACHED ({retry_budget_crops})")
                    break
                retried_indices.append(ridx)
                bgr8, _ = ensure_bgr_uint8(rarr, bit_depth=meta.bit_depth)
                vprops = m7_vehicle_boxes_by_frame.get(ridx)
                t_det2 = time.perf_counter()
                srecs, stel = detector.detect_plates_in_frame(
                    bgr8, cfg_pass2, frame_index=ridx, pts_us=rpts_us, bit_depth=meta.bit_depth,
                    m7_vehicle_boxes=vprops,
                )
                stage_ms["pass2_detector_ms"] += (time.perf_counter() - t_det2) * 1000.0
                detector_calls += int(stel.get("inference_calls", 1))
                srecs = [r for r in srecs if _box_in_roi(r.bbox_xyxy, roi) and (r.bbox_xyxy[2] - r.bbox_xyxy[0]) >= 14 and (r.bbox_xyxy[3] - r.bbox_xyxy[1]) >= 5]
                added = 0
                t_cq2 = time.perf_counter()
                for sr in srecs:
                    sr_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.06)
                    st_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.0)
                    sp_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.16)
                    srect_c, srect_r = detect_plate_quad_and_rectify(sr_c, apply_homography=True)
                    sq = assess_plate_crop_quality(srect_c if srect_c.size > 0 else sr_c, layout_type=srect_r.layout_type, perspective_skew_deg=srect_r.perspective_skew_deg)
                    raw_items.append({
                        "frame_index": ridx, "pts_us": rpts_us, "detection": sr,
                        "raw_crop": sr_c, "tight_crop": st_c, "padded_crop": sp_c,
                        "rect_crop": srect_c, "rect_res": srect_r, "quality": sq,
                    })
                    added += 1
                stage_ms["pass2_crop_quality_ms"] += (time.perf_counter() - t_cq2) * 1000.0
                retry_log.append({
                    "frame_index": ridx,
                    "pts_us": rpts_us,
                    "triggers": chosen_map[ridx],
                    "action": f"strong_detector:{strong_detector_id}",
                    "model": strong_detector_id,
                    "settings": {"detector_conf": 0.22, "runtime": "onnxruntime", "m7_vehicle_rois": len(vprops or [])},
                    "outcome": "accepted" if added > 0 else "rejected",
                    "detections_recovered": added,
                })

    # --- Track Assignment & Adaptive Per-Track OCR ---
    _emit_job_progress(progress_cb, stage="Tracking & ranking plate observations", pct=78.0, frames_done=total_span, frames_total=total_span, proc=proc)
    t_trk0 = time.perf_counter()
    tracker = ShortWindowPlateTracker(max_gap_frames=max(6, 2 * stride), min_iou=0.12, max_center_shift_px=95.0)
    by_f: Dict[int, List[Dict[str, Any]]] = {}
    for it in raw_items:
        by_f.setdefault(int(it["frame_index"]), []).append(it)

    dets_by_track: Dict[str, List[Dict[str, Any]]] = {}
    scene_id = 0
    cut_set = set(scene_cuts)
    for fi in sorted(by_f.keys()):
        if fi in cut_set:
            scene_id += 1
        assigned = tracker.update([x["detection"] for x in by_f[fi]], fi, scene_id=scene_id)
        for tid, drec in assigned:
            for cand in by_f[fi]:
                if cand["detection"].plate_det_id == drec.plate_det_id:
                    dets_by_track.setdefault(tid, []).append(cand)
                    break
    tracker.finalize()
    stage_ms["tracking_ms"] = (time.perf_counter() - t_trk0) * 1000.0

    t_te0 = time.perf_counter()
    eval_out = _evaluate_plate_tracks_two_phase(
        dets_by_track=dets_by_track,
        ocr_calls_budget=int(retry_budget_ocr_calls),
        frame_w=int(meta.width),
        frame_h=int(meta.height),
        total_frames_hint=int(meta.frame_count or total_span),
        primary_ocr=primary_ocr_engine,
        secondary_ocr=secondary_ocr_engine,
        use_conditional_second_ocr=use_conditional_second_ocr,
        enable_double_line_split=enable_double_line_split,
        allowed_formats=fmt_list,
        allow_ai_lead_crop=allow_ai_lead_crop,
        suite=suite,
        detector_runtime=detector_runtime,
        source_sha256=sha_before,
        crops_dir=crops_dir,
        m4_motion_events=m4_motion_events,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
        total_span=total_span,
        proc=proc,
    )
    ocr_calls_total = int(eval_out["ocr_calls_total"])
    track_results = eval_out["track_results"]
    withheld_false_tracks = eval_out["withheld_false_tracks"]
    stage_ms["track_ocr_ms"] = float(eval_out["stage_timings"]["track_ocr_ms"])
    stage_ms["track_m5_m6_ms"] = float(eval_out["stage_timings"]["track_m5_m6_ms"])
    stage_ms["track_grammar_gate_ms"] = float(eval_out["stage_timings"]["track_grammar_gate_ms"])
    stage_ms["track_artifact_write_ms"] = float(eval_out["stage_timings"]["track_artifact_write_ms"])
    stage_ms["track_eval_ms"] = (time.perf_counter() - t_te0) * 1000.0

    if ocr_calls_total >= int(retry_budget_ocr_calls):
        budget_exhausted.append(f"OCR_CALL_BUDGET_REACHED ({ocr_calls_total}/{retry_budget_ocr_calls})")

    sha_after = sha256_file(src)
    if sha_after.lower() != sha_before.lower():
        raise ValueError("Source SHA-256 changed during processing")

    coverage = _build_coverage_summary(
        sf=sf, ef=ef, sample_stride=stride,
        decoded_indices=decoded_indices, searched_indices=searched_indices,
        retried_indices=retried_indices, decode_failures=decode_failures,
    )

    readable_cnt = sum(1 for t in track_results if t["typed_outcome"] == "READABLE_CANDIDATE")
    partial_cnt = sum(1 for t in track_results if t["typed_outcome"] == "PARTIAL_OR_CONFLICTING")
    unreadable_cnt = sum(1 for t in track_results if t["typed_outcome"] == "CANDIDATE_FOUND_UNREADABLE")

    if not track_results:
        goal_outcome = "NO_CANDIDATE_FOUND"
    elif readable_cnt > 0:
        goal_outcome = "READABLE_CANDIDATE"
    elif partial_cnt > 0:
        goal_outcome = "PARTIAL_OR_CONFLICTING"
    else:
        goal_outcome = "CANDIDATE_FOUND_UNREADABLE"

    root_causes = {
        "m7_vehicle_frames_with_zero_pass1_plates": len(m7_missed_plate_frames),
        "track_gap_frames_detected": len(gap_frames),
        "tiny_noise_rejected_count": len(tiny_noise_rejected),
        "ambiguous_vehicle_overlap_count": ambiguous_overlap_count,
        "non_indian_script_tracks": sum(1 for t in track_results if t["failure_classification"] == "NON_INDIAN_SCRIPT_DETECTED"),
        "ocr_disagreement_tracks": sum(1 for t in track_results if t["failure_classification"] == "OCR_DISAGREEMENT_OR_AMBIGUOUS_GLYPHS"),
        "insufficient_detail_tracks": sum(1 for t in track_results if t["failure_classification"] == "INSUFFICIENT_PIXEL_DETAIL"),
    }

    artifacts: List[Dict[str, Any]] = []
    for t in track_results:
        for sc in t["saved_crops"].values():
            artifacts.append(sc)

    json_p = out_dir / "plates_goal_results.json"
    summary_payload = {
        "goal": "find_plates",
        "module": "M8",
        "goal_outcome": goal_outcome,
        "effective_tier": "lead" if allow_ai_lead_crop else "analysis",
        "effective_determinism": "D1",
        "source_integrity": {
            "source_path": str(src),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": sha_before.lower() == sha_after.lower(),
            "width": meta.width,
            "height": meta.height,
            "codec": meta.codec,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
        },
        "coverage": coverage,
        "retry_policy": {
            "mode": retry_policy,
            "retry_budget_intervals": retry_budget_intervals,
            "retry_budget_crops": retry_budget_crops,
            "retry_budget_ocr_calls": retry_budget_ocr_calls,
            "budget_exhausted_reasons": budget_exhausted,
            "retries_executed": retry_log,
        },
        "m4_motion_checks": m4_motion_events,
        "summary": {
            "total_plate_tracks": len(track_results),
            "readable_candidates": readable_cnt,
            "partial_or_conflicting": partial_cnt,
            "candidate_found_unreadable": unreadable_cnt,
            "detector_inference_calls": detector_calls,
            "m7_guidance_calls": m7_calls,
            "ocr_inference_calls": ocr_calls_total,
            "peak_rss_mb": _process_peak_mb(proc),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
        "root_cause_breakdown": root_causes,
        "stage1_telemetry": {
            "stage_timings_ms": {k: round(float(v), 2) for k, v in stage_ms.items()},
            "empty_interval_stats": {
                "frames_decoded": len(decoded_indices),
                "frames_searched": len(searched_indices),
                "frames_zero_vehicles_zero_plates": empty_frames_count,
                "frames_with_vehicle_zero_plates": len(m7_missed_plate_frames),
                "frames_with_plates": len(detected_plate_frames),
                "empty_frame_m7_ms": round(empty_frame_m7_ms, 2),
                "empty_frame_detector_ms": round(empty_frame_detector_ms, 2),
                "empty_frame_m7_calls": empty_frame_m7_calls,
                "empty_frame_detector_calls": empty_frame_detector_calls,
            },
            "timeline_budget_audit": {
                **eval_out["timeline_budget_audit"],
                "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            "decoder_counters": {
                "probe_decodes": int(meta.frame_count),
                "first_pass_decodes": len(decoded_indices),
                "retry_decodes": int(pass2_decodes_cnt),
                "retry_cache_hits": 0,
                "total_source_frame_decodes": int(meta.frame_count) + len(decoded_indices) + int(pass2_decodes_cnt),
            },
        },
        "observations": track_results,
        "withheld_false_tracks": withheld_false_tracks[:30],
        "rejected_tiny_detections": tiny_noise_rejected[:30],
    }
    json_p.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts.append({
        "role": "M8_GOAL_JSON",
        "path": str(json_p),
        "url": _safe_url_under_artifacts(json_p),
        "sha256": sha256_file(json_p),
        "size_bytes": json_p.stat().st_size,
    })

    csv_p = out_dir / "plates_goal_results.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as cf:
        cw = csv.writer(cf)
        cw.writerow(["track_id", "typed_outcome", "status", "failure_classification", "top_candidate_text", "raw_ocr_text", "native_text_unverified", "calibrated_confidence", "winning_route", "best_frame", "best_pts_us", "m7_vehicle_track"])
        for t in track_results:
            cw.writerow([
                t["local_plate_track_id"], t["typed_outcome"], t["status"], t["failure_classification"],
                t["top_candidate_text"], t["raw_ocr_text"], t.get("native_text_unverified") or "",
                t["calibrated_confidence"], t["winning_route"], t["best_source_frame_index"],
                t.get("best_source_pts_us"), t.get("associated_m7_vehicle_track_id") or "",
            ])
    artifacts.append({
        "role": "M8_GOAL_CSV",
        "path": str(csv_p),
        "url": _safe_url_under_artifacts(csv_p),
        "sha256": sha256_file(csv_p),
        "size_bytes": csv_p.stat().st_size,
    })

    summary_payload["artifacts"] = artifacts
    summary_payload["frames_processed"] = len(decoded_indices)
    summary_payload["frames_total"] = total_span
    return summary_payload


# ---------------------------------------------------------------------------
# M9 Goal: Find Faces (Shared Two-Pass Adaptive Path, Zero Biometrics)
# ---------------------------------------------------------------------------

def _verify_m9_face_track_validity(
    *,
    best: Dict[str, Any],
    items_sorted: Sequence[Dict[str, Any]],
    all_raw_items: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Separate structural face validity (skin/cross-detector/M7/persistence) from crop restoration sharpness."""
    from m7_standalone.core.validation import bbox_iou_xyxy
    from m9_standalone.detection.face_detector import detect_faces_in_frame

    det = best["detection"]
    best_q = best["quality"]
    raw_crop = best["raw_crop"]
    mono_ir = bool(best.get("is_monochrome_ir", False))
    m7_ok = bool("m7" in str(det.proposal_source).lower())
    det_score = float(det.raw_score)
    n_obs = len(items_sorted)
    bw = float(det.bbox_xyxy[2] - det.bbox_xyxy[0])
    bh = float(det.bbox_xyxy[3] - det.bbox_xyxy[1])
    det_id_base = str(det.detector_id).split(":")[0].lower()

    skin_ratio = 0.0
    if not mono_ir and raw_crop.ndim == 3 and raw_crop.shape[2] >= 3 and raw_crop.size > 0:
        ycrcb = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2YCrCb)
        skin_mask = (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
        skin_ratio = float(skin_mask.mean())

    # 1. Check full-frame cross-detector overlap across already collected sibling detections (e.g., yunet <-> scrfd)
    cross_det_confirmed = False
    if all_raw_items:
        for it in items_sorted:
            f_it = int(it["frame_index"])
            b_it = it["detection"].bbox_xyxy
            for other in all_raw_items:
                other_det = other["detection"]
                if str(other_det.detector_id).split(":")[0].lower() == det_id_base:
                    continue
                if abs(int(other["frame_index"]) - f_it) <= 2 and bbox_iou_xyxy(b_it, other_det.bbox_xyxy) >= 0.30:
                    cross_det_confirmed = True
                    break
            if cross_det_confirmed:
                break

    # 2. If still unconfirmed & borderline, run sibling detector on raw crop
    reconfirm_checked = False
    need_cross = (not cross_det_confirmed) and (not m7_ok) and (
        det_score < 0.72
        or n_obs <= 3
        or (not mono_ir and skin_ratio < 0.05)
        or float(best_q.pose_distortion_score) > 0.85
    )
    if need_cross and raw_crop.size > 0 and min(raw_crop.shape[:2]) >= 16:
        reconfirm_checked = True
        try:
            other_det = "scrfd_500m_bn" if "yunet" in det_id_base else "yunet_2023mar"
            c_other = detect_faces_in_frame(raw_crop, frame_index=0, detector_id=other_det, runtime="onnxruntime", score_thresh=0.40)
            c_same = detect_faces_in_frame(raw_crop, frame_index=0, detector_id="yunet_2023mar" if "yunet" in det_id_base else "scrfd_500m_bn", runtime="onnxruntime", score_thresh=0.42)
            cross_det_confirmed = bool(c_other) or (bool(c_same) and (mono_ir or skin_ratio >= 0.04))
        except Exception:
            cross_det_confirmed = False

    if m7_ok or cross_det_confirmed:
        return {"status": "VALID", "valid": True, "withheld": False, "skin_ratio": round(skin_ratio, 4), "cross_det_confirmed": cross_det_confirmed, "reason": "M7_OR_CROSS_DETECTOR_CONFIRMED"}

    if det_score >= 0.70 and (mono_ir or skin_ratio >= 0.05):
        return {"status": "VALID", "valid": True, "withheld": False, "skin_ratio": round(skin_ratio, 4), "cross_det_confirmed": False, "reason": "STRONG_DETECTOR_AND_TONE_EVIDENCE"}

    if n_obs >= 4 and (mono_ir or skin_ratio >= 0.04):
        return {"status": "VALID", "valid": True, "withheld": False, "skin_ratio": round(skin_ratio, 4), "cross_det_confirmed": False, "reason": "PERSISTENT_MULTI_FRAME_FACE_TRACK"}

    # Color video daylight/well-lit false positives: foliage, asphalt, taillight reflections, bumper edges
    # (Skip skin rejection when crop is severely underexposed > 0.45 where YCrCb chroma drops)
    very_dark_crop = float(best_q.underexposed_fraction) > 0.45
    if not mono_ir and not very_dark_crop and det_score < 0.65 and not cross_det_confirmed and (
        (skin_ratio < 0.04 and n_obs <= 4)
        or (n_obs == 1 and min(bw, bh) < 28.0)
    ):
        return {
            "status": "NON_FACE_FALSE_POSITIVE",
            "valid": False,
            "withheld": True,
            "skin_ratio": round(skin_ratio, 4),
            "cross_det_confirmed": False,
            "reconfirm_checked": reconfirm_checked,
            "reason": "NO_M7_PERSON_NO_CROSS_DET_LOW_SKIN_OR_MICRO_REFLECTION",
        }

    # Borderline / inconclusive candidates kept explicitly with uncertainty reason rather than mislabeling usable
    return {
        "status": "INCONCLUSIVE",
        "valid": False,
        "withheld": False,
        "skin_ratio": round(skin_ratio, 4),
        "cross_det_confirmed": cross_det_confirmed,
        "reason": "SINGLE_FRAME_UNCONFIRMED_OR_LOW_EVIDENCE",
    }


def _finalize_m9_face_tracks(
    *,
    f_tracks: Dict[str, List[Dict[str, Any]]],
    base_cfg: Any,
    scene_cuts: Sequence[int],
    m9_mf: bool,
    crops_dir: Path,
    m4_motion_events: Sequence[Dict[str, Any]],
    sha_before: str,
    cancel_check: Optional[Callable[[], bool]],
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    total_span: int = 1,
    proc: Optional[psutil.Process] = None,
    job_t0: Optional[float] = None,
) -> Dict[str, Any]:
    """Shared M9 track finalization: face validity gate, conservative/multiframe restoration, and artifacts."""
    from m9_standalone.consistency.analyzer import build_uncertainty_report
    from m9_standalone.restoration.helpers import build_comparison_contact_sheet
    from m9_standalone.frame_selection.selector import select_best_face_observations
    from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
    from m9_standalone.video.processor import _run_restoration_suite_on_observation

    cut_set = set(scene_cuts)
    f_results: List[Dict[str, Any]] = []
    rejected_fp_tracks: List[Dict[str, Any]] = []
    m9_artifacts: List[Dict[str, Any]] = []
    mf9_ms = 0.0
    rest9_ms = 0.0
    art9_ms = 0.0
    first_usable_face_ms: Optional[float] = None
    n_tracks = max(1, len(f_tracks))

    all_raw_items = [it for lst in f_tracks.values() for it in lst]
    for ti, (tid, items) in enumerate(sorted(f_tracks.items())):
        _check_cancel(cancel_check)
        items_s = sorted(items, key=lambda x: int(x["frame_index"]))
        sel = select_best_face_observations(items_s, top_n=base_cfg.top_k_frames)
        accepted, rejected = sel["accepted"], sel["rejected"]
        best = accepted[0] if accepted else max(items_s, key=lambda x: float(x["quality"].composite_rank_score))
        best_q = best["quality"]

        validity = _verify_m9_face_track_validity(best=best, items_sorted=items_s, all_raw_items=all_raw_items)
        if validity["withheld"]:
            rejected_fp_tracks.append({
                "local_face_track_id": tid,
                "best_source_frame_index": int(best["frame_index"]),
                "best_source_pts_us": best.get("pts_us"),
                "best_bbox_xyxy": [round(float(v), 2) for v in best["detection"].bbox_xyxy],
                "detector_id": best["detection"].detector_id,
                "det_score": round(float(best["detection"].raw_score), 4),
                "distinct_observations_count": len(items_s),
                "restoration_sharpness_verdict": best_q.usability_verdict,
                "face_validity": validity,
            })
            continue

        trigs = _m9_face_triggers(best_q, float(best["detection"].raw_score))
        t_photo = ["nlm_denoise", "clahe", "auto_gamma"] if ("LOCAL_ILLUMINATION_ISSUE" in trigs or "RECOVERABLE_BLUR_OR_LOW_SHARP" in trigs) else ["nlm_denoise"]
        t_det = ["edge_aware_sharpen"] if "RECOVERABLE_BLUR_OR_LOW_SHARP" in trigs else []
        eff_cfg = base_cfg.model_copy(update={"photometric_ops": t_photo, "detail_ops": t_det})

        retry_decisions: List[Dict[str, Any]] = []
        if not trigs and validity["valid"]:
            retry_decisions.append({"trigger": "NONE_CLEAR_FACE", "action": "RETAIN_CONSERVATIVE_ORIGINAL", "outcome": "skipped_unnecessary"})
        if trigs:
            retry_decisions.append({"trigger": ",".join(trigs), "action": f"M5_M6_SELECTIVE(photo={t_photo},detail={t_det})", "outcome": "accepted"})

        t_mf = time.perf_counter()
        fused_bgr = None
        mf_info: Dict[str, Any] = {"applied": False, "contributors": [], "rejected_inputs": [], "withheld_reason": None}
        if m9_mf and len(accepted) >= 2:
            c_grp, r_mf = [best], []
            bf = int(best["frame_index"])
            for cand in accepted:
                if cand is best:
                    continue
                cf = int(cand["frame_index"])
                lo, hi = min(bf, cf), max(bf, cf)
                if any(lo < sc <= hi for sc in cut_set):
                    r_mf.append({"frame_index": cf, "reason": "SCENE_BOUNDARY_CROSSED"})
                    continue
                c_grp.append(cand)
            if len(c_grp) >= 2:
                mf_res = fuse_compatible_face_observations(c_grp, method=eff_cfg.multiframe_method)
                if mf_res.get("applied") and mf_res.get("fused_bgr") is not None:
                    fused_bgr = mf_res["fused_bgr"]
                mf_info = {"applied": bool(mf_res.get("applied")), "contributors": mf_res.get("contributors", []), "rejected_inputs": list(mf_res.get("rejected_inputs", [])) + r_mf, "withheld_reason": mf_res.get("withheld_reason")}
            else:
                mf_info["rejected_inputs"] = r_mf
                mf_info["withheld_reason"] = "CONTINUITY_BROKEN_ACROSS_SCENE_BOUNDARY"
        mf9_ms += (time.perf_counter() - t_mf) * 1000.0

        t_rs = time.perf_counter()
        v_imgs, alts = _run_restoration_suite_on_observation(
            raw_crop=best["raw_crop"], aligned_img=best["aligned_img"], geometry=best["geometry"], validity_mask=best["validity_mask"],
            cfg=eff_cfg, frame_index=int(best["frame_index"]), pts_us=best.get("pts_us"),
            mono_ir=bool(best.get("is_monochrome_ir", False)), multiframe_fused_bgr=fused_bgr, include_b64=False,
        )
        uncert = build_uncertainty_report(best_q, alts)
        rest9_ms += (time.perf_counter() - t_rs) * 1000.0

        t_a = time.perf_counter()
        crops_dir.mkdir(parents=True, exist_ok=True)
        saved_v: Dict[str, Any] = {}
        for vn, vi in v_imgs.items():
            vp = crops_dir / f"{tid}_{vn}.png"
            cv2.imwrite(str(vp), vi)
            ra = alts[vn]
            vr = {
                "role": f"M9_FACE_{tid.upper()}_{vn.upper()}", "path": str(vp), "url": _safe_url_under_artifacts(vp),
                "sha256": sha256_file(vp), "tier": ra.effective_tier, "output_class": ra.output_class.value,
                "watermarked": ra.watermarked, "operation_or_model": ra.operation_or_model,
                "shape_hw": [int(vi.shape[0]), int(vi.shape[1])],
                "forward_degradation_residual": ra.forward_degradation_residual.model_dump() if hasattr(ra.forward_degradation_residual, "model_dump") else ra.forward_degradation_residual,
            }
            saved_v[vn] = vr
            m9_artifacts.append(vr)
        sh_tup = {k: (v_imgs[k], alts[k].display_name, alts[k].output_class.value) for k in alts.keys() if k in v_imgs}
        sh_img = build_comparison_contact_sheet(sh_tup, tile_size=240)
        sp = crops_dir / f"{tid}_comparison_sheet.png"
        cv2.imwrite(str(sp), sh_img)
        sh_rec = {"role": f"M9_COMPARISON_{tid.upper()}", "path": str(sp), "url": _safe_url_under_artifacts(sp), "sha256": sha256_file(sp), "tier": "evidentiary"}
        m9_artifacts.append(sh_rec)
        art9_ms += (time.perf_counter() - t_a) * 1000.0

        if validity["status"] == "INCONCLUSIVE":
            typed_o = "UNCERTAIN_FACE_CANDIDATE"
        elif best_q.insufficient_source_detail:
            typed_o = "INSUFFICIENT_SOURCE_DETAIL"
        else:
            typed_o = "DETECTED_USABLE_FACE"
            if first_usable_face_ms is None and job_t0 is not None:
                first_usable_face_ms = round((time.perf_counter() - job_t0) * 1000.0, 2)

        f_results.append({
            "local_face_track_id": tid,
            "typed_outcome": typed_o,
            "biometric_identity_enabled": False,
            "face_validity": validity,
            "restoration_sharpness_verdict": best_q.usability_verdict,
            "best_source_frame_index": int(best["frame_index"]),
            "best_source_pts_us": best.get("pts_us"),
            "best_bbox_xyxy": [round(float(v), 2) for v in best["detection"].bbox_xyxy],
            "detector_id": best["detection"].detector_id,
            "m7_person_roi_used": bool("m7" in str(best["detection"].proposal_source).lower()),
            "distinct_observations_count": len(items_s),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "quality_indicators": best_q.model_dump(),
            "multiframe_fusion": mf_info,
            "selective_decisions": {
                "triggers": trigs,
                "photometric_ops": t_photo,
                "detail_ops": t_det,
                "m4_motion_check": m4_motion_events[0] if m4_motion_events else None,
                "retry_decisions": retry_decisions,
            },
            "uncertainty_analysis": uncert,
            "saved_variants": saved_v,
            "comparison_sheet": sh_rec,
            "source_artifact_sha256": sha_before,
        })
        if progress_cb and proc is not None:
            _emit_job_progress(progress_cb, stage=f"Restored face track {ti + 1}/{n_tracks}", pct=76.0 + 20.0 * ((ti + 1) / n_tracks), frames_done=total_span, frames_total=total_span, proc=proc)

    return {
        "track_results": f_results,
        "rejected_false_positive_tracks": rejected_fp_tracks,
        "artifacts": m9_artifacts,
        "first_supported_internal_ms": first_usable_face_ms,
        "stage_timings": {"track_multiframe_ms": mf9_ms, "track_restoration_ms": rest9_ms, "track_artifact_write_ms": art9_ms},
    }


def _m9_face_triggers(qual: Any, det_score: float) -> List[str]:
    triggers: List[str] = []
    if det_score < 0.55:
        triggers.append("WEAK_FACE_CONFIDENCE")
    if min(qual.face_width_px, qual.face_height_px) < 32:
        triggers.append("SMALL_FACE_TARGET")
    if qual.underexposed_fraction > 0.30 or qual.highlight_clip_fraction > 0.30:
        triggers.append("LOCAL_ILLUMINATION_ISSUE")
    if qual.blur_severity > 0.45 or qual.laplacian_sharpness < 35.0:
        triggers.append("RECOVERABLE_BLUR_OR_LOW_SHARP")
    if qual.insufficient_source_detail:
        triggers.append("INSUFFICIENT_SOURCE_DETAIL")
    return triggers


def run_m9_find_faces_goal(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    roi_xyxy: Optional[List[float]] = None,
    retry_policy: str = "adaptive",
    retry_budget_intervals: int = 12,
    retry_budget_crops: int = 24,
    primary_detector_id: str = "yunet_2023mar",
    fallback_detector_id: str = "scrfd_500m_bn",
    enable_m7_person_guidance: bool = True,
    enable_m4_check: bool = True,
    restoration_mode: str = "conservative",
    enable_gfpgan: bool = False,
    gfpgan_blend: float = 0.80,
    enable_codeformer: bool = False,
    codeformer_fidelity: float = 0.75,
    enable_multiframe_fusion: bool = True,
    watermark_lead_outputs: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute goal-driven Find Faces backend (Pass 1 original-first -> Pass 2 bounded retry, zero biometrics)."""
    from m9_standalone.alignment.face_aligner import align_face_crop_5pt
    from m9_standalone.consistency.analyzer import build_uncertainty_report
    from m9_standalone.core.types import M9AnalysisConfig
    from m9_standalone.core.validation import ensure_bgr_uint8, is_monochrome_or_ir_like
    from m9_standalone.detection.face_detector import detect_faces_in_frame
    from m9_standalone.frame_selection.selector import select_best_face_observations
    from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
    from m9_standalone.quality.assessment import assess_face_source_quality
    from m9_standalone.restoration.helpers import build_comparison_contact_sheet
    from m9_standalone.video.io import iter_decoded_frames, probe_video
    from m9_standalone.video.processor import _assign_spatial_tracks, _resolve_effective_config, _run_restoration_suite_on_observation

    ev = get_evidence(session_id, evidence_id)
    src = Path(source_path_override) if source_path_override else Path(ev["source_path"])
    if not src.is_file():
        raise FileNotFoundError(f"Evidence source file missing: {src}")
    reg_sha = str(ev["sha256"])

    meta = probe_video(src)
    sha_before = meta.sha256
    if not source_path_override and sha_before.lower() != reg_sha.lower():
        raise ValueError("Source SHA-256 mismatch against registered evidence before face search")

    if int(start_frame) < 0 or (meta.frame_count > 0 and int(start_frame) >= meta.frame_count) or (end_frame is not None and int(end_frame) < int(start_frame)):
        raise ValueError(f"Invalid frame range [{start_frame}, {end_frame}] for video with {meta.frame_count} frames")
    sf = max(0, int(start_frame))
    ef = min(max(0, meta.frame_count - 1), int(end_frame)) if end_frame is not None else max(0, meta.frame_count - 1)
    stride = max(1, int(sample_stride))
    roi = _clip_roi(roi_xyxy, meta.width, meta.height)

    out_dir = ARTIFACTS_DIR / f"goal_m9_{uuid.uuid4().hex[:10]}"
    crops_dir = out_dir / "variants"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    t0 = time.perf_counter()
    stage_ms_m9: Dict[str, float] = {
        "model_init_ms": 0.0,
        "pass1_decode_ms": 0.0,
        "pass1_m7_ms": 0.0,
        "pass1_detector_ms": 0.0,
        "pass1_align_quality_ms": 0.0,
        "pass1_m4_ms": 0.0,
        "pass2_decode_ms": 0.0,
        "pass2_detector_ms": 0.0,
        "pass2_align_quality_ms": 0.0,
        "tracking_ms": 0.0,
        "track_multiframe_ms": 0.0,
        "track_restoration_ms": 0.0,
        "track_artifact_write_ms": 0.0,
    }
    empty_m9_frames = 0
    empty_m9_m7_ms = 0.0
    empty_m9_det_ms = 0.0
    empty_m9_m7_calls = 0
    empty_m9_det_calls = 0

    # M7 optional person guidance adapter
    t_init9 = time.perf_counter()
    m7_adapter = None
    m7_tracker = None
    M7DetectionConfig = None
    M7FrameInput = None
    if enable_m7_person_guidance:
        try:
            from m7_standalone.integration import M7DetectionConfig as _M7C, M7FrameInput as _M7I, M7StandaloneAdapter as _M7A
            from m7_standalone.tracking.tracker import MultiObjectTracker as _M7T
            m7_adapter = _M7A()
            m7_tracker = _M7T(tracker_type="bytetrack")
            M7DetectionConfig = _M7C
            M7FrameInput = _M7I
        except Exception:
            m7_adapter = None

    decoded_indices: List[int] = []
    searched_indices: List[int] = []
    retried_indices: List[int] = []
    decode_failures: List[int] = []
    raw_items: List[Dict[str, Any]] = []
    m7_person_boxes_by_frame: Dict[int, List[List[float]]] = {}
    m7_missed_face_frames: set[int] = set()
    detected_face_frames: set[int] = set()
    weak_or_degraded_frames: Dict[int, List[str]] = {}
    m4_motion_events: List[Dict[str, Any]] = []

    total_span = max(1, (ef - sf) + 1)
    prev_small_gray: Optional[np.ndarray] = None
    prev_m4_bgr: Optional[np.ndarray] = None
    scene_cuts: List[int] = []
    detector_calls = 0
    m7_calls = 0

    _emit_job_progress(progress_cb, stage="Pass 1: Searching original frames for faces", pct=2.0, frames_done=0, frames_total=total_span, proc=proc)

    it_m9p1 = iter(iter_decoded_frames(src, meta, start_frame=sf, end_frame=ef))
    stage_ms_m9["model_init_ms"] = (time.perf_counter() - t_init9) * 1000.0
    while True:
        t_dec9 = time.perf_counter()
        try:
            idx, pts_us, raw_arr = next(it_m9p1)
        except StopIteration:
            stage_ms_m9["pass1_decode_ms"] += (time.perf_counter() - t_dec9) * 1000.0
            break
        stage_ms_m9["pass1_decode_ms"] += (time.perf_counter() - t_dec9) * 1000.0
        _check_cancel(cancel_check)
        decoded_indices.append(idx)
        if ((idx - sf) % stride) != 0:
            continue

        bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)
        gray = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
        if prev_small_gray is not None and float(np.mean(np.abs(gray.astype(np.float32) - prev_small_gray.astype(np.float32)))) > 42.0:
            scene_cuts.append(idx)
        prev_small_gray = gray

        searched_indices.append(idx)
        pboxes: List[List[float]] = []
        f9_m7_ms = 0.0
        f9_m7_calls = 0
        if m7_adapter is not None and M7DetectionConfig is not None:
            t_m79 = time.perf_counter()
            try:
                m7_res = m7_adapter.analyze_frame(
                    M7FrameInput(frame=bgr8, frame_index=idx, pts_us=pts_us),
                    M7DetectionConfig(model_id="yolox_nano", runtime="onnxruntime", target_group="people", conf_threshold=0.35),
                )
                m7_calls += 1
                f9_m7_calls += 1
                p_dets = [d for d in m7_res.detections if _box_in_roi(d.bbox_xyxy, roi)]
                if m7_tracker is not None and p_dets:
                    m7_tracker.update(p_dets, bgr8, idx, pts_us, scene_id=len(scene_cuts))
                    pboxes = [
                        list(tr.observations[-1].bbox_xyxy)
                        for tr in getattr(m7_tracker, "_active", [])
                        if tr.observations and tr.observations[-1].frame_index == idx and not tr.observations[-1].is_predicted
                    ]
                else:
                    pboxes = [list(d.bbox_xyxy) for d in p_dets]
                if pboxes:
                    m7_person_boxes_by_frame[idx] = pboxes
            except Exception:
                pass
            f9_m7_ms = (time.perf_counter() - t_m79) * 1000.0
            stage_ms_m9["pass1_m7_ms"] += f9_m7_ms

        t_det9 = time.perf_counter()
        dets = detect_faces_in_frame(
            bgr8,
            frame_index=idx,
            pts_us=pts_us,
            detector_id=primary_detector_id,
            runtime="onnxruntime",
            score_thresh=0.45,
            roi_xyxy=roi,
            enable_m7_person_zoom=bool(pboxes),
            m7_person_boxes=pboxes if pboxes else None,
            prefer_m7_person_rois=False,
        )
        f9_det_ms = (time.perf_counter() - t_det9) * 1000.0
        stage_ms_m9["pass1_detector_ms"] += f9_det_ms
        f9_det_calls = 1 + (len(pboxes) if pboxes else 0)
        detector_calls += f9_det_calls

        if not pboxes and not dets:
            empty_m9_frames += 1
            empty_m9_m7_ms += f9_m7_ms
            empty_m9_det_ms += f9_det_ms
            empty_m9_m7_calls += f9_m7_calls
            empty_m9_det_calls += f9_det_calls

        if pboxes and not dets:
            m7_missed_face_frames.add(idx)
            weak_or_degraded_frames.setdefault(idx, []).append("M7_PERSON_NO_FACE")

        t_aq9 = time.perf_counter()
        mono_ir = is_monochrome_or_ir_like(bgr8)
        f_thumb = cv2.resize(gray, (64, 36)).astype(np.float32) / 255.0
        for det in dets:
            raw_crop, aligned_img, valid_mask, geom = align_face_crop_5pt(
                bgr8, det.bbox_xyxy, det.landmarks, aligned_size=512, margin_ratio=0.25, enable_alignment=True,
            )
            if raw_crop.size == 0:
                continue
            detected_face_frames.add(idx)
            qual = assess_face_source_quality(raw_crop, landmarks=det.landmarks, validity_coverage=geom.validity_coverage)
            trigs = _m9_face_triggers(qual, det.raw_score)
            if trigs:
                weak_or_degraded_frames.setdefault(idx, []).extend(trigs)
            raw_items.append({
                "frame_index": idx, "pts_us": pts_us, "frame_thumb_gray": f_thumb,
                "is_monochrome_ir": mono_ir, "detection": det,
                "raw_crop": raw_crop, "aligned_img": aligned_img,
                "validity_mask": valid_mask, "geometry": geom, "quality": qual,
            })
        stage_ms_m9["pass1_align_quality_ms"] += (time.perf_counter() - t_aq9) * 1000.0

        if enable_m4_check and (idx % max(10, stride * 10)) == 0 and len(m4_motion_events) < 6:
            t_m49 = time.perf_counter()
            if prev_m4_bgr is not None:
                m4_motion_events.append({"frame_index": idx, **_check_m4_motion_reliability(prev_m4_bgr, bgr8)})
            prev_m4_bgr = bgr8
            stage_ms_m9["pass1_m4_ms"] += (time.perf_counter() - t_m49) * 1000.0

        if progress_cb and (len(searched_indices) % max(1, min(15, total_span // 12)) == 0 or idx == ef):
            done = (idx - sf) + 1
            _emit_job_progress(
                progress_cb,
                stage=f"Pass 1: Original face scan frame {idx}/{ef}",
                pct=2.0 + 52.0 * (done / total_span),
                frames_done=done,
                frames_total=total_span,
                proc=proc,
            )

    # Identify track gap frames
    sorted_ff = sorted(detected_face_frames)
    gap_frames: set[int] = set()
    for a, b in zip(sorted_ff, sorted_ff[1:]):
        if 1 < (b - a) <= 3:
            for gf in range(a + 1, b):
                if gf not in detected_face_frames and sf <= gf <= ef:
                    gap_frames.add(gf)
                    weak_or_degraded_frames.setdefault(gf, []).append("FACE_TRACK_GAP_DROPOUT")

    # --- PASS 2: Bounded Retry with stronger small-face detector (SCRFD) + M7 person zoom ---
    retry_log: List[Dict[str, Any]] = []
    budget_exhausted: List[str] = []
    pass2_decodes_m9 = 0
    if retry_policy.lower() == "adaptive" and retry_budget_intervals > 0 and retry_budget_crops > 0:
        prio_items: List[Tuple[int, int, List[str]]] = []
        for fi, rs in weak_or_degraded_frames.items():
            uniq = sorted(set(rs))
            prio = 0 if ("M7_PERSON_NO_FACE" in uniq or "FACE_TRACK_GAP_DROPOUT" in uniq) else 1
            prio_items.append((prio, fi, uniq))
        prio_items.sort(key=lambda x: (x[0], x[1]))

        max_rf = min(len(prio_items), retry_budget_intervals * 2)
        if len(prio_items) > max_rf:
            budget_exhausted.append(f"RETRY_INTERVAL_BUDGET_REACHED ({max_rf}/{len(prio_items)})")
        chosen_map = {fi: rs for _, fi, rs in prio_items[:max_rf]}

        if chosen_map and fallback_detector_id:
            _emit_job_progress(progress_cb, stage=f"Pass 2: Retrying {len(chosen_map)} intervals with {fallback_detector_id}", pct=58.0, frames_done=total_span, frames_total=total_span, proc=proc)
            min_rf, max_rf_idx = min(chosen_map.keys()), max(chosen_map.keys())
            it_m9p2 = iter(iter_decoded_frames(src, meta, start_frame=min_rf, end_frame=max_rf_idx))
            while True:
                t_dec92 = time.perf_counter()
                try:
                    ridx, rpts_us, rarr = next(it_m9p2)
                except StopIteration:
                    stage_ms_m9["pass2_decode_ms"] += (time.perf_counter() - t_dec92) * 1000.0
                    break
                stage_ms_m9["pass2_decode_ms"] += (time.perf_counter() - t_dec92) * 1000.0
                pass2_decodes_m9 += 1
                _check_cancel(cancel_check)
                if ridx not in chosen_map:
                    continue
                if len(retried_indices) >= retry_budget_crops:
                    budget_exhausted.append(f"RETRY_CROP_BUDGET_REACHED ({retry_budget_crops})")
                    break
                retried_indices.append(ridx)
                bgr8, _ = ensure_bgr_uint8(rarr, bit_depth=meta.bit_depth)
                gray = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
                mono_ir = is_monochrome_or_ir_like(bgr8)
                f_thumb = cv2.resize(gray, (64, 36)).astype(np.float32) / 255.0
                pboxes = m7_person_boxes_by_frame.get(ridx)

                t_det92 = time.perf_counter()
                fdets = detect_faces_in_frame(
                    bgr8,
                    frame_index=ridx,
                    pts_us=rpts_us,
                    detector_id=fallback_detector_id,
                    runtime="onnxruntime",
                    score_thresh=0.40,
                    roi_xyxy=roi,
                    enable_m7_person_zoom=bool(pboxes),
                    m7_person_boxes=pboxes,
                    prefer_m7_person_rois=False,
                )
                stage_ms_m9["pass2_detector_ms"] += (time.perf_counter() - t_det92) * 1000.0
                detector_calls += 1 + (len(pboxes) if pboxes else 0)
                recovered = 0
                t_aq92 = time.perf_counter()
                for fd in fdets:
                    rc, al, vm, gm = align_face_crop_5pt(bgr8, fd.bbox_xyxy, fd.landmarks, aligned_size=512, margin_ratio=0.25, enable_alignment=True)
                    if rc.size == 0:
                        continue
                    fq = assess_face_source_quality(rc, landmarks=fd.landmarks, validity_coverage=gm.validity_coverage)
                    raw_items.append({
                        "frame_index": ridx, "pts_us": rpts_us, "frame_thumb_gray": f_thumb,
                        "is_monochrome_ir": mono_ir, "detection": fd,
                        "raw_crop": rc, "aligned_img": al, "validity_mask": vm, "geometry": gm, "quality": fq,
                    })
                    recovered += 1
                stage_ms_m9["pass2_align_quality_ms"] += (time.perf_counter() - t_aq92) * 1000.0
                retry_log.append({
                    "frame_index": ridx, "pts_us": rpts_us,
                    "triggers": chosen_map[ridx], "action": f"fallback_detector:{fallback_detector_id}",
                    "model": fallback_detector_id, "settings": {"score_thresh": 0.40, "runtime": "onnxruntime", "m7_person_rois": len(pboxes or [])},
                    "outcome": "accepted" if recovered > 0 else "rejected",
                    "detections_recovered": recovered,
                })

    # Track assignment + selective conservative / multi-frame / optional lead restoration
    _emit_job_progress(progress_cb, stage="Tracking, quality selection & restoration", pct=75.0, frames_done=total_span, frames_total=total_span, proc=proc)
    t_trk9 = time.perf_counter()
    _assign_spatial_tracks(raw_items, max_missed_frames=max(12, 3 * stride))
    tracks: Dict[str, List[Dict[str, Any]]] = {}
    for it in raw_items:
        tracks.setdefault(it["local_face_track_id"], []).append(it)
    stage_ms_m9["tracking_ms"] = (time.perf_counter() - t_trk9) * 1000.0

    base_cfg = _resolve_effective_config(M9AnalysisConfig(
        restoration_mode=restoration_mode,
        detector_id=primary_detector_id,
        enable_gfpgan=enable_gfpgan,
        gfpgan_blend=gfpgan_blend,
        enable_codeformer=enable_codeformer,
        codeformer_fidelity=codeformer_fidelity,
        enable_multiframe_fusion=enable_multiframe_fusion,
        watermark_lead_exports=watermark_lead_outputs,
        sample_stride=stride,
        roi_box_xyxy=roi,
    ))

    m9_fin = _finalize_m9_face_tracks(
        f_tracks=tracks,
        base_cfg=base_cfg,
        scene_cuts=scene_cuts,
        m9_mf=enable_multiframe_fusion,
        crops_dir=crops_dir,
        m4_motion_events=m4_motion_events,
        sha_before=sha_before,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
        total_span=total_span,
        proc=proc,
    )
    track_results = m9_fin["track_results"]
    rejected_fp_tracks = m9_fin["rejected_false_positive_tracks"]
    artifacts = m9_fin["artifacts"]
    stage_ms_m9["track_multiframe_ms"] = float(m9_fin["stage_timings"]["track_multiframe_ms"])
    stage_ms_m9["track_restoration_ms"] = float(m9_fin["stage_timings"]["track_restoration_ms"])
    stage_ms_m9["track_artifact_write_ms"] = float(m9_fin["stage_timings"]["track_artifact_write_ms"])

    sha_after = sha256_file(src)
    if sha_after.lower() != sha_before.lower():
        raise ValueError("Source SHA-256 changed during face processing")

    coverage = _build_coverage_summary(
        sf=sf, ef=ef, sample_stride=stride,
        decoded_indices=decoded_indices, searched_indices=searched_indices,
        retried_indices=retried_indices, decode_failures=decode_failures,
    )

    usable_cnt = sum(1 for t in track_results if t["typed_outcome"] == "DETECTED_USABLE_FACE")
    insuff_cnt = sum(1 for t in track_results if t["typed_outcome"] == "INSUFFICIENT_SOURCE_DETAIL")
    uncertain_cnt = sum(1 for t in track_results if t["typed_outcome"] == "UNCERTAIN_FACE_CANDIDATE")
    if not track_results:
        goal_outcome = "NO_CANDIDATE_FOUND"
    elif usable_cnt > 0:
        goal_outcome = "DETECTED_USABLE_FACES"
    else:
        goal_outcome = "INSUFFICIENT_SOURCE_DETAIL"

    has_lead = any(v.get("tier") == "lead" for t in track_results for v in t["saved_variants"].values())
    json_p = out_dir / "faces_goal_results.json"
    summary_payload: Dict[str, Any] = {
        "goal": "find_faces",
        "module": "M9",
        "biometric_identity_enabled": False,
        "goal_outcome": goal_outcome,
        "effective_tier": "lead" if has_lead else "evidentiary",
        "effective_determinism": "D2" if has_lead else "D1",
        "source_integrity": {
            "source_path": str(src),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": sha_before.lower() == sha_after.lower(),
            "width": meta.width,
            "height": meta.height,
            "codec": meta.codec,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
        },
        "coverage": coverage,
        "retry_policy": {
            "mode": retry_policy,
            "retry_budget_intervals": retry_budget_intervals,
            "retry_budget_crops": retry_budget_crops,
            "budget_exhausted_reasons": budget_exhausted,
            "retries_executed": retry_log,
        },
        "m4_motion_checks": m4_motion_events,
        "summary": {
            "total_face_tracks": len(track_results),
            "usable_face_tracks": usable_cnt,
            "insufficient_detail_tracks": insuff_cnt,
            "uncertain_face_tracks": uncertain_cnt,
            "false_positive_tracks_withheld": len(rejected_fp_tracks),
            "m7_person_frames_missed_by_pass1": len(m7_missed_face_frames),
            "detector_inference_calls": detector_calls,
            "m7_guidance_calls": m7_calls,
            "peak_rss_mb": _process_peak_mb(proc),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
        "stage1_telemetry": {
            "stage_timings_ms": {k: round(float(v), 2) for k, v in stage_ms_m9.items()},
            "empty_interval_stats": {
                "frames_decoded": len(decoded_indices),
                "frames_searched": len(searched_indices),
                "frames_zero_people_zero_faces": empty_m9_frames,
                "frames_with_person_zero_faces": len(m7_missed_face_frames),
                "frames_with_faces": len(detected_face_frames),
                "empty_frame_m7_ms": round(empty_m9_m7_ms, 2),
                "empty_frame_detector_ms": round(empty_m9_det_ms, 2),
                "empty_frame_m7_calls": empty_m9_m7_calls,
                "empty_frame_detector_calls": empty_m9_det_calls,
                "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            "decoder_counters": {
                "probe_decodes": int(meta.frame_count),
                "first_pass_decodes": len(decoded_indices),
                "retry_decodes": int(pass2_decodes_m9),
                "retry_cache_hits": 0,
                "total_source_frame_decodes": int(meta.frame_count) + len(decoded_indices) + int(pass2_decodes_m9),
            },
        },
        "observations": track_results,
        "rejected_false_positive_tracks": rejected_fp_tracks[:30],
    }
    json_p.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    artifacts.append({
        "role": "M9_GOAL_JSON",
        "path": str(json_p),
        "url": _safe_url_under_artifacts(json_p),
        "sha256": sha256_file(json_p),
        "size_bytes": json_p.stat().st_size,
    })

    csv_p = out_dir / "faces_goal_results.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as cf:
        cw = csv.writer(cf)
        cw.writerow(["track_id", "typed_outcome", "detector_id", "best_frame", "best_pts_us", "bbox", "quality_verdict", "multiframe_applied"])
        for t in track_results:
            cw.writerow([
                t["local_face_track_id"], t["typed_outcome"], t["detector_id"],
                t["best_source_frame_index"], t.get("best_source_pts_us"),
                t["best_bbox_xyxy"], t["quality_indicators"]["usability_verdict"],
                t["multiframe_fusion"]["applied"],
            ])
    artifacts.append({
        "role": "M9_GOAL_CSV",
        "path": str(csv_p),
        "url": _safe_url_under_artifacts(csv_p),
        "sha256": sha256_file(csv_p),
        "size_bytes": csv_p.stat().st_size,
    })

    summary_payload["artifacts"] = artifacts
    summary_payload["frames_processed"] = len(decoded_indices)
    summary_payload["frames_total"] = total_span
    return summary_payload


# ---------------------------------------------------------------------------
# Stage 2 Combined Goal: M8 Find Plates + M9 Find Faces (Shared Decode & M7)
# ---------------------------------------------------------------------------

_VEHICLE_CLASS_NAMES = frozenset({"bicycle", "car", "motorcycle", "bus", "train", "truck"})


class _BoundedFrameCache:
    """Bounded priority-aware lossless LRU cache for Pass-2 retry candidate frames."""

    def __init__(self, max_frames: int = 24, max_bytes: int = 96 * 1024 * 1024) -> None:
        from collections import OrderedDict
        self._store: OrderedDict[int, Tuple[Optional[int], np.ndarray, int]] = OrderedDict()
        self._bytes = 0
        self.max_frames = max(1, int(max_frames))
        self.max_bytes = max(1024 * 1024, int(max_bytes))

    def put(self, frame_index: int, pts_us: Optional[int], bgr8: np.ndarray, *, priority: int = 2) -> None:
        nbytes = int(bgr8.nbytes)
        if nbytes > self.max_bytes // 2:
            return
        fi = int(frame_index)
        if fi in self._store:
            _, old_arr, old_prio = self._store.pop(fi)
            self._bytes -= int(old_arr.nbytes)
            priority = min(int(priority), int(old_prio))
        # Evict lowest-priority (highest priority number) entries first when cache is full
        while len(self._store) >= self.max_frames or (self._bytes + nbytes) > self.max_bytes:
            if not self._store:
                break
            worst_k = max(self._store.keys(), key=lambda k: self._store[k][2])
            if self._store[worst_k][2] <= int(priority) and len(self._store) >= self.max_frames and (self._bytes + nbytes) <= self.max_bytes:
                worst_k = next(iter(self._store))
            _, ev_arr, _ = self._store.pop(worst_k)
            self._bytes -= int(ev_arr.nbytes)
        self._store[fi] = (pts_us, bgr8.copy(), int(priority))
        self._bytes += nbytes

    def get(self, frame_index: int) -> Optional[Tuple[Optional[int], np.ndarray]]:
        item = self._store.get(int(frame_index))
        if item is not None:
            self._store.move_to_end(int(frame_index))
            return item[0], item[1]
        return None


def _probe_stream_header_metadata(src: Path) -> Tuple[Any, int]:
    """Probe stream container metadata & SHA-256 with ZERO decoded video frames."""
    from fractions import Fraction
    import av
    from m8_standalone.video.io import VideoMetadata

    sha = sha256_file(src)
    sz = src.stat().st_size
    with av.open(str(src), mode="r") as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        if not vstreams:
            raise ValueError(f"No video stream in {src}")
        vs = vstreams[0]
        astreams = [s for s in container.streams if s.type == "audio"]
        tb = vs.time_base or Fraction(1, 1000)
        rate = float(vs.average_rate or vs.base_rate or 25.0)
        pf = str(vs.pix_fmt or "yuv420p")
        bdepth = 16 if ("16" in pf) else (12 if "12" in pf else (10 if "10" in pf else 8))
        cspace = "GRAY" if pf.startswith("gray") else "BGR"
        hdr_frames = int(vs.frames or 0)
        dur = (float(vs.duration * tb)) if (vs.duration is not None and vs.duration > 0) else (hdr_frames / max(1.0, rate) if hdr_frames > 0 else 0.0)
        meta = VideoMetadata(
            filename=src.name,
            sha256=sha,
            file_size_bytes=sz,
            container=src.suffix.lstrip(".").lower() or "mp4",
            codec=str(vs.codec_context.name),
            pix_fmt=pf,
            bit_depth=bdepth,
            color_space=cspace,
            width=int(vs.width),
            height=int(vs.height),
            fps=round(rate, 4),
            frame_count=hdr_frames,
            duration_sec=round(dur, 4),
            has_audio=len(astreams) > 0,
            is_vfr_candidate=False,
            time_base_num=int(tb.numerator),
            time_base_den=int(tb.denominator),
        )
        return meta, hdr_frames


def _revisit_source_frames(
    src: Path,
    meta: Any,
    target_indices: Sequence[int],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[int, Tuple[Optional[int], np.ndarray]], int]:
    """Decode only missing sparse source frames across [min..max] once, counting actual decoded frames."""
    from fractions import Fraction
    import av
    from m8_standalone.core.validation import ensure_bgr_uint8
    from m8_standalone.video.io import _av_to_native, _pts_to_us

    want = sorted(set(int(x) for x in target_indices))
    if not want:
        return {}, 0
    want_set = set(want)
    max_t = want[-1]
    tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))
    out: Dict[int, Tuple[Optional[int], np.ndarray]] = {}
    decoded_cnt = 0
    with av.open(str(src), mode="r") as container:
        for idx, fr in enumerate(container.decode(video=0)):
            decoded_cnt += 1
            _check_cancel(cancel_check)
            if idx in want_set:
                raw_arr = _av_to_native(fr, meta)
                bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)
                out[idx] = (_pts_to_us(fr.pts, tb), bgr8)
            if idx >= max_t:
                break
    return out, decoded_cnt


def _revisit_source_frames_sparse(
    src: Path,
    meta: Any,
    target_indices: Sequence[int],
    *,
    pass1_frame_pts_us: Dict[int, Optional[int]],
    pass1_keyframes: Sequence[Tuple[int, Optional[int], Optional[int]]],
    cluster_gap_frames: int = 32,
    seek_worth_skip_frames: int = 36,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[int, Tuple[Optional[int], np.ndarray]], Dict[str, Any]]:
    """Fetch sparse target frames via verified keyframe seeks + GOP clustering, falling back to sequential decode if PTS mapping cannot be proven."""
    from fractions import Fraction
    import av
    from m8_standalone.core.validation import ensure_bgr_uint8
    from m8_standalone.video.io import _av_to_native, _pts_to_us

    want = sorted(set(int(x) for x in target_indices))
    stats: Dict[str, Any] = {
        "mode": "sparse_keyframe_seek",
        "requested_frames": len(want),
        "seek_clusters": 0,
        "seek_attempts": 0,
        "seek_frames_decoded": 0,
        "fallback_used": False,
        "fallback_reasons": [],
        "fallback_frames_decoded": 0,
        "verified_pts_matches": 0,
        "total_decodes": 0,
    }
    if not want:
        return {}, stats

    # Build strict bijection pts_us -> frame_index from Pass 1; require unique monotonic PTS
    valid_pts_pairs = [(fi, pass1_frame_pts_us.get(fi)) for fi in sorted(pass1_frame_pts_us.keys())]
    pts_vals = [pu for _, pu in valid_pts_pairs if pu is not None]
    is_unique_mono = (
        len(valid_pts_pairs) > 0
        and len(pts_vals) == len(valid_pts_pairs)
        and len(set(pts_vals)) == len(pts_vals)
        and all(b > a for a, b in zip(pts_vals, pts_vals[1:]))
    )
    if not is_unique_mono:
        stats["fallback_used"] = True
        stats["fallback_reasons"].append("NON_UNIQUE_OR_MISSING_PTS")
        fb_out, fb_cnt = _revisit_source_frames(src, meta, want, cancel_check=cancel_check)
        stats["fallback_frames_decoded"] = fb_cnt
        stats["total_decodes"] = fb_cnt
        stats["verified_pts_matches"] = sum(1 for k, (pu, _) in fb_out.items() if pass1_frame_pts_us.get(k) == pu)
        return fb_out, stats

    pts_to_idx: Dict[int, int] = {int(pu): int(fi) for fi, pu in valid_pts_pairs if pu is not None}
    kfs = [(int(ki), kpts, kpu) for ki, kpts, kpu in pass1_keyframes if kpts is not None]
    if not kfs:
        stats["fallback_used"] = True
        stats["fallback_reasons"].append("MISSING_KEYFRAME_INDEX")
        fb_out, fb_cnt = _revisit_source_frames(src, meta, want, cancel_check=cancel_check)
        stats["fallback_frames_decoded"] = fb_cnt
        stats["total_decodes"] = fb_cnt
        stats["verified_pts_matches"] = sum(1 for k, (pu, _) in fb_out.items() if pass1_frame_pts_us.get(k) == pu)
        return fb_out, stats

    # Group nearby target indices into single GOP decode clusters
    clusters: List[List[int]] = []
    for idx in want:
        if not clusters or (idx - clusters[-1][-1]) > int(cluster_gap_frames):
            clusters.append([idx])
        else:
            clusters[-1].append(idx)
    stats["seek_clusters"] = len(clusters)

    tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))
    out: Dict[int, Tuple[Optional[int], np.ndarray]] = {}
    fallback_reasons: set[str] = set()
    decode_cnt = 0
    seek_attempts = 0

    def _find_kf_pos(target_idx: int) -> int:
        pos = 0
        for j, (ki, _, _) in enumerate(kfs):
            if ki <= target_idx:
                pos = j
            else:
                break
        return pos

    try:
        with av.open(str(src), mode="r") as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                raise ValueError(f"No video stream in {src}")
            vs = vstreams[0]
            cur_pos_idx = 0
            dec_iter = container.decode(video=0)

            for cl in clusters:
                _check_cancel(cancel_check)
                c_start, c_end = cl[0], cl[-1]
                cl_set = set(cl)

                # If current sequential decoder cursor is just behind c_start, continue forward without seeking
                need_seek = (cur_pos_idx < 0) or (cur_pos_idx > c_start) or ((c_start - cur_pos_idx) > int(seek_worth_skip_frames))
                kf_pos = _find_kf_pos(c_start)
                kf_idx, kf_raw_pts, _ = kfs[kf_pos]

                if need_seek and kf_idx > cur_pos_idx:
                    seek_ok = False
                    for back_try in (0, 1):
                        use_pos = max(0, kf_pos - back_try)
                        u_idx, u_raw_pts, _ = kfs[use_pos]
                        if u_raw_pts is None:
                            continue
                        seek_attempts += 1
                        if u_idx == 0:
                            container.seek(0)
                        else:
                            container.seek(int(u_raw_pts), stream=vs, backward=True, any_frame=False)
                        dec_iter = container.decode(video=0)
                        # Peek first frame to confirm exact PTS mapping landed <= c_start
                        try:
                            first_fr = next(dec_iter)
                        except StopIteration:
                            fallback_reasons.add(f"SEEK_EOF_AT_F{c_start}")
                            break
                        decode_cnt += 1
                        f_pu = _pts_to_us(first_fr.pts, tb)
                        f_idx = pts_to_idx.get(f_pu) if f_pu is not None else None
                        if f_idx is None:
                            fallback_reasons.add(f"SEEK_UNMAPPED_PTS_AT_F{c_start}")
                            continue
                        if f_idx > c_start:
                            fallback_reasons.add(f"SEEK_OVERSHOOT_F{f_idx}_GT_F{c_start}")
                            continue
                        cur_pos_idx = f_idx + 1
                        if f_idx in cl_set and pass1_frame_pts_us.get(f_idx) == f_pu:
                            raw_arr = _av_to_native(first_fr, meta)
                            bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)
                            out[f_idx] = (f_pu, bgr8)
                            stats["verified_pts_matches"] += 1
                        seek_ok = True
                        break
                    if not seek_ok:
                        continue

                # Decode forward cleanly until cluster end c_end
                while cur_pos_idx <= c_end:
                    _check_cancel(cancel_check)
                    if all(x in out for x in cl):
                        break
                    try:
                        fr = next(dec_iter)
                    except StopIteration:
                        break
                    decode_cnt += 1
                    d_pu = _pts_to_us(fr.pts, tb)
                    d_idx = pts_to_idx.get(d_pu) if d_pu is not None else None
                    if d_idx is None:
                        fallback_reasons.add(f"DECODE_UNMAPPED_PTS_AFTER_SEEK_F{c_start}")
                        break
                    cur_pos_idx = d_idx + 1
                    if d_idx in cl_set:
                        if pass1_frame_pts_us.get(d_idx) != d_pu:
                            fallback_reasons.add(f"PTS_MISMATCH_F{d_idx}")
                            break
                        raw_arr = _av_to_native(fr, meta)
                        bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)
                        out[d_idx] = (d_pu, bgr8)
                        stats["verified_pts_matches"] += 1
                    if d_idx >= c_end:
                        break
    except Exception as exc:
        if _is_cancel_exc(exc, cancel_check):
            raise
        fallback_reasons.add(f"SPARSE_SEEK_EXCEPTION:{type(exc).__name__}")

    stats["seek_attempts"] = seek_attempts
    stats["seek_frames_decoded"] = decode_cnt

    # Verified sequential fallback for any missed or unverified indices
    missing_after_seek = [idx for idx in want if idx not in out]
    if missing_after_seek:
        if not fallback_reasons:
            fallback_reasons.add("INCOMPLETE_CLUSTER_COVERAGE")
        stats["fallback_used"] = True
        fb_out, fb_cnt = _revisit_source_frames(src, meta, missing_after_seek, cancel_check=cancel_check)
        out.update(fb_out)
        stats["fallback_frames_decoded"] = fb_cnt
        stats["verified_pts_matches"] += sum(1 for k, (pu, _) in fb_out.items() if pass1_frame_pts_us.get(k) == pu)

    stats["fallback_reasons"] = sorted(fallback_reasons)
    stats["total_decodes"] = decode_cnt + int(stats["fallback_frames_decoded"])
    return out, stats


def _is_cancel_exc(exc: Exception, cancel_check: Optional[Callable[[], bool]]) -> bool:
    return (cancel_check is not None and cancel_check()) or ("cancel" in str(exc).lower())


def run_m8_m9_find_faces_and_plates_goal(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    roi_xyxy: Optional[List[float]] = None,
    m8_settings: Optional[Dict[str, Any]] = None,
    m9_settings: Optional[Dict[str, Any]] = None,
    adaptive_quiet_schedule: bool = True,
    pass2_sparse_seek: bool = True,
    ocr_early_stop: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Execute combined Find Faces + Find Plates goal sharing first-pass decode & compatible M7 inference."""
    from collections import deque
    from fractions import Fraction
    import av
    from m7_standalone.integration import M7DetectionConfig, M7FrameInput, M7StandaloneAdapter
    from m7_standalone.tracking.tracker import MultiObjectTracker
    from m8_standalone.core.types import M8AnalysisConfig
    from m8_standalone.core.validation import bbox_iou_xyxy, ensure_bgr_uint8, safe_crop_xyxy
    from m8_standalone.detection.detector import M8PlateDetector
    from m8_standalone.frame_selection.quality import assess_plate_crop_quality
    from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify
    from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
    from m8_standalone.tracking.plate_tracker import ShortWindowPlateTracker
    from m8_standalone.video.io import _av_to_native, _pts_to_us
    from m9_standalone.alignment.face_aligner import align_face_crop_5pt
    from m9_standalone.consistency.analyzer import build_uncertainty_report
    from m9_standalone.core.validation import is_monochrome_or_ir_like
    from m9_standalone.detection.face_detector import detect_faces_in_frame
    from m9_standalone.frame_selection.selector import select_best_face_observations
    from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
    from m9_standalone.quality.assessment import assess_face_source_quality
    from m9_standalone.restoration.helpers import build_comparison_contact_sheet
    from m9_standalone.core.types import M9AnalysisConfig
    from m9_standalone.video.processor import _assign_spatial_tracks, _resolve_effective_config, _run_restoration_suite_on_observation

    ev = get_evidence(session_id, evidence_id)
    src = Path(source_path_override) if source_path_override else Path(ev["source_path"])
    if not src.is_file():
        raise FileNotFoundError(f"Evidence source file missing: {src}")
    reg_sha = str(ev["sha256"])

    t0 = time.perf_counter()
    proc = psutil.Process()
    t_probe0 = time.perf_counter()
    meta, hdr_frame_count = _probe_stream_header_metadata(src)
    probe_header_ms = (time.perf_counter() - t_probe0) * 1000.0
    sha_before = meta.sha256
    if not source_path_override and sha_before.lower() != reg_sha.lower():
        raise ValueError("Source SHA-256 mismatch against registered evidence before combined search")

    m8_cfg = dict(m8_settings or {})
    m9_cfg = dict(m9_settings or {})

    # Resolve branch-specific scopes with top-level fallbacks
    m8_sf = max(0, int(m8_cfg.get("start_frame") if m8_cfg.get("start_frame") is not None else start_frame))
    m8_ef_raw = m8_cfg.get("end_frame") if m8_cfg.get("end_frame") is not None else end_frame
    m8_ef = int(m8_ef_raw) if m8_ef_raw is not None else None
    m8_stride = max(1, int(m8_cfg.get("sample_stride") or sample_stride or 1))
    m8_roi = _clip_roi(m8_cfg.get("roi_xyxy") if m8_cfg.get("roi_xyxy") is not None else roi_xyxy, meta.width, meta.height)

    m9_sf = max(0, int(m9_cfg.get("start_frame") if m9_cfg.get("start_frame") is not None else start_frame))
    m9_ef_raw = m9_cfg.get("end_frame") if m9_cfg.get("end_frame") is not None else end_frame
    m9_ef = int(m9_ef_raw) if m9_ef_raw is not None else None
    m9_stride = max(1, int(m9_cfg.get("sample_stride") or sample_stride or 1))
    m9_roi = _clip_roi(m9_cfg.get("roi_xyxy") if m9_cfg.get("roi_xyxy") is not None else roi_xyxy, meta.width, meta.height)

    for lbl, b_sf, b_ef in [("M8", m8_sf, m8_ef), ("M9", m9_sf, m9_ef)]:
        if b_sf < 0 or (b_ef is not None and b_ef < b_sf):
            raise ValueError(f"Invalid {lbl} frame range [{b_sf}, {b_ef}]")
        if hdr_frame_count > 0 and b_sf >= hdr_frame_count:
            raise ValueError(f"Invalid {lbl} start_frame {b_sf} for video with {hdr_frame_count} frames")

    if hdr_frame_count > 0:
        m8_ef = min(hdr_frame_count - 1, m8_ef) if m8_ef is not None else (hdr_frame_count - 1)
        m9_ef = min(hdr_frame_count - 1, m9_ef) if m9_ef is not None else (hdr_frame_count - 1)

    common_sf = min(m8_sf, m9_sf)
    common_ef = max(m8_ef, m9_ef) if (m8_ef is not None and m9_ef is not None) else None
    est_total = max(1, ((common_ef - common_sf) + 1) if common_ef is not None else max(1, hdr_frame_count - common_sf))

    out_dir = ARTIFACTS_DIR / f"goal_m8_m9_{uuid.uuid4().hex[:10]}"
    m8_crops_dir = out_dir / "m8_crops"
    m9_crops_dir = out_dir / "m9_variants"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Effective M8 parameters
    m8_retry_policy = str(m8_cfg.get("retry_policy") or "adaptive")
    m8_retry_intervals = int(m8_cfg.get("retry_budget_intervals") if m8_cfg.get("retry_budget_intervals") is not None else 12)
    m8_retry_crops = int(m8_cfg.get("retry_budget_crops") if m8_cfg.get("retry_budget_crops") is not None else 36)
    m8_retry_ocr = int(m8_cfg.get("retry_budget_ocr_calls") if m8_cfg.get("retry_budget_ocr_calls") is not None else 96)
    m8_primary_det = _resolve_m8_plate_detector_id(str(m8_cfg.get("primary_detector_id") or "yolov9_t384_plate"), "yolov9_t384_plate")
    m8_strong_det = _resolve_m8_plate_detector_id(str(m8_cfg.get("strong_detector_id") or "yolov9_s608_plate"), m8_primary_det)
    m8_primary_ocr = str(m8_cfg.get("primary_ocr_engine") or "ppocr_v4_rec")
    m8_secondary_ocr = str(m8_cfg.get("secondary_ocr_engine") or "parseq_base")
    m8_use_2nd_ocr = bool(m8_cfg.get("use_conditional_second_ocr", True))
    m8_dbl_split = bool(m8_cfg.get("enable_double_line_split", True))
    m8_fmt_list = list(m8_cfg.get("allowed_indian_formats") or ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"])
    m8_ai_lead = bool(m8_cfg.get("allow_ai_lead_crop", False))
    m8_m4 = bool(m8_cfg.get("enable_m4_check", True))
    m8_m7 = bool(m8_cfg.get("enable_m7_guidance", True))

    # Effective M9 parameters
    m9_retry_policy = str(m9_cfg.get("retry_policy") or "adaptive")
    m9_retry_intervals = int(m9_cfg.get("retry_budget_intervals") if m9_cfg.get("retry_budget_intervals") is not None else 12)
    m9_retry_crops = int(m9_cfg.get("retry_budget_crops") if m9_cfg.get("retry_budget_crops") is not None else 24)
    m9_primary_det = str(m9_cfg.get("primary_detector_id") or "yunet_2023mar")
    m9_fallback_det: Optional[str] = m9_cfg.get("fallback_detector_id") if "fallback_detector_id" in m9_cfg else "scrfd_500m_bn"
    m9_m7 = bool(m9_cfg.get("enable_m7_person_guidance", True))
    m9_m4 = bool(m9_cfg.get("enable_m4_check", True))
    m9_rest_mode = str(m9_cfg.get("restoration_mode") or "conservative")
    m9_gfpgan = bool(m9_cfg.get("enable_gfpgan", False))
    m9_gfpgan_blend = float(m9_cfg.get("gfpgan_blend") if m9_cfg.get("gfpgan_blend") is not None else 0.80)
    m9_codeformer = bool(m9_cfg.get("enable_codeformer", False))
    m9_cf_fid = float(m9_cfg.get("codeformer_fidelity") if m9_cfg.get("codeformer_fidelity") is not None else 0.75)
    m9_mf = bool(m9_cfg.get("enable_multiframe_fusion", True))
    m9_wm = bool(m9_cfg.get("watermark_lead_outputs", True))

    # Lazy branch initialization (isolated faults: a branch load/runtime error cannot kill the sibling)
    m8_failed: Optional[str] = None
    m9_failed: Optional[str] = None

    t_init0 = time.perf_counter()
    plate_detector = None
    ocr_suite = None
    m7_adapter = None
    try:
        plate_detector = M8PlateDetector()
        ocr_suite = M8OcrEngineSuite(plate_detector.mgr)
        if m8_m7:
            m7_adapter = plate_detector._get_m7_adapter()
    except Exception as exc:
        if _is_cancel_exc(exc, cancel_check):
            raise
        m8_failed = f"M8 initialization error: {exc}"

    if m7_adapter is None and m9_m7:
        try:
            m7_adapter = M7StandaloneAdapter()
        except Exception:
            m7_adapter = None

    m7_veh_tracker = MultiObjectTracker(tracker_type="bytetrack")
    m7_person_tracker = MultiObjectTracker(tracker_type="bytetrack")
    model_init_ms = (time.perf_counter() - t_init0) * 1000.0

    # Branch state accumulators
    m8_decoded: List[int] = []
    m8_searched: List[int] = []
    m8_retried: List[int] = []
    m8_raw_items: List[Dict[str, Any]] = []
    m8_tiny_rejected: List[Dict[str, Any]] = []
    m8_veh_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    m8_weak: Dict[int, List[str]] = {}
    m8_missed_frames: set[int] = set()
    m8_det_frames: set[int] = set()
    m8_ambig_overlap = 0
    m8_det_calls = 0
    m8_m7_routed = 0
    m8_m4_events: List[Dict[str, Any]] = []
    m8_empty_frames = 0
    m8_empty_m7_ms = 0.0
    m8_empty_det_ms = 0.0
    m8_pass1_det_ms = 0.0
    m8_pass1_cq_ms = 0.0

    m9_decoded: List[int] = []
    m9_searched: List[int] = []
    m9_retried: List[int] = []
    m9_raw_items: List[Dict[str, Any]] = []
    m9_pboxes_by_frame: Dict[int, List[List[float]]] = {}
    m9_weak: Dict[int, List[str]] = {}
    m9_missed_frames: set[int] = set()
    m9_det_frames: set[int] = set()
    m9_det_calls = 0
    m9_m7_routed = 0
    m9_m4_events: List[Dict[str, Any]] = []
    m9_empty_frames = 0
    m9_empty_m7_ms = 0.0
    m9_empty_det_ms = 0.0
    m9_pass1_det_ms = 0.0
    m9_pass1_aq_ms = 0.0

    cfg_m8_p1 = M8AnalysisConfig(
        detector_id=m8_primary_det,
        detector_runtime="onnxruntime",
        detector_conf=0.22,
        use_m7_vehicle_proposals=False,
        sample_stride=m8_stride,
        allowed_formats=m8_fmt_list,
    )

    shared_joint_m7_calls = 0
    m8_only_m7_calls = 0
    m9_only_m7_calls = 0
    m7_unshared_reasons: set[str] = set()
    shared_m7_ms = 0.0
    m8_m7_ms = 0.0
    m9_m7_ms = 0.0
    shared_m4_ms = 0.0
    first_pass_decodes = 0
    pass1_decode_ms = 0.0
    pass1_activity_screen_ms = 0.0
    first_candidate_detected_internal_ms: Optional[float] = None

    use_adaptive_schedule = bool(adaptive_quiet_schedule and m8_stride == 1 and m9_stride == 1)
    heartbeat_stride = 6
    m8_active_cd = 0
    m9_active_cd = 0
    frames_screened_cheaply = 0
    m7_searched_indices: List[int] = []
    skipped_m7_indices: List[int] = []
    skipped_m8_indices: List[int] = []
    skipped_m9_indices: List[int] = []
    revisited_buf_m8 = 0
    revisited_buf_m9 = 0

    prev_small_gray: Optional[np.ndarray] = None
    ema_bg_small: Optional[np.ndarray] = None
    prev_m4_bgr: Optional[np.ndarray] = None
    scene_cuts: List[int] = []
    all_pts_us: List[int] = []
    pass1_frame_pts_us: Dict[int, Optional[int]] = {}
    pass1_keyframes: List[Tuple[int, Optional[int], Optional[int]]] = []
    max_decoded_idx = -1
    retry_cache = _BoundedFrameCache(max_frames=48, max_bytes=128 * 1024 * 1024)
    retro_buffer: deque = deque(maxlen=6)

    def _run_m7_inference_raw(f_idx: int, f_pts_us: Optional[int], f_bgr8: np.ndarray, tgrp: str) -> Tuple[Any, float]:
        t_m7 = time.perf_counter()
        res_m7 = None
        if m7_adapter is not None:
            try:
                res_m7 = m7_adapter.analyze_frame(
                    M7FrameInput(frame=f_bgr8, frame_index=f_idx, pts_us=f_pts_us),
                    M7DetectionConfig(model_id="yolox_nano", runtime="onnxruntime", target_group=tgrp, conf_threshold=0.35),
                )
            except Exception:
                res_m7 = None
        return res_m7, (time.perf_counter() - t_m7) * 1000.0

    def _process_pass1_frame(
        *,
        f_idx: int,
        f_pts_us: Optional[int],
        f_bgr8: np.ndarray,
        f_small_g: Optional[np.ndarray],
        want_m8_f: bool,
        want_m9_f: bool,
        precomputed_m7: Optional[Tuple[Any, str, float]] = None,
        from_retro_buffer: bool = False,
    ) -> Tuple[bool, bool]:
        nonlocal shared_joint_m7_calls, m8_only_m7_calls, m9_only_m7_calls, shared_m7_ms, m8_m7_ms, m9_m7_ms
        nonlocal m8_det_calls, m8_m7_routed, m8_ambig_overlap, m8_empty_frames, m8_empty_m7_ms, m8_empty_det_ms
        nonlocal m8_pass1_det_ms, m8_pass1_cq_ms, m8_failed
        nonlocal m9_det_calls, m9_m7_routed, m9_empty_frames, m9_empty_m7_ms, m9_empty_det_ms
        nonlocal m9_pass1_det_ms, m9_pass1_aq_ms, m9_failed, shared_m4_ms, prev_m4_bgr
        nonlocal first_candidate_detected_internal_ms, revisited_buf_m8, revisited_buf_m9

        if want_m8_f and f_idx not in m8_searched:
            m8_searched.append(f_idx)
        if want_m9_f and f_idx not in m9_searched:
            m9_searched.append(f_idx)
        if from_retro_buffer:
            if want_m8_f:
                revisited_buf_m8 += 1
            if want_m9_f:
                revisited_buf_m9 += 1

        gray_full = cv2.cvtColor(f_bgr8, cv2.COLOR_BGR2GRAY)
        veh_props: List[Dict[str, Any]] = []
        pboxes: List[List[float]] = []
        f_m7_ms = 0.0
        can_share_m7 = bool(want_m8_f and want_m9_f and m8_m7 and m9_m7 and m7_adapter is not None)
        s_cut_cnt = sum(1 for sc in scene_cuts if sc <= f_idx)

        if can_share_m7:
            if precomputed_m7 is not None and precomputed_m7[1] == "vehicles_and_people":
                m7_res, _, f_m7_ms = precomputed_m7
            else:
                m7_res, f_m7_ms = _run_m7_inference_raw(f_idx, f_pts_us, f_bgr8, "vehicles_and_people")
            if m7_res is not None:
                shared_joint_m7_calls += 1
                m7_searched_indices.append(f_idx)
                m8_m7_routed += 1
                m9_m7_routed += 1
                v_cands = [d for d in m7_res.detections if str(d.class_name).lower() in _VEHICLE_CLASS_NAMES and _box_in_roi(d.bbox_xyxy, m8_roi)]
                p_cands = [d for d in m7_res.detections if str(d.class_name).lower() == "person" and _box_in_roi(d.bbox_xyxy, m9_roi)]
                dedup_v = []
                for vd in sorted(v_cands, key=lambda d: -float(d.raw_score)):
                    if any(bbox_iou_xyxy(vd.bbox_xyxy, kept.bbox_xyxy) > 0.70 for kept in dedup_v):
                        continue
                    dedup_v.append(vd)
                if dedup_v:
                    m7_veh_tracker.update(dedup_v, f_bgr8, f_idx, f_pts_us, scene_id=s_cut_cnt)
                    for tr in getattr(m7_veh_tracker, "_active", []):
                        if tr.observations and tr.observations[-1].frame_index == f_idx and not tr.observations[-1].is_predicted:
                            veh_props.append({"track_id": f"track_{tr.track_id}", "class_name": tr.class_name, "bbox_xyxy": list(tr.observations[-1].bbox_xyxy)})
                    if veh_props:
                        m8_veh_by_frame[f_idx] = veh_props
                if p_cands:
                    m7_person_tracker.update(p_cands, f_bgr8, f_idx, f_pts_us, scene_id=s_cut_cnt)
                    pboxes = [
                        list(tr.observations[-1].bbox_xyxy)
                        for tr in getattr(m7_person_tracker, "_active", [])
                        if tr.observations and tr.observations[-1].frame_index == f_idx and not tr.observations[-1].is_predicted
                    ]
                    if pboxes:
                        m9_pboxes_by_frame[f_idx] = pboxes
            shared_m7_ms += f_m7_ms
            m8_m7_ms += f_m7_ms
            m9_m7_ms += f_m7_ms
        else:
            if want_m8_f and m8_m7 and m7_adapter is not None:
                if not want_m9_f and in_m9_range:
                    m7_unshared_reasons.add("adaptive_m9_quiet_skipped" if use_adaptive_schedule else "branch_stride_or_range_mismatch")
                elif not m9_m7 or m9_failed:
                    m7_unshared_reasons.add("sibling_branch_disabled_or_failed")
                if precomputed_m7 is not None and precomputed_m7[1] in ("vehicles", "vehicles_and_people"):
                    m7_res, _, f_m7_ms = precomputed_m7
                else:
                    m7_res, f_m7_ms = _run_m7_inference_raw(f_idx, f_pts_us, f_bgr8, "vehicles")
                if m7_res is not None:
                    m8_only_m7_calls += 1
                    m7_searched_indices.append(f_idx)
                    m8_m7_routed += 1
                    v_src = [d for d in m7_res.detections if str(d.class_name).lower() in _VEHICLE_CLASS_NAMES and _box_in_roi(d.bbox_xyxy, m8_roi)]
                    dedup_v = []
                    for vd in sorted(v_src, key=lambda d: -float(d.raw_score)):
                        if any(bbox_iou_xyxy(vd.bbox_xyxy, kept.bbox_xyxy) > 0.70 for kept in dedup_v):
                            continue
                        dedup_v.append(vd)
                    if dedup_v:
                        m7_veh_tracker.update(dedup_v, f_bgr8, f_idx, f_pts_us, scene_id=s_cut_cnt)
                        for tr in getattr(m7_veh_tracker, "_active", []):
                            if tr.observations and tr.observations[-1].frame_index == f_idx and not tr.observations[-1].is_predicted:
                                veh_props.append({"track_id": f"track_{tr.track_id}", "class_name": tr.class_name, "bbox_xyxy": list(tr.observations[-1].bbox_xyxy)})
                        if veh_props:
                            m8_veh_by_frame[f_idx] = veh_props
                m8_m7_ms += f_m7_ms

            if want_m9_f and m9_m7 and m7_adapter is not None:
                if not want_m8_f and in_m8_range:
                    m7_unshared_reasons.add("adaptive_m8_quiet_skipped" if use_adaptive_schedule else "branch_stride_or_range_mismatch")
                elif not m8_m7 or m8_failed:
                    m7_unshared_reasons.add("sibling_branch_disabled_or_failed")
                if precomputed_m7 is not None and precomputed_m7[1] in ("people", "vehicles_and_people"):
                    m7_res, _, f_m7_ms = precomputed_m7
                else:
                    m7_res, f_m7_ms = _run_m7_inference_raw(f_idx, f_pts_us, f_bgr8, "people")
                if m7_res is not None:
                    m9_only_m7_calls += 1
                    if f_idx not in m7_searched_indices:
                        m7_searched_indices.append(f_idx)
                    m9_m7_routed += 1
                    p_cands = [d for d in m7_res.detections if str(d.class_name).lower() == "person" and _box_in_roi(d.bbox_xyxy, m9_roi)]
                    if p_cands:
                        m7_person_tracker.update(p_cands, f_bgr8, f_idx, f_pts_us, scene_id=s_cut_cnt)
                        pboxes = [
                            list(tr.observations[-1].bbox_xyxy)
                            for tr in getattr(m7_person_tracker, "_active", [])
                            if tr.observations and tr.observations[-1].frame_index == f_idx and not tr.observations[-1].is_predicted
                        ]
                        if pboxes:
                            m9_pboxes_by_frame[f_idx] = pboxes
                m9_m7_ms += f_m7_ms

        m8_hit = bool(veh_props)
        m9_hit = bool(pboxes)

        # --- M8 Pass-1 Branch Execution (fault-isolated) ---
        if want_m8_f and not m8_failed and plate_detector is not None:
            try:
                search_f = f_bgr8
                rox, roy = 0, 0
                if m8_roi is not None:
                    rx1, ry1, rx2, ry2 = [int(round(v)) for v in m8_roi]
                    search_f = f_bgr8[ry1:ry2, rx1:rx2]
                    rox, roy = rx1, ry1

                t_d8 = time.perf_counter()
                recs, tel = plate_detector.detect_plates_in_frame(
                    search_f, cfg_m8_p1, frame_index=f_idx, pts_us=f_pts_us, bit_depth=meta.bit_depth,
                    m7_vehicle_boxes=(
                        [{"track_id": vp["track_id"], "class_name": vp["class_name"],
                          "bbox_xyxy": [max(0.0, vp["bbox_xyxy"][0] - rox), max(0.0, vp["bbox_xyxy"][1] - roy),
                                        min(float(search_f.shape[1]), vp["bbox_xyxy"][2] - rox), min(float(search_f.shape[0]), vp["bbox_xyxy"][3] - roy)]}
                         for vp in veh_props if (vp["bbox_xyxy"][2] - rox) > (vp["bbox_xyxy"][0] - rox) and (vp["bbox_xyxy"][3] - roy) > (vp["bbox_xyxy"][1] - roy)]
                        if veh_props and m8_roi is not None else (veh_props if veh_props else None)
                    ),
                )
                d8_ms = (time.perf_counter() - t_d8) * 1000.0
                m8_pass1_det_ms += d8_ms
                m8_det_calls += int(tel.get("inference_calls", 1))
                if rox or roy:
                    for r in recs:
                        r.bbox_xyxy = [r.bbox_xyxy[0] + rox, r.bbox_xyxy[1] + roy, r.bbox_xyxy[2] + rox, r.bbox_xyxy[3] + roy]
                        if r.m7_vehicle_bbox_xyxy:
                            r.m7_vehicle_bbox_xyxy = [r.m7_vehicle_bbox_xyxy[0] + rox, r.m7_vehicle_bbox_xyxy[1] + roy, r.m7_vehicle_bbox_xyxy[2] + rox, r.m7_vehicle_bbox_xyxy[3] + roy]
                recs = [r for r in recs if _box_in_roi(r.bbox_xyxy, m8_roi)]

                if recs:
                    m8_hit = True
                    if first_candidate_detected_internal_ms is None:
                        first_candidate_detected_internal_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if not veh_props and not recs:
                    m8_empty_frames += 1
                    m8_empty_m7_ms += f_m7_ms if (not can_share_m7) else 0.0
                    m8_empty_det_ms += d8_ms
                if veh_props and not recs:
                    m8_missed_frames.add(f_idx)
                    m8_weak.setdefault(f_idx, []).append("M7_VEHICLE_NO_PLATE")

                t_cq8 = time.perf_counter()
                for r in recs:
                    if any("AMBIGUOUS_M7_VEHICLE_ASSOCIATION" in w for w in r.warnings):
                        m8_ambig_overlap += 1
                    bw, bh = r.bbox_xyxy[2] - r.bbox_xyxy[0], r.bbox_xyxy[3] - r.bbox_xyxy[1]
                    if bw < 14 or bh < 5:
                        m8_tiny_rejected.append({"frame_index": f_idx, "bbox": r.bbox_xyxy, "score": r.raw_score, "reason": "TINY_SUBMIN_DETECTION"})
                        if r.raw_score >= 0.30:
                            m8_weak.setdefault(f_idx, []).append("TINY_CANDIDATE_RETRY")
                        continue
                    m8_det_frames.add(f_idx)
                    raw_c = safe_crop_xyxy(f_bgr8, r.bbox_xyxy, pad_ratio=0.06)
                    tight_c = safe_crop_xyxy(f_bgr8, r.bbox_xyxy, pad_ratio=0.0)
                    pad_c = safe_crop_xyxy(f_bgr8, r.bbox_xyxy, pad_ratio=0.16)
                    rect_c, rect_r = detect_plate_quad_and_rectify(raw_c, apply_homography=True)
                    qual = assess_plate_crop_quality(rect_c if rect_c.size > 0 else raw_c, layout_type=rect_r.layout_type, perspective_skew_deg=rect_r.perspective_skew_deg)
                    trigs = _m8_quality_triggers(qual, r.raw_score)
                    if trigs:
                        m8_weak.setdefault(f_idx, []).extend(trigs)
                    m8_raw_items.append({
                        "frame_index": f_idx, "pts_us": f_pts_us, "detection": r,
                        "raw_crop": raw_c, "tight_crop": tight_c, "padded_crop": pad_c,
                        "rect_crop": rect_c, "rect_res": rect_r, "quality": qual,
                    })
                m8_pass1_cq_ms += (time.perf_counter() - t_cq8) * 1000.0
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                m8_failed = f"M8 Pass-1 failure at frame {f_idx}: {exc}"

        # --- M9 Pass-1 Branch Execution (fault-isolated) ---
        if want_m9_f and not m9_failed:
            try:
                t_d9 = time.perf_counter()
                fdets = detect_faces_in_frame(
                    f_bgr8,
                    frame_index=f_idx,
                    pts_us=f_pts_us,
                    detector_id=m9_primary_det,
                    runtime="onnxruntime",
                    score_thresh=0.45,
                    roi_xyxy=m9_roi,
                    enable_m7_person_zoom=bool(pboxes),
                    m7_person_boxes=pboxes if pboxes else None,
                    prefer_m7_person_rois=False,
                )
                d9_ms = (time.perf_counter() - t_d9) * 1000.0
                m9_pass1_det_ms += d9_ms
                m9_det_calls += 1 + (len(pboxes) if pboxes else 0)

                if fdets:
                    m9_hit = True
                    if first_candidate_detected_internal_ms is None:
                        first_candidate_detected_internal_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if not pboxes and not fdets:
                    m9_empty_frames += 1
                    m9_empty_m7_ms += f_m7_ms if (not can_share_m7) else 0.0
                    m9_empty_det_ms += d9_ms
                if pboxes and not fdets:
                    m9_missed_frames.add(f_idx)
                    m9_weak.setdefault(f_idx, []).append("M7_PERSON_NO_FACE")

                t_aq9 = time.perf_counter()
                mono_ir = is_monochrome_or_ir_like(f_bgr8)
                f_thumb = cv2.resize(gray_full, (64, 36)).astype(np.float32) / 255.0
                for det in fdets:
                    raw_c, al_img, v_mask, geom = align_face_crop_5pt(f_bgr8, det.bbox_xyxy, det.landmarks, aligned_size=512, margin_ratio=0.25, enable_alignment=True)
                    if raw_c.size == 0:
                        continue
                    m9_det_frames.add(f_idx)
                    qual = assess_face_source_quality(raw_c, landmarks=det.landmarks, validity_coverage=geom.validity_coverage)
                    trigs = _m9_face_triggers(qual, det.raw_score)
                    if trigs:
                        m9_weak.setdefault(f_idx, []).extend(trigs)
                    m9_raw_items.append({
                        "frame_index": f_idx, "pts_us": f_pts_us, "frame_thumb_gray": f_thumb,
                        "is_monochrome_ir": mono_ir, "detection": det,
                        "raw_crop": raw_c, "aligned_img": al_img,
                        "validity_mask": v_mask, "geometry": geom, "quality": qual,
                    })
                m9_pass1_aq_ms += (time.perf_counter() - t_aq9) * 1000.0
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                m9_failed = f"M9 Pass-1 failure at frame {f_idx}: {exc}"

        if f_idx in m8_weak or f_idx in m9_weak:
            r8 = m8_weak.get(f_idx, [])
            r9 = m9_weak.get(f_idx, [])
            c_prio = 0 if ("M7_VEHICLE_NO_PLATE" in r8 or "M7_PERSON_NO_FACE" in r9 or "TINY_CANDIDATE_RETRY" in r8) else (1 if ("WEAK_DETECTOR_CONFIDENCE" in r8 or "WEAK_FACE_CONFIDENCE" in r9) else 2)
            retry_cache.put(f_idx, f_pts_us, f_bgr8, priority=c_prio)

        # Shared periodic M4 reliability sample (up to 6 checks across stream)
        if not from_retro_buffer:
            want_m4_m8 = (not m8_failed) and want_m8_f and m8_m4 and (f_idx % max(10, m8_stride * 10) == 0) and len(m8_m4_events) < 6
            want_m4_m9 = (not m9_failed) and want_m9_f and m9_m4 and (f_idx % max(10, m9_stride * 10) == 0) and len(m9_m4_events) < 6
            if want_m4_m8 or want_m4_m9:
                t_m40 = time.perf_counter()
                if prev_m4_bgr is not None:
                    ev_m4 = {"frame_index": f_idx, **_check_m4_motion_reliability(prev_m4_bgr, f_bgr8)}
                    if want_m4_m8:
                        m8_m4_events.append(ev_m4)
                    if want_m4_m9:
                        m9_m4_events.append(ev_m4)
                prev_m4_bgr = f_bgr8
                shared_m4_ms += (time.perf_counter() - t_m40) * 1000.0

        return m8_hit, m9_hit

    _emit_job_progress(progress_cb, stage="Shared Pass 1: Decoding & scanning for faces and plates", pct=2.0, frames_done=0, frames_total=est_total, proc=proc)
    tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))
    with av.open(str(src), mode="r") as container:
        it_stream = enumerate(container.decode(video=0))
        while True:
            t_d0 = time.perf_counter()
            try:
                idx, fr = next(it_stream)
            except StopIteration:
                pass1_decode_ms += (time.perf_counter() - t_d0) * 1000.0
                break
            pass1_decode_ms += (time.perf_counter() - t_d0) * 1000.0
            first_pass_decodes += 1
            max_decoded_idx = idx
            _check_cancel(cancel_check)

            pts_us = _pts_to_us(fr.pts, tb)
            if pts_us is not None:
                all_pts_us.append(pts_us)
            pass1_frame_pts_us[idx] = pts_us
            if getattr(fr, "key_frame", False):
                pass1_keyframes.append((idx, fr.pts, pts_us))

            if common_ef is not None and idx > common_ef:
                break
            if idx < common_sf:
                continue

            in_m8_range = (not m8_failed) and (idx >= m8_sf) and (m8_ef is None or idx <= m8_ef)
            in_m9_range = (not m9_failed) and (idx >= m9_sf) and (m9_ef is None or idx <= m9_ef)
            if in_m8_range:
                m8_decoded.append(idx)
            if in_m9_range:
                m9_decoded.append(idx)

            want_m8_stride = in_m8_range and (((idx - m8_sf) % m8_stride) == 0)
            want_m9_stride = in_m9_range and (((idx - m9_sf) % m9_stride) == 0)
            if not want_m8_stride and not want_m9_stride:
                continue

            raw_arr = _av_to_native(fr, meta)
            bgr8, _ = ensure_bgr_uint8(raw_arr, bit_depth=meta.bit_depth)

            # Inexpensive 160x90 grayscale screening (scene cuts, global MAD, 6x8 max-tile MAD & EMA background deviation)
            t_scr0 = time.perf_counter()
            small_bgr = cv2.resize(bgr8, (160, 90), interpolation=cv2.INTER_AREA)
            small_g = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            frames_screened_cheaply += 1
            is_scene_cut = False
            is_activity = False
            if prev_small_gray is not None:
                diff_s = np.abs(small_g - prev_small_gray)
                gmad = float(diff_s.mean())
                tmad = float(diff_s.reshape(6, 15, 8, 20).mean(axis=(1, 3)).max())
                dark_scale = 0.55 if float(small_g.mean()) < 48.0 else 1.0
                if gmad >= 28.0:
                    scene_cuts.append(idx)
                    is_scene_cut = True
                bg_tmad = float(np.abs(small_g - ema_bg_small).reshape(6, 15, 8, 20).mean(axis=(1, 3)).max()) if ema_bg_small is not None else 0.0
                is_activity = bool(
                    gmad >= (2.8 * dark_scale)
                    or tmad >= (18.0 * dark_scale)
                    or (bg_tmad >= (22.0 * dark_scale) and gmad >= (1.0 * dark_scale))
                )
            prev_small_gray = small_g
            if ema_bg_small is None:
                ema_bg_small = small_g.copy()
            elif not is_activity:
                cv2.accumulateWeighted(small_g, ema_bg_small, 0.08)
            pass1_activity_screen_ms += (time.perf_counter() - t_scr0) * 1000.0

            if use_adaptive_schedule:
                is_hb = ((idx - common_sf) % heartbeat_stride == 0) or (idx == common_sf) or (common_ef is not None and idx == common_ef)
                want_m8 = bool(want_m8_stride and (is_hb or is_scene_cut or is_activity or m8_active_cd > 0))
                want_m9 = bool(want_m9_stride and (is_hb or is_scene_cut or is_activity or m9_active_cd > 0))
            else:
                want_m8 = want_m8_stride
                want_m9 = want_m9_stride

            if not want_m8 and not want_m9:
                if in_m8_range:
                    skipped_m8_indices.append(idx)
                if in_m9_range:
                    skipped_m9_indices.append(idx)
                if in_m8_range or in_m9_range:
                    skipped_m7_indices.append(idx)
                    retro_buffer.append([idx, pts_us, bgr8, small_g, not want_m8_stride, not want_m9_stride])
                if progress_cb and (first_pass_decodes % max(1, min(15, est_total // 12)) == 0):
                    done = (idx - common_sf) + 1
                    _emit_job_progress(progress_cb, stage=f"Shared Pass 1 (Quiet Screened): Frame {idx}", pct=2.0 + 52.0 * min(1.0, done / est_total), frames_done=done, frames_total=max(est_total, done), proc=proc)
                continue

            if in_m8_range and not want_m8:
                skipped_m8_indices.append(idx)
            if in_m9_range and not want_m9:
                skipped_m9_indices.append(idx)

            # Retroactive buffer backtrack before updating trackers on `idx` when transitioning out of quiet state
            # Only backtrack prior skipped frames when M7 detects a real target or a scene cut occurred (avoid wasting calls on rain/leaf ripples)
            pre_m7 = None
            need_buf_m8 = False
            need_buf_m9 = False
            if use_adaptive_schedule and retro_buffer and (
                (want_m8 and m8_active_cd == 0 and any(not b[4] for b in retro_buffer))
                or (want_m9 and m9_active_cd == 0 and any(not b[5] for b in retro_buffer))
            ):
                if (want_m8 and m8_m7) or (want_m9 and m9_m7):
                    tgrp_pre = "vehicles_and_people" if (want_m8 and want_m9 and m8_m7 and m9_m7) else ("vehicles" if (want_m8 and m8_m7) else "people")
                    res_pre, ms_pre = _run_m7_inference_raw(idx, pts_us, bgr8, tgrp_pre)
                    pre_m7 = (res_pre, tgrp_pre, ms_pre)
                    if res_pre is not None:
                        if want_m8 and m8_active_cd == 0 and any(str(d.class_name).lower() in _VEHICLE_CLASS_NAMES and _box_in_roi(d.bbox_xyxy, m8_roi) for d in res_pre.detections):
                            need_buf_m8 = True
                        if want_m9 and m9_active_cd == 0 and any(str(d.class_name).lower() == "person" and _box_in_roi(d.bbox_xyxy, m9_roi) for d in res_pre.detections):
                            need_buf_m9 = True
                if is_scene_cut:
                    if want_m8 and m8_active_cd == 0:
                        need_buf_m8 = True
                    if want_m9 and m9_active_cd == 0:
                        need_buf_m9 = True

                if need_buf_m8 or need_buf_m9:
                    for b_entry in list(retro_buffer):
                        b_idx, b_pts, b_bgr, b_sg, b_m8_d, b_m9_d = b_entry
                        do_bm8 = bool(need_buf_m8 and not b_m8_d and b_idx >= m8_sf)
                        do_bm9 = bool(need_buf_m9 and not b_m9_d and b_idx >= m9_sf)
                        if not do_bm8 and not do_bm9:
                            continue
                        if do_bm8 and b_idx in skipped_m8_indices:
                            skipped_m8_indices.remove(b_idx)
                        if do_bm9 and b_idx in skipped_m9_indices:
                            skipped_m9_indices.remove(b_idx)
                        if (do_bm8 or do_bm9) and b_idx in skipped_m7_indices:
                            skipped_m7_indices.remove(b_idx)
                        _process_pass1_frame(
                            f_idx=b_idx, f_pts_us=b_pts, f_bgr8=b_bgr, f_small_g=b_sg,
                            want_m8_f=do_bm8, want_m9_f=do_bm9, from_retro_buffer=True,
                        )
                        if do_bm8:
                            b_entry[4] = True
                        if do_bm9:
                            b_entry[5] = True

            if idx in skipped_m7_indices:
                skipped_m7_indices.remove(idx)

            m8_was_quiet = (m8_active_cd == 0)
            m9_was_quiet = (m9_active_cd == 0)
            m8_hit, m9_hit = _process_pass1_frame(
                f_idx=idx, f_pts_us=pts_us, f_bgr8=bgr8, f_small_g=small_g,
                want_m8_f=want_m8, want_m9_f=want_m9, precomputed_m7=pre_m7,
            )

            # Fallback retroactive scan if direct plate/face detector found a target without M7 trigger
            if use_adaptive_schedule and retro_buffer:
                post_m8 = bool(m8_was_quiet and m8_hit and not need_buf_m8 and any(not b[4] for b in retro_buffer))
                post_m9 = bool(m9_was_quiet and m9_hit and not need_buf_m9 and any(not b[5] for b in retro_buffer))
                if post_m8 or post_m9:
                    for b_entry in list(retro_buffer):
                        b_idx, b_pts, b_bgr, b_sg, b_m8_d, b_m9_d = b_entry
                        do_bm8 = bool(post_m8 and not b_m8_d and b_idx >= m8_sf)
                        do_bm9 = bool(post_m9 and not b_m9_d and b_idx >= m9_sf)
                        if not do_bm8 and not do_bm9:
                            continue
                        if do_bm8 and b_idx in skipped_m8_indices:
                            skipped_m8_indices.remove(b_idx)
                        if do_bm9 and b_idx in skipped_m9_indices:
                            skipped_m9_indices.remove(b_idx)
                        if (do_bm8 or do_bm9) and b_idx in skipped_m7_indices:
                            skipped_m7_indices.remove(b_idx)
                        _process_pass1_frame(
                            f_idx=b_idx, f_pts_us=b_pts, f_bgr8=b_bgr, f_small_g=b_sg,
                            want_m8_f=do_bm8, want_m9_f=do_bm9, from_retro_buffer=True,
                        )
                        if do_bm8:
                            b_entry[4] = True
                        if do_bm9:
                            b_entry[5] = True

            if use_adaptive_schedule:
                if want_m8:
                    m8_active_cd = 10 if m8_hit else max(0, m8_active_cd - 1)
                if want_m9:
                    m9_active_cd = 10 if m9_hit else max(0, m9_active_cd - 1)
                # Buffer asymmetric branch skips (e.g. M8 active while M9 quiet) so wake-up can recover missed observations
                if (want_m8_stride and not want_m8) or (want_m9_stride and not want_m9):
                    retro_buffer.append([
                        idx,
                        pts_us,
                        bgr8,
                        small_g,
                        bool(want_m8 or not want_m8_stride),
                        bool(want_m9 or not want_m9_stride),
                    ])
                # Keep unsearched entries intact inside deque(maxlen=6) until scanned or evicted naturally by window!
                if retro_buffer and all(b[4] and b[5] for b in retro_buffer):
                    retro_buffer.clear()

            if m8_failed and m9_failed:
                raise RuntimeError(f"Both branches failed during shared Pass 1: M8={m8_failed}; M9={m9_failed}")

            if progress_cb and (first_pass_decodes % max(1, min(15, est_total // 12)) == 0):
                done = (idx - common_sf) + 1
                _emit_job_progress(progress_cb, stage=f"Shared Pass 1: Frame {idx}", pct=2.0 + 52.0 * min(1.0, done / est_total), frames_done=done, frames_total=max(est_total, done), proc=proc)

    # Keep chronological ordering after any Pass-1 retroactive buffer scans
    m8_raw_items.sort(key=lambda x: int(x["frame_index"]))
    m9_raw_items.sort(key=lambda x: int(x["frame_index"]))
    m8_searched.sort()
    m9_searched.sort()

    # Finalize stream frame count, PTS timing, & missing-header range validation
    actual_frame_count = max(hdr_frame_count, max_decoded_idx + 1 if max_decoded_idx >= 0 else 0)
    if hdr_frame_count <= 0 and common_ef is None:
        for lbl, b_sf in [("M8", m8_sf), ("M9", m9_sf)]:
            if b_sf >= actual_frame_count:
                raise ValueError(f"Invalid {lbl} start_frame {b_sf} for decoded video with {actual_frame_count} frames")
    m8_ef_eff = min(max(0, actual_frame_count - 1), m8_ef) if m8_ef is not None else max(0, actual_frame_count - 1)
    m9_ef_eff = min(max(0, actual_frame_count - 1), m9_ef) if m9_ef is not None else max(0, actual_frame_count - 1)

    diffs = np.diff(all_pts_us) if len(all_pts_us) >= 3 else np.array([])
    is_vfr = bool(len(diffs) >= 2 and np.std(diffs) > max(1500.0, 0.08 * np.mean(diffs)))
    meta.frame_count = actual_frame_count
    meta.is_vfr_candidate = is_vfr
    if len(all_pts_us) >= 2:
        meta.duration_sec = round(((all_pts_us[-1] - all_pts_us[0]) / 1e6 + 1.0 / max(1.0, meta.fps)), 4)

    # Prepare Pass 2 retry schedules for surviving branches
    m8_chosen: Dict[int, List[str]] = {}
    m8_budget_exhausted: List[str] = []
    m8_gap_frames: set[int] = set()
    if not m8_failed:
        s_pf = sorted(m8_det_frames)
        for a, b in zip(s_pf, s_pf[1:]):
            if 1 < (b - a) <= 3:
                for gf in range(a + 1, b):
                    if gf not in m8_det_frames and m8_sf <= gf <= m8_ef_eff:
                        m8_gap_frames.add(gf)
                        m8_weak.setdefault(gf, []).append("TRACK_GAP_DROPOUT")
        if m8_retry_policy.lower() == "adaptive" and m8_retry_intervals > 0 and m8_retry_crops > 0:
            prio_items = []
            for fi, rs in m8_weak.items():
                ur = sorted(set(rs))
                pr = 0 if ("TRACK_GAP_DROPOUT" in ur or "M7_VEHICLE_NO_PLATE" in ur) else (1 if "WEAK_DETECTOR_CONFIDENCE" in ur else 2)
                prio_items.append((pr, fi, ur))
            prio_items.sort(key=lambda x: (x[0], x[1]))
            max_rf8 = min(len(prio_items), m8_retry_intervals * 2)
            if len(prio_items) > max_rf8:
                m8_budget_exhausted.append(f"RETRY_INTERVAL_BUDGET_REACHED ({max_rf8}/{len(prio_items)} candidate frames examined)")
            cand_m8 = sorted(prio_items[:max_rf8], key=lambda x: x[1])
            if len(cand_m8) > m8_retry_crops:
                m8_budget_exhausted.append(f"RETRY_CROP_BUDGET_REACHED ({m8_retry_crops})")
            m8_chosen = {fi: rs for _, fi, rs in cand_m8[:m8_retry_crops]}

    m9_chosen: Dict[int, List[str]] = {}
    m9_budget_exhausted: List[str] = []
    if not m9_failed:
        s_ff = sorted(m9_det_frames)
        for a, b in zip(s_ff, s_ff[1:]):
            if 1 < (b - a) <= 3:
                for gf in range(a + 1, b):
                    if gf not in m9_det_frames and m9_sf <= gf <= m9_ef_eff:
                        m9_weak.setdefault(gf, []).append("FACE_TRACK_GAP_DROPOUT")
        if m9_retry_policy.lower() == "adaptive" and m9_retry_intervals > 0 and m9_retry_crops > 0 and m9_fallback_det:
            prio9 = []
            for fi, rs in m9_weak.items():
                ur = sorted(set(rs))
                pr = 0 if ("M7_PERSON_NO_FACE" in ur or "FACE_TRACK_GAP_DROPOUT" in ur) else 1
                prio9.append((pr, fi, ur))
            prio9.sort(key=lambda x: (x[0], x[1]))
            max_rf9 = min(len(prio9), m9_retry_intervals * 2)
            if len(prio9) > max_rf9:
                m9_budget_exhausted.append(f"RETRY_INTERVAL_BUDGET_REACHED ({max_rf9}/{len(prio9)})")
            cand_m9 = sorted(prio9[:max_rf9], key=lambda x: x[1])
            if len(cand_m9) > m9_retry_crops:
                m9_budget_exhausted.append(f"RETRY_CROP_BUDGET_REACHED ({m9_retry_crops})")
            m9_chosen = {fi: rs for _, fi, rs in cand_m9[:m9_retry_crops]}

    # Resolve Pass-2 frames from bounded LRU cache first, then ONE shared sparse revisit decode for any misses
    all_retry_targets = sorted(set(m8_chosen.keys()) | set(m9_chosen.keys()))
    shared_m8_m9_requests = sum(1 for ridx in all_retry_targets if (ridx in m8_chosen and ridx in m9_chosen))
    retry_frames_map: Dict[int, Tuple[Optional[int], np.ndarray]] = {}
    missing_retry_indices: List[int] = []
    retry_cache_hits_m8 = 0
    retry_cache_hits_m9 = 0
    for ridx in all_retry_targets:
        hit = retry_cache.get(ridx)
        if hit is not None:
            retry_frames_map[ridx] = hit
            if ridx in m8_chosen:
                retry_cache_hits_m8 += 1
            if ridx in m9_chosen:
                retry_cache_hits_m9 += 1
        else:
            missing_retry_indices.append(ridx)

    pass2_decode_ms = 0.0
    retry_decodes_from_source = 0
    pass2_seek_stats: Dict[str, Any] = {
        "mode": "sparse_keyframe_seek" if pass2_sparse_seek else "sequential_fallback_disabled",
        "requested_frames": len(missing_retry_indices),
        "seek_clusters": 0,
        "seek_attempts": 0,
        "seek_frames_decoded": 0,
        "fallback_used": False,
        "fallback_reasons": [],
        "fallback_frames_decoded": 0,
        "verified_pts_matches": 0,
        "total_decodes": 0,
    }
    if missing_retry_indices:
        t_rdec0 = time.perf_counter()
        if pass2_sparse_seek:
            revisited, pass2_seek_stats = _revisit_source_frames_sparse(
                src,
                meta,
                missing_retry_indices,
                pass1_frame_pts_us=pass1_frame_pts_us,
                pass1_keyframes=pass1_keyframes,
                cancel_check=cancel_check,
            )
            retry_decodes_from_source = int(pass2_seek_stats["total_decodes"])
        else:
            revisited, retry_decodes_from_source = _revisit_source_frames(src, meta, missing_retry_indices, cancel_check=cancel_check)
            pass2_seek_stats["total_decodes"] = retry_decodes_from_source
            pass2_seek_stats["fallback_frames_decoded"] = retry_decodes_from_source
            pass2_seek_stats["verified_pts_matches"] = sum(
                1 for k, (pu, _) in revisited.items() if pass1_frame_pts_us.get(k) == pu
            )
        pass2_decode_ms = (time.perf_counter() - t_rdec0) * 1000.0
        retry_frames_map.update(revisited)

    retry_cache._store.clear()

    # Run M8 Pass 2 retries (fault-isolated)
    m8_retry_log: List[Dict[str, Any]] = []
    m8_pass2_det_ms = 0.0
    m8_pass2_cq_ms = 0.0
    if not m8_failed and m8_chosen and plate_detector is not None:
        _emit_job_progress(progress_cb, stage=f"Pass 2 (M8): Retrying {len(m8_chosen)} plate intervals", pct=58.0, frames_done=actual_frame_count, frames_total=actual_frame_count, proc=proc)
        try:
            cfg_m8_p2 = M8AnalysisConfig(detector_id=m8_strong_det, detector_runtime="onnxruntime", detector_conf=0.22, use_m7_vehicle_proposals=False, allowed_formats=m8_fmt_list)
            for ridx in sorted(m8_chosen.keys()):
                _check_cancel(cancel_check)
                if ridx not in retry_frames_map:
                    continue
                rpts_us, bgr8 = retry_frames_map[ridx]
                m8_retried.append(ridx)
                t_d2 = time.perf_counter()
                srecs, stel = plate_detector.detect_plates_in_frame(bgr8, cfg_m8_p2, frame_index=ridx, pts_us=rpts_us, bit_depth=meta.bit_depth, m7_vehicle_boxes=m8_veh_by_frame.get(ridx))
                m8_pass2_det_ms += (time.perf_counter() - t_d2) * 1000.0
                m8_det_calls += int(stel.get("inference_calls", 1))
                srecs = [r for r in srecs if _box_in_roi(r.bbox_xyxy, m8_roi) and (r.bbox_xyxy[2] - r.bbox_xyxy[0]) >= 14 and (r.bbox_xyxy[3] - r.bbox_xyxy[1]) >= 5]
                added = 0
                t_c2 = time.perf_counter()
                for sr in srecs:
                    sr_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.06)
                    st_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.0)
                    sp_c = safe_crop_xyxy(bgr8, sr.bbox_xyxy, pad_ratio=0.16)
                    srect_c, srect_r = detect_plate_quad_and_rectify(sr_c, apply_homography=True)
                    sq = assess_plate_crop_quality(srect_c if srect_c.size > 0 else sr_c, layout_type=srect_r.layout_type, perspective_skew_deg=srect_r.perspective_skew_deg)
                    m8_raw_items.append({"frame_index": ridx, "pts_us": rpts_us, "detection": sr, "raw_crop": sr_c, "tight_crop": st_c, "padded_crop": sp_c, "rect_crop": srect_c, "rect_res": srect_r, "quality": sq})
                    added += 1
                m8_pass2_cq_ms += (time.perf_counter() - t_c2) * 1000.0
                m8_retry_log.append({"frame_index": ridx, "pts_us": rpts_us, "triggers": m8_chosen[ridx], "action": f"strong_detector:{m8_strong_det}", "model": m8_strong_det, "settings": {"detector_conf": 0.22, "runtime": "onnxruntime", "m7_vehicle_rois": len(m8_veh_by_frame.get(ridx) or [])}, "outcome": "accepted" if added > 0 else "rejected", "detections_recovered": added})
        except Exception as exc:
            if _is_cancel_exc(exc, cancel_check):
                raise
            m8_failed = f"M8 Pass-2 failure: {exc}"

    # Run M9 Pass 2 retries (fault-isolated)
    m9_retry_log: List[Dict[str, Any]] = []
    m9_pass2_det_ms = 0.0
    m9_pass2_aq_ms = 0.0
    if not m9_failed and m9_chosen and m9_fallback_det:
        _emit_job_progress(progress_cb, stage=f"Pass 2 (M9): Retrying {len(m9_chosen)} face intervals", pct=66.0, frames_done=actual_frame_count, frames_total=actual_frame_count, proc=proc)
        try:
            for ridx in sorted(m9_chosen.keys()):
                _check_cancel(cancel_check)
                if ridx not in retry_frames_map:
                    continue
                rpts_us, bgr8 = retry_frames_map[ridx]
                m9_retried.append(ridx)
                gray = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY)
                mono_ir = is_monochrome_or_ir_like(bgr8)
                f_thumb = cv2.resize(gray, (64, 36)).astype(np.float32) / 255.0
                pboxes = m9_pboxes_by_frame.get(ridx)
                t_d92 = time.perf_counter()
                fdets = detect_faces_in_frame(bgr8, frame_index=ridx, pts_us=rpts_us, detector_id=m9_fallback_det, runtime="onnxruntime", score_thresh=0.40, roi_xyxy=m9_roi, enable_m7_person_zoom=bool(pboxes), m7_person_boxes=pboxes, prefer_m7_person_rois=False)
                m9_pass2_det_ms += (time.perf_counter() - t_d92) * 1000.0
                m9_det_calls += 1 + (len(pboxes) if pboxes else 0)
                rec_cnt = 0
                t_a92 = time.perf_counter()
                for fd in fdets:
                    rc, al, vm, gm = align_face_crop_5pt(bgr8, fd.bbox_xyxy, fd.landmarks, aligned_size=512, margin_ratio=0.25, enable_alignment=True)
                    if rc.size == 0:
                        continue
                    fq = assess_face_source_quality(rc, landmarks=fd.landmarks, validity_coverage=gm.validity_coverage)
                    m9_raw_items.append({"frame_index": ridx, "pts_us": rpts_us, "frame_thumb_gray": f_thumb, "is_monochrome_ir": mono_ir, "detection": fd, "raw_crop": rc, "aligned_img": al, "validity_mask": vm, "geometry": gm, "quality": fq})
                    rec_cnt += 1
                m9_pass2_aq_ms += (time.perf_counter() - t_a92) * 1000.0
                m9_retry_log.append({"frame_index": ridx, "pts_us": rpts_us, "triggers": m9_chosen[ridx], "action": f"fallback_detector:{m9_fallback_det}", "model": m9_fallback_det, "settings": {"score_thresh": 0.40, "runtime": "onnxruntime", "m7_person_rois": len(pboxes or [])}, "outcome": "accepted" if rec_cnt > 0 else "rejected", "detections_recovered": rec_cnt})
        except Exception as exc:
            if _is_cancel_exc(exc, cancel_check):
                raise
            m9_failed = f"M9 Pass-2 failure: {exc}"

    retry_frames_map.clear()

    # Finalize M8 branch payload (fault-isolated)
    m8_payload: Dict[str, Any]
    m8_artifacts: List[Dict[str, Any]] = []
    trk8_ms = 0.0
    ev8_ms = 0.0
    m8_ocr_ms = 0.0
    m8_m5_m6_ms = 0.0
    m8_art_ms = 0.0
    m8_first_supported_ms: Optional[float] = None
    if not m8_failed and ocr_suite is not None:
        _emit_job_progress(progress_cb, stage="Tracking & OCR evaluation (M8)", pct=75.0, frames_done=actual_frame_count, frames_total=actual_frame_count, proc=proc)
        try:
            t_trk8 = time.perf_counter()
            tracker = ShortWindowPlateTracker(max_gap_frames=max(6, 2 * m8_stride), min_iou=0.12, max_center_shift_px=95.0)
            by_f: Dict[int, List[Dict[str, Any]]] = {}
            for it in m8_raw_items:
                by_f.setdefault(int(it["frame_index"]), []).append(it)
            dets_by_track: Dict[str, List[Dict[str, Any]]] = {}
            sid_cut = 0
            cut_set = set(scene_cuts)
            for fi in sorted(by_f.keys()):
                if fi in cut_set:
                    sid_cut += 1
                assigned = tracker.update([x["detection"] for x in by_f[fi]], fi, scene_id=sid_cut)
                for tid, drec in assigned:
                    for cand in by_f[fi]:
                        if cand["detection"].plate_det_id == drec.plate_det_id:
                            dets_by_track.setdefault(tid, []).append(cand)
                            break
            tracker.finalize()
            trk8_ms = (time.perf_counter() - t_trk8) * 1000.0

            t_ev8 = time.perf_counter()
            m8_eval = _evaluate_plate_tracks_two_phase(
                dets_by_track=dets_by_track,
                ocr_calls_budget=m8_retry_ocr,
                frame_w=int(meta.width),
                frame_h=int(meta.height),
                total_frames_hint=int(actual_frame_count or 1),
                primary_ocr=m8_primary_ocr,
                secondary_ocr=m8_secondary_ocr,
                use_conditional_second_ocr=m8_use_2nd_ocr,
                enable_double_line_split=m8_dbl_split,
                allowed_formats=m8_fmt_list,
                allow_ai_lead_crop=m8_ai_lead,
                suite=ocr_suite,
                detector_runtime="onnxruntime",
                source_sha256=sha_before,
                crops_dir=m8_crops_dir,
                m4_motion_events=m8_m4_events,
                cancel_check=cancel_check,
                ocr_early_stop=ocr_early_stop,
                job_t0=t0,
            )
            ocr_calls_total = int(m8_eval["ocr_calls_total"])
            track_results = m8_eval["track_results"]
            m8_withheld = m8_eval["withheld_false_tracks"]
            m8_first_supported_ms = m8_eval.get("first_supported_internal_ms")
            m8_ocr_ms = float(m8_eval["stage_timings"]["track_ocr_ms"])
            m8_m5_m6_ms = float(m8_eval["stage_timings"]["track_m5_m6_ms"])
            m8_art_ms = float(m8_eval["stage_timings"]["track_artifact_write_ms"])
            ev8_ms = (time.perf_counter() - t_ev8) * 1000.0
            if ocr_calls_total >= m8_retry_ocr:
                m8_budget_exhausted.append(f"OCR_CALL_BUDGET_REACHED ({ocr_calls_total}/{m8_retry_ocr})")

            m8_cov = _build_coverage_summary(sf=m8_sf, ef=m8_ef_eff, sample_stride=m8_stride, decoded_indices=m8_decoded, searched_indices=m8_searched, retried_indices=m8_retried, decode_failures=[])
            r_cnt = sum(1 for t in track_results if t["typed_outcome"] == "READABLE_CANDIDATE")
            p_cnt = sum(1 for t in track_results if t["typed_outcome"] == "PARTIAL_OR_CONFLICTING")
            u_cnt = sum(1 for t in track_results if t["typed_outcome"] == "CANDIDATE_FOUND_UNREADABLE")
            m8_goal_out = "NO_CANDIDATE_FOUND" if not track_results else ("READABLE_CANDIDATE" if r_cnt > 0 else ("PARTIAL_OR_CONFLICTING" if p_cnt > 0 else "CANDIDATE_FOUND_UNREADABLE"))
            for t in track_results:
                for sc in t["saved_crops"].values():
                    m8_artifacts.append(sc)
            sha_chk = sha256_file(src)
            m8_payload = {
                "status": "COMPLETED",
                "goal": "find_plates",
                "module": "M8",
                "goal_outcome": m8_goal_out,
                "effective_tier": "lead" if m8_ai_lead else "analysis",
                "effective_determinism": "D1",
                "source_integrity": {
                    "source_path": str(src), "sha256_before": sha_before, "sha256_after": sha_chk,
                    "source_unmodified": sha_before.lower() == sha_chk.lower(),
                    "width": meta.width, "height": meta.height, "codec": meta.codec, "fps": meta.fps, "frame_count": meta.frame_count,
                },
                "coverage": m8_cov,
                "retry_policy": {"mode": m8_retry_policy, "retry_budget_intervals": m8_retry_intervals, "retry_budget_crops": m8_retry_crops, "retry_budget_ocr_calls": m8_retry_ocr, "budget_exhausted_reasons": m8_budget_exhausted, "retries_executed": m8_retry_log},
                "m4_motion_checks": m8_m4_events,
                "summary": {"total_plate_tracks": len(track_results), "readable_candidates": r_cnt, "partial_or_conflicting": p_cnt, "candidate_found_unreadable": u_cnt, "withheld_false_tracks": len(m8_withheld), "detector_inference_calls": m8_det_calls, "m7_guidance_calls": m8_m7_routed, "ocr_inference_calls": ocr_calls_total},
                "stage1_telemetry": {
                    "tracking_ms": round(trk8_ms, 2), "track_eval_ms": round(ev8_ms, 2),
                    "pass1_detector_ms": round(m8_pass1_det_ms, 2), "pass2_detector_ms": round(m8_pass2_det_ms, 2),
                    "timeline_budget_audit": m8_eval["timeline_budget_audit"],
                    "decoder_counters": {"probe_decodes": 0, "first_pass_decodes": first_pass_decodes, "retry_decodes_from_source": retry_decodes_from_source, "retry_cache_hits": retry_cache_hits_m8},
                },
                "root_cause_breakdown": {
                    "m7_vehicle_frames_with_zero_pass1_plates": len(m8_missed_frames), "track_gap_frames_detected": len(m8_gap_frames),
                    "tiny_noise_rejected_count": len(m8_tiny_rejected), "ambiguous_vehicle_overlap_count": m8_ambig_overlap,
                    "non_indian_script_tracks": sum(1 for t in track_results if t["failure_classification"] == "NON_INDIAN_SCRIPT_DETECTED"),
                    "ocr_disagreement_tracks": sum(1 for t in track_results if t["failure_classification"] == "OCR_DISAGREEMENT_OR_AMBIGUOUS_GLYPHS"),
                    "insufficient_detail_tracks": sum(1 for t in track_results if t["failure_classification"] == "INSUFFICIENT_PIXEL_DETAIL"),
                },
                "observations": track_results,
                "withheld_false_tracks": m8_withheld[:30],
                "rejected_tiny_detections": m8_tiny_rejected[:30],
            }
            t_art_m80 = time.perf_counter()
            m8_json = out_dir / "plates_goal_results.json"
            m8_json.write_text(json.dumps(m8_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            m8_artifacts.append({"role": "M8_GOAL_JSON", "path": str(m8_json), "url": _safe_url_under_artifacts(m8_json), "sha256": sha256_file(m8_json), "size_bytes": m8_json.stat().st_size})
            m8_csv = out_dir / "plates_goal_results.csv"
            with open(m8_csv, "w", newline="", encoding="utf-8") as cf:
                cw = csv.writer(cf)
                cw.writerow(["track_id", "typed_outcome", "status", "failure_classification", "top_candidate_text", "raw_ocr_text", "native_text_unverified", "calibrated_confidence", "winning_route", "best_frame", "best_pts_us", "m7_vehicle_track"])
                for t in track_results:
                    cw.writerow([t["local_plate_track_id"], t["typed_outcome"], t["status"], t["failure_classification"], t["top_candidate_text"], t["raw_ocr_text"], t.get("native_text_unverified") or "", t["calibrated_confidence"], t["winning_route"], t["best_source_frame_index"], t.get("best_source_pts_us"), t.get("associated_m7_vehicle_track_id") or ""])
            m8_artifacts.append({"role": "M8_GOAL_CSV", "path": str(m8_csv), "url": _safe_url_under_artifacts(m8_csv), "sha256": sha256_file(m8_csv), "size_bytes": m8_csv.stat().st_size})
            m8_payload["artifacts"] = m8_artifacts
            m8_art_ms += (time.perf_counter() - t_art_m80) * 1000.0
        except Exception as exc:
            if _is_cancel_exc(exc, cancel_check):
                raise
            m8_failed = f"M8 finalization failure: {exc}"
            m8_artifacts = []

    if m8_failed:
        m8_payload = {
            "status": "FAILED",
            "goal": "find_plates",
            "module": "M8",
            "goal_outcome": "FAILED",
            "error": m8_failed,
            "coverage": _build_coverage_summary(sf=m8_sf, ef=m8_ef_eff, sample_stride=m8_stride, decoded_indices=m8_decoded, searched_indices=m8_searched, retried_indices=m8_retried, decode_failures=[]),
            "artifacts": [],
        }

    # Finalize M9 branch payload (fault-isolated)
    m9_payload: Dict[str, Any]
    m9_artifacts: List[Dict[str, Any]] = []
    trk9_ms = 0.0
    mf9_ms = 0.0
    rest9_ms = 0.0
    m9_art_ms = 0.0
    m9_first_supported_ms: Optional[float] = None
    if not m9_failed:
        _emit_job_progress(progress_cb, stage="Tracking & conservative face restoration (M9)", pct=86.0, frames_done=actual_frame_count, frames_total=actual_frame_count, proc=proc)
        try:
            t_trk9 = time.perf_counter()
            _assign_spatial_tracks(m9_raw_items, max_missed_frames=max(12, 3 * m9_stride))
            f_tracks: Dict[str, List[Dict[str, Any]]] = {}
            for it in m9_raw_items:
                f_tracks.setdefault(it["local_face_track_id"], []).append(it)
            trk9_ms = (time.perf_counter() - t_trk9) * 1000.0

            base_cfg = _resolve_effective_config(M9AnalysisConfig(
                restoration_mode=m9_rest_mode, detector_id=m9_primary_det,
                enable_gfpgan=m9_gfpgan, gfpgan_blend=m9_gfpgan_blend,
                enable_codeformer=m9_codeformer, codeformer_fidelity=m9_cf_fid,
                enable_multiframe_fusion=m9_mf, watermark_lead_exports=m9_wm,
                sample_stride=m9_stride, roi_box_xyxy=m9_roi,
            ))
            m9_fin = _finalize_m9_face_tracks(
                f_tracks=f_tracks,
                base_cfg=base_cfg,
                scene_cuts=scene_cuts,
                m9_mf=m9_mf,
                crops_dir=m9_crops_dir,
                m4_motion_events=m9_m4_events,
                sha_before=sha_before,
                cancel_check=cancel_check,
                job_t0=t0,
            )
            f_results = m9_fin["track_results"]
            m9_rejected_fps = m9_fin["rejected_false_positive_tracks"]
            m9_artifacts = m9_fin["artifacts"]
            m9_first_supported_ms = m9_fin.get("first_supported_internal_ms")
            mf9_ms = float(m9_fin["stage_timings"]["track_multiframe_ms"])
            rest9_ms = float(m9_fin["stage_timings"]["track_restoration_ms"])
            m9_art_ms = float(m9_fin["stage_timings"]["track_artifact_write_ms"])

            m9_cov = _build_coverage_summary(sf=m9_sf, ef=m9_ef_eff, sample_stride=m9_stride, decoded_indices=m9_decoded, searched_indices=m9_searched, retried_indices=m9_retried, decode_failures=[])
            u9_cnt = sum(1 for t in f_results if t["typed_outcome"] == "DETECTED_USABLE_FACE")
            i9_cnt = sum(1 for t in f_results if t["typed_outcome"] == "INSUFFICIENT_SOURCE_DETAIL")
            unc9_cnt = sum(1 for t in f_results if t["typed_outcome"] == "UNCERTAIN_FACE_CANDIDATE")
            m9_goal_out = "NO_CANDIDATE_FOUND" if not f_results else ("DETECTED_USABLE_FACES" if u9_cnt > 0 else "INSUFFICIENT_SOURCE_DETAIL")
            has_lead = any(v.get("tier") == "lead" for t in f_results for v in t["saved_variants"].values())
            sha_chk9 = sha256_file(src)
            m9_payload = {
                "status": "COMPLETED",
                "goal": "find_faces",
                "module": "M9",
                "biometric_identity_enabled": False,
                "goal_outcome": m9_goal_out,
                "effective_tier": "lead" if has_lead else "evidentiary",
                "effective_determinism": "D2" if has_lead else "D1",
                "source_integrity": {
                    "source_path": str(src), "sha256_before": sha_before, "sha256_after": sha_chk9,
                    "source_unmodified": sha_before.lower() == sha_chk9.lower(),
                    "width": meta.width, "height": meta.height, "codec": meta.codec, "fps": meta.fps, "frame_count": meta.frame_count,
                },
                "coverage": m9_cov,
                "retry_policy": {"mode": m9_retry_policy, "retry_budget_intervals": m9_retry_intervals, "retry_budget_crops": m9_retry_crops, "budget_exhausted_reasons": m9_budget_exhausted, "retries_executed": m9_retry_log},
                "m4_motion_checks": m9_m4_events,
                "summary": {"total_face_tracks": len(f_results), "usable_face_tracks": u9_cnt, "insufficient_detail_tracks": i9_cnt, "uncertain_face_tracks": unc9_cnt, "false_positive_tracks_withheld": len(m9_rejected_fps), "m7_person_frames_missed_by_pass1": len(m9_missed_frames), "detector_inference_calls": m9_det_calls, "m7_guidance_calls": m9_m7_routed},
                "stage1_telemetry": {
                    "tracking_ms": round(trk9_ms, 2), "track_multiframe_ms": round(mf9_ms, 2), "track_restoration_ms": round(rest9_ms, 2),
                    "pass1_detector_ms": round(m9_pass1_det_ms, 2), "pass2_detector_ms": round(m9_pass2_det_ms, 2),
                    "decoder_counters": {"probe_decodes": 0, "first_pass_decodes": first_pass_decodes, "retry_decodes_from_source": retry_decodes_from_source, "retry_cache_hits": retry_cache_hits_m9},
                },
                "observations": f_results,
                "rejected_false_positive_tracks": m9_rejected_fps[:30],
            }
            t_art_m90 = time.perf_counter()
            m9_json = out_dir / "faces_goal_results.json"
            m9_json.write_text(json.dumps(m9_payload, indent=2), encoding="utf-8")
            m9_artifacts.append({"role": "M9_GOAL_JSON", "path": str(m9_json), "url": _safe_url_under_artifacts(m9_json), "sha256": sha256_file(m9_json), "size_bytes": m9_json.stat().st_size})
            m9_csv = out_dir / "faces_goal_results.csv"
            with open(m9_csv, "w", newline="", encoding="utf-8") as cf:
                cw = csv.writer(cf)
                cw.writerow(["track_id", "typed_outcome", "detector_id", "best_frame", "best_pts_us", "bbox", "quality_verdict", "multiframe_applied"])
                for t in f_results:
                    cw.writerow([t["local_face_track_id"], t["typed_outcome"], t["detector_id"], t["best_source_frame_index"], t.get("best_source_pts_us"), t["best_bbox_xyxy"], t["quality_indicators"]["usability_verdict"], t["multiframe_fusion"]["applied"]])
            m9_artifacts.append({"role": "M9_GOAL_CSV", "path": str(m9_csv), "url": _safe_url_under_artifacts(m9_csv), "sha256": sha256_file(m9_csv), "size_bytes": m9_csv.stat().st_size})
            m9_payload["artifacts"] = m9_artifacts
            m9_art_ms += (time.perf_counter() - t_art_m90) * 1000.0
        except Exception as exc:
            if _is_cancel_exc(exc, cancel_check):
                raise
            m9_failed = f"M9 finalization failure: {exc}"
            m9_artifacts = []

    if m9_failed:
        m9_payload = {
            "status": "FAILED",
            "goal": "find_faces",
            "module": "M9",
            "goal_outcome": "FAILED",
            "error": m9_failed,
            "coverage": _build_coverage_summary(sf=m9_sf, ef=m9_ef_eff, sample_stride=m9_stride, decoded_indices=m9_decoded, searched_indices=m9_searched, retried_indices=m9_retried, decode_failures=[]),
            "artifacts": [],
        }

    if m8_failed and m9_failed:
        raise RuntimeError(f"Both branches failed in combined job: M8={m8_failed}; M9={m9_failed}")

    sha_after = sha256_file(src)
    if sha_after.lower() != sha_before.lower():
        raise ValueError("Source SHA-256 changed during combined processing")

    combined_status = "PARTIAL_FAILURE" if (m8_failed or m9_failed) else "COMPLETED"
    partial_reason = f"M8 failed: {m8_failed}" if m8_failed else (f"M9 failed: {m9_failed}" if m9_failed else None)
    eff_tier = "lead" if (m8_payload.get("effective_tier") == "lead" or m9_payload.get("effective_tier") == "lead") else "evidentiary"
    eff_det = "D2" if (m9_payload.get("effective_determinism") == "D2") else "D1"

    total_actual_m7 = shared_joint_m7_calls + m8_only_m7_calls + m9_only_m7_calls
    first_supp_vals = [v for v in (m8_first_supported_ms, m9_first_supported_ms) if v is not None]
    first_supported_result_internal_ms = min(first_supp_vals) if first_supp_vals else None
    comb_art_t0 = time.perf_counter()
    combined_artifacts = list(m8_artifacts) + list(m9_artifacts)

    combined_payload: Dict[str, Any] = {
        "goal": "find_faces_and_plates",
        "module": "M8_M9",
        "combined_status": combined_status,
        "partial_failure_reason": partial_reason,
        "branch_statuses": {"m8": m8_payload["status"], "m9": m9_payload["status"]},
        "effective_tier": eff_tier,
        "effective_determinism": eff_det,
        "optimization_flags": {
            "adaptive_quiet_schedule": bool(use_adaptive_schedule),
            "adaptive_quiet_schedule_requested": bool(adaptive_quiet_schedule),
            "pass2_sparse_seek": bool(pass2_sparse_seek),
            "ocr_early_stop": bool(ocr_early_stop),
        },
        "source_integrity": {
            "source_path": str(src),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": sha_before.lower() == sha_after.lower(),
            "width": meta.width,
            "height": meta.height,
            "codec": meta.codec,
            "fps": meta.fps,
            "frame_count": actual_frame_count,
            "header_frame_count": hdr_frame_count,
            "header_frame_count_missing_or_zero": hdr_frame_count <= 0,
            "is_vfr_candidate": meta.is_vfr_candidate,
            "duration_sec": meta.duration_sec,
        },
        "coverage": _build_coverage_summary(
            sf=common_sf,
            ef=max(m8_ef_eff, m9_ef_eff),
            sample_stride=min(m8_stride, m9_stride),
            decoded_indices=list(range(common_sf, max(m8_ef_eff, m9_ef_eff) + 1)) if actual_frame_count > 0 else [],
            searched_indices=sorted(set(m8_searched) | set(m9_searched)),
            retried_indices=sorted(set(m8_retried) | set(m9_retried)),
            decode_failures=[],
        ),
        "shared_execution": {
            "decode_counters": {
                "probe_decodes": 0,
                "first_pass_decodes": first_pass_decodes,
                "retry_decodes_from_source": retry_decodes_from_source,
                "retry_cache_hits_m8": retry_cache_hits_m8,
                "retry_cache_hits_m9": retry_cache_hits_m9,
                "retry_shared_m8_m9_requests": shared_m8_m9_requests,
                "total_source_frame_decodes": first_pass_decodes + retry_decodes_from_source,
            },
            "pass2_seek_stats": pass2_seek_stats,
            "adaptive_schedule": {
                "enabled": bool(use_adaptive_schedule),
                "heartbeat_stride": heartbeat_stride if use_adaptive_schedule else min(m8_stride, m9_stride),
                "frames_decoded": first_pass_decodes,
                "frames_screened_cheaply": frames_screened_cheaply,
                "frames_searched_m7": len(m7_searched_indices),
                "frames_searched_m8": len(m8_searched),
                "frames_searched_m9": len(m9_searched),
                "frames_revisited_from_buffer_m8": revisited_buf_m8,
                "frames_revisited_from_buffer_m9": revisited_buf_m9,
                "frames_revisited_pass2_m8": len(m8_retried),
                "frames_revisited_pass2_m9": len(m9_retried),
                "skipped_quiet_m7_count": len(skipped_m7_indices),
                "skipped_quiet_m8_count": len(skipped_m8_indices),
                "skipped_quiet_m9_count": len(skipped_m9_indices),
                "skipped_quiet_intervals_m7": _collapse_intervals(skipped_m7_indices)[:40],
                "skipped_quiet_intervals_m8": _collapse_intervals(skipped_m8_indices)[:40],
                "skipped_quiet_intervals_m9": _collapse_intervals(skipped_m9_indices)[:40],
            },
            "m7_inference": {
                "shared_joint_m7_calls": shared_joint_m7_calls,
                "m8_only_m7_calls": m8_only_m7_calls,
                "m9_only_m7_calls": m9_only_m7_calls,
                "total_actual_m7_calls": total_actual_m7,
                "m8_routed_frames": m8_m7_routed,
                "m9_routed_frames": m9_m7_routed,
                "unshared_reasons": sorted(m7_unshared_reasons),
            },
            "stage_timings_ms": {
                "probe_header_ms": round(probe_header_ms, 2),
                "model_init_ms": round(model_init_ms, 2),
                "pass1_decode_ms": round(pass1_decode_ms, 2),
                "pass1_activity_screen_ms": round(pass1_activity_screen_ms, 2),
                "shared_m7_ms": round(shared_m7_ms, 2),
                "m8_only_m7_ms": round(max(0.0, m8_m7_ms - shared_m7_ms), 2),
                "m9_only_m7_ms": round(max(0.0, m9_m7_ms - shared_m7_ms), 2),
                "total_m7_ms": round(shared_m7_ms + max(0.0, m8_m7_ms - shared_m7_ms) + max(0.0, m9_m7_ms - shared_m7_ms), 2),
                "m8_detection_ms": round(m8_pass1_det_ms + m8_pass2_det_ms, 2),
                "m8_crop_quality_ms": round(m8_pass1_cq_ms + m8_pass2_cq_ms, 2),
                "m9_detection_ms": round(m9_pass1_det_ms + m9_pass2_det_ms, 2),
                "m9_align_quality_ms": round(m9_pass1_aq_ms + m9_pass2_aq_ms, 2),
                "shared_m4_ms": round(shared_m4_ms, 2),
                "pass2_decode_ms": round(pass2_decode_ms, 2),
                "ocr_ms": round(m8_ocr_ms, 2),
                "m5_m6_restoration_ms": round(m8_m5_m6_ms, 2),
                "face_restoration_ms": round(mf9_ms + rest9_ms, 2),
                "artifact_publication_ms": 0.0,
                "first_candidate_detected_internal_ms": first_candidate_detected_internal_ms,
                "first_supported_result_internal_ms": first_supported_result_internal_ms,
                "m8_first_supported_internal_ms": m8_first_supported_ms,
                "m9_first_supported_internal_ms": m9_first_supported_ms,
                "total_wall_ms": 0.0,
            },
            "peak_rss_mb": _process_peak_mb(proc),
            "elapsed_sec": 0.0,
        },
        "m8_result": m8_payload,
        "m9_result": m9_payload,
    }

    comb_json = out_dir / "combined_goal_results.json"
    comb_json.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    combined_artifacts.append({
        "role": "M8_M9_COMBINED_JSON",
        "path": str(comb_json),
        "url": _safe_url_under_artifacts(comb_json),
        "sha256": sha256_file(comb_json),
        "size_bytes": comb_json.stat().st_size,
    })
    comb_art_ms = (time.perf_counter() - comb_art_t0) * 1000.0
    total_art_pub_ms = round(m8_art_ms + m9_art_ms + comb_art_ms, 2)
    combined_payload["shared_execution"]["stage_timings_ms"]["artifact_publication_ms"] = total_art_pub_ms
    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    combined_payload["shared_execution"]["stage_timings_ms"]["total_wall_ms"] = round(total_wall_ms, 2)
    combined_payload["shared_execution"]["elapsed_sec"] = round(total_wall_ms / 1000.0, 3)
    # Re-write combined JSON with exact final artifact_publication_ms & total_wall_ms and update SHA-256
    comb_json.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    combined_artifacts[-1]["sha256"] = sha256_file(comb_json)
    combined_artifacts[-1]["size_bytes"] = comb_json.stat().st_size
    combined_payload["artifacts"] = combined_artifacts
    combined_payload["frames_processed"] = first_pass_decodes
    combined_payload["frames_total"] = max(1, actual_frame_count - common_sf)
    return combined_payload
