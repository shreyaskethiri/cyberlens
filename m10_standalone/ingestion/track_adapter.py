"""M7 track ingestion, strict vehicle-only gating, quality scoring, and crop extraction."""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from m10_standalone.clock.synchronizer import recording_local_time_for_frame, track_global_window
from m10_standalone.core.types import (
    CameraRecord,
    LocalVehicleTrackRecord,
    M10PersonBookmark,
    M10Profile,
    RecordingRecord,
    VehicleObservationSample,
    VehicleQualityReport,
)
from m10_standalone.ingestion.color_norm import assess_color_reliability, conservative_color_normalize


VEHICLE_CLASSES = {
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "van",
    "suv",
    "auto_rickshaw",
    "pickup",
    "vehicle",
}

PERSON_CLASSES = {"person", "pedestrian", "face", "man", "woman"}

PROFILE_MAX_OBSERVATIONS: Dict[M10Profile, int] = {
    "fast": 1,
    "balanced": 3,
    "maximum_recovery": 5,
}


def select_diverse_topk_samples(
    scored_samples: List[Tuple[float, VehicleObservationSample]],
    max_obs: int,
    start_frame: int,
    end_frame: int,
) -> List[VehicleObservationSample]:
    """Select top-K sharpest crops spread across early/mid/late track segments so near-identical frames aren't over-weighted."""
    if not scored_samples:
        return []
    if max_obs <= 1 or len(scored_samples) == 1:
        return [max(scored_samples, key=lambda x: x[0])[1]]

    ordered_desc = sorted(scored_samples, key=lambda x: -x[0])
    span = max(1, end_frame - start_frame)
    n_bins = min(max_obs, 3)
    selected: List[VehicleObservationSample] = []
    used_ids: set[str] = set()
    used_frames: List[int] = []

    # Pass 1: Pick highest quality observation per temporal segment bin
    for b in range(n_bins):
        b_lo = start_frame + (span * b) / n_bins
        b_hi = start_frame + (span * (b + 1)) / n_bins + (1.0 if b == n_bins - 1 else 0.0)
        for _sc, smp in ordered_desc:
            if b_lo <= smp.frame_index <= b_hi and smp.observation_id not in used_ids:
                selected.append(smp)
                used_ids.add(smp.observation_id)
                used_frames.append(smp.frame_index)
                break

    # Pass 2: Fill remaining slots up to max_obs with >= 3 frame separation preference
    for _sc, smp in ordered_desc:
        if len(selected) >= max_obs:
            break
        if smp.observation_id in used_ids:
            continue
        if used_frames and any(abs(smp.frame_index - uf) < 3 for uf in used_frames) and len(ordered_desc) > max_obs:
            continue
        selected.append(smp)
        used_ids.add(smp.observation_id)
        used_frames.append(smp.frame_index)

    for _sc, smp in ordered_desc:
        if len(selected) >= max_obs:
            break
        if smp.observation_id not in used_ids:
            selected.append(smp)
            used_ids.add(smp.observation_id)
    return selected


def quality_from_bgr_crop(
    bgr_crop: np.ndarray,
    det_score: float = 0.75,
    occlusion_iou: float = 0.0,
) -> VehicleQualityReport:
    """Compute honest objective quality metrics for a cropped vehicle ROI."""
    if bgr_crop is None or bgr_crop.size == 0:
        return VehicleQualityReport(
            width_px=0,
            height_px=0,
            area_px=0,
            laplacian_sharpness=0.0,
            motion_blur_score=1.0,
            underexposed_fraction=1.0,
            overexposed_fraction=0.0,
            detection_score=det_score,
            occlusion_iou_max=occlusion_iou,
            color_reliability=0.0,
            composite_quality_score=0.0,
            quality_grade="POOR_REJECTED",
            warnings=["empty_crop"],
        )

    h, w = bgr_crop.shape[:2]
    area = int(h * w)
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var()) if lap.size else 0.0

    # Simple directional gradient ratio as a motion-blur heuristic
    gx = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))))
    gy = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))))
    grad_energy = 0.5 * (gx + gy)
    motion_blur = float(np.clip(1.0 - (grad_energy / 28.0), 0.0, 1.0))

    under_frac = float(np.mean(gray < 28))
    over_frac = float(np.mean(gray > 235))
    color_rel, color_warns = assess_color_reliability(bgr_crop)

    warnings = list(color_warns)
    min_dim = min(h, w)
    if min_dim < 24:
        warnings.append("very_small_vehicle_crop")
    if lap_var < 25.0:
        warnings.append("low_sharpness_or_motion_blur")
    if occlusion_iou > 0.45:
        warnings.append("significant_box_overlap")

    # Composite quality score bounded in [0, 1]
    size_term = float(np.clip(min_dim / 96.0, 0.0, 1.0))
    sharp_term = float(np.clip(lap_var / 180.0, 0.0, 1.0))
    exposure_penalty = 0.4 * max(0.0, under_frac - 0.35) + 0.4 * max(0.0, over_frac - 0.35)
    occ_penalty = 0.35 * occlusion_iou
    comp = (
        0.30 * size_term
        + 0.30 * sharp_term
        + 0.25 * float(np.clip(det_score, 0.0, 1.0))
        + 0.15 * color_rel
        - exposure_penalty
        - occ_penalty
    )
    comp = float(np.clip(comp, 0.0, 1.0))

    if min_dim < 18 or area < 350 or (lap_var < 12.0 and det_score < 0.35):
        grade = "POOR_REJECTED"
    elif comp >= 0.55 and min_dim >= 42 and lap_var >= 40.0:
        grade = "GOOD"
    else:
        grade = "USABLE_DEGRADED"

    return VehicleQualityReport(
        width_px=w,
        height_px=h,
        area_px=area,
        laplacian_sharpness=round(lap_var, 2),
        motion_blur_score=round(motion_blur, 4),
        underexposed_fraction=round(under_frac, 4),
        overexposed_fraction=round(over_frac, 4),
        detection_score=round(float(det_score), 4),
        occlusion_iou_max=round(float(occlusion_iou), 4),
        color_reliability=color_rel,
        composite_quality_score=round(comp, 4),
        quality_grade=grade,
        warnings=warnings,
    )


def _crop_bgr(frame_bgr: np.ndarray, bbox_xyxy: List[float], pad_frac: float = 0.05) -> Optional[np.ndarray]:
    if frame_bgr is None or len(bbox_xyxy) != 4:
        return None
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_frac
    py = bh * pad_frac
    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(fw, int(round(x2 + px)))
    iy2 = min(fh, int(round(y2 + py)))
    if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
        return None
    return frame_bgr[iy1:iy2, ix1:ix2].copy()


def _encode_jpeg_b64(bgr: np.ndarray, max_dim: int = 256) -> Optional[str]:
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / (area_a + area_b - inter + 1e-9))


def _load_or_run_m7(
    recording: RecordingRecord,
    work_dir: Path,
    precomputed_m7_result: Optional[Dict[str, Any]] = None,
    sample_stride: int = 2,
    detector_id: str = "yolox_s",
    conf_threshold: float = 0.30,
) -> Dict[str, Any]:
    if precomputed_m7_result is not None:
        return precomputed_m7_result

    from m7_standalone.integration.adapter import M7DetectionConfig, M7StandaloneAdapter, M7StreamInput

    m7_out = work_dir / "m7_ingest_tmp" / recording.recording_id
    m7_out.mkdir(parents=True, exist_ok=True)
    adapter = M7StandaloneAdapter()
    cfg = M7DetectionConfig(
        model_id=detector_id,
        conf_threshold=conf_threshold,
        sample_stride=max(1, int(sample_stride)),
        motion_method="none",
        flow_method="none",
    )
    stream = M7StreamInput(
        source_path=recording.file_path,
        output_dir=str(m7_out),
        evidence_id=recording.workbench_evidence_id or recording.recording_id,
        expected_source_sha256=recording.source_sha256,
        sample_stride=max(1, int(sample_stride)),
        source_artifact_tier=recording.source_artifact_tier,
        export_formats=[],
    )
    res = adapter.process_video_stream(stream, cfg)
    return res.model_dump()


def ingest_m7_tracks_for_recording(
    case_id: str,
    camera: CameraRecord,
    recording: RecordingRecord,
    crop_cache_dir: Path,
    profile: M10Profile = "balanced",
    precomputed_m7_result: Optional[Dict[str, Any]] = None,
    sample_stride: int = 2,
    detector_id: str = "yolox_s",
    conf_threshold: float = 0.30,
) -> Tuple[List[LocalVehicleTrackRecord], List[M10PersonBookmark], Dict[str, Any]]:
    """Consume M7 tracks for a single camera recording.

    - Vehicles -> `LocalVehicleTrackRecord` with quality-scored raw + color-normalized crops.
    - Persons -> strictly blocked from Re-ID; emitted as camera-local `M10PersonBookmark` alerts only.
    """
    m7_data = _load_or_run_m7(
        recording=recording,
        work_dir=crop_cache_dir,
        precomputed_m7_result=precomputed_m7_result,
        sample_stride=sample_stride,
        detector_id=detector_id,
        conf_threshold=conf_threshold,
    )

    raw_tracks = m7_data.get("tracks") or []
    max_obs = PROFILE_MAX_OBSERVATIONS.get(profile, 3)

    # Index all per-frame boxes so we can compute same-frame occlusion IoU honestly
    boxes_by_frame: Dict[int, List[Tuple[int, List[float]]]] = {}
    for tr in raw_tracks:
        tid = int(tr.get("track_id", -1))
        for obs in tr.get("observations") or []:
            if obs.get("is_predicted"):
                continue
            fi = int(obs["frame_index"])
            boxes_by_frame.setdefault(fi, []).append((tid, list(obs["bbox_xyxy"])))

    vehicle_tracks_raw: List[Dict[str, Any]] = []
    person_bookmarks: List[M10PersonBookmark] = []
    needed_frames: set[int] = set()

    for tr in raw_tracks:
        cls_name = str(tr.get("class_name", "")).lower().strip()
        tid = int(tr.get("track_id", -1))
        obs_list = [o for o in (tr.get("observations") or []) if not o.get("is_predicted")]
        if not obs_list:
            continue

        if cls_name in PERSON_CLASSES:
            # Strict non-biometric handling: recording-local bookmark only, NEVER Re-ID
            mid_obs = obs_list[len(obs_list) // 2]
            fi = int(mid_obs["frame_index"])
            twin = track_global_window(recording, camera.clock_config, fi, fi)
            person_bookmarks.append(
                M10PersonBookmark(
                    bookmark_id=f"pbm_{recording.recording_id}_trk{tid}",
                    case_id=case_id,
                    camera_id=camera.camera_id,
                    recording_id=recording.recording_id,
                    frame_index=fi,
                    local_track_id=tid,
                    global_time_s=twin["global_start_s"],
                    global_time_iso=twin["global_start_iso"],
                    bbox_xyxy=list(mid_obs["bbox_xyxy"]),
                    note=(
                        f"Camera-local M7 person track #{tid} ({len(obs_list)} obs). "
                        "Automated cross-camera person Re-ID is disabled by forensic policy."
                    ),
                    created_by="m7_local_ingest_non_biometric",
                )
            )
            continue

        if cls_name not in VEHICLE_CLASSES:
            continue

        # Select evenly spread candidate frames across the track so we capture sharpest non-duplicate views
        # First sample up to min(len, max(max_obs * 4, 12)) candidate frames from video, score quality, then pick top max_obs
        step = max(1, len(obs_list) // max(max_obs * 4, 10))
        candidate_obs = obs_list[::step]
        if obs_list[-1] not in candidate_obs:
            candidate_obs.append(obs_list[-1])
        for co in candidate_obs:
            needed_frames.add(int(co["frame_index"]))

        vehicle_tracks_raw.append(
            {
                "raw": tr,
                "candidate_obs": candidate_obs,
            }
        )

    # Index tracks and needed frames first, then stream video frame-by-frame without buffering full frames in RAM
    crop_cache_dir.mkdir(parents=True, exist_ok=True)
    obs_by_frame: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    track_meta_by_idx: List[Dict[str, Any]] = []
    for idx_v, entry in enumerate(vehicle_tracks_raw):
        tr = entry["raw"]
        tid = int(tr["track_id"])
        global_uid = f"{case_id}::{camera.camera_id}::{recording.recording_id}::trk_{tid}"
        trk_dir = crop_cache_dir / hashlib.sha1(global_uid.encode("utf-8")).hexdigest()[:16]
        trk_dir.mkdir(parents=True, exist_ok=True)
        track_meta_by_idx.append({
            "raw": tr,
            "tid": tid,
            "cls_name": str(tr.get("class_name", "vehicle")).lower(),
            "global_uid": global_uid,
            "trk_dir": trk_dir,
            "scored_samples": [],
            "rejected_count": 0,
            "total_candidates": len(entry["candidate_obs"]),
        })
        for obs in entry["candidate_obs"]:
            obs_by_frame.setdefault(int(obs["frame_index"]), []).append((idx_v, obs))

    if needed_frames:
        cap = cv2.VideoCapture(recording.file_path)
        if cap.isOpened():
            max_needed = max(needed_frames)
            fidx = 0
            while fidx <= max_needed:
                ret, frame_bgr = cap.read()
                if not ret:
                    break
                if fidx in obs_by_frame:
                    for idx_v, obs in obs_by_frame[fidx]:
                        tmeta = track_meta_by_idx[idx_v]
                        tid = tmeta["tid"]
                        bbox = list(obs["bbox_xyxy"])
                        crop_bgr = _crop_bgr(frame_bgr, bbox)
                        if crop_bgr is None:
                            continue
                        max_occ_iou = 0.0
                        for other_tid, other_box in boxes_by_frame.get(fidx, []):
                            if other_tid != tid:
                                max_occ_iou = max(max_occ_iou, _bbox_iou(bbox, other_box))
                        det_sc = float(obs.get("raw_score") or tmeta["raw"].get("mean_raw_score") or 0.5)
                        qrep = quality_from_bgr_crop(crop_bgr, det_score=det_sc, occlusion_iou=max_occ_iou)
                        if qrep.quality_grade == "POOR_REJECTED" and tmeta["total_candidates"] > 1:
                            tmeta["rejected_count"] += 1
                            continue

                        norm_bgr, _norm_meta = conservative_color_normalize(crop_bgr)
                        raw_path = tmeta["trk_dir"] / f"f{fidx:06d}_raw.png"
                        norm_path = tmeta["trk_dir"] / f"f{fidx:06d}_norm.png"
                        cv2.imwrite(str(raw_path), crop_bgr)
                        cv2.imwrite(str(norm_path), norm_bgr)

                        rel_s = recording_local_time_for_frame(recording, fidx)
                        raw_epoch = (recording.recording_start_epoch_s + rel_s) if recording.recording_start_epoch_s is not None else None
                        sample_win = track_global_window(recording, camera.clock_config, fidx, fidx)

                        sample = VehicleObservationSample(
                            observation_id=f"obs_{uuid.uuid4().hex[:10]}",
                            frame_index=fidx,
                            pts_us=obs.get("pts_us"),
                            local_time_s=round(raw_epoch if raw_epoch is not None else rel_s, 4),
                            global_time_s=sample_win["global_start_s"],
                            global_time_iso=sample_win["global_start_iso"],
                            bbox_xyxy=[round(float(x), 2) for x in bbox],
                            raw_crop_path=str(raw_path),
                            norm_crop_path=str(norm_path),
                            thumb_b64=_encode_jpeg_b64(crop_bgr),
                            quality=qrep,
                            selected_for_reid=True,
                        )
                        tmeta["scored_samples"].append((qrep.composite_quality_score, sample))
                fidx += 1
            cap.release()

    ingested_tracks: List[LocalVehicleTrackRecord] = []
    for tmeta in track_meta_by_idx:
        tr = tmeta["raw"]
        tid = tmeta["tid"]
        cls_name = tmeta["cls_name"]
        global_uid = tmeta["global_uid"]
        scored_samples = tmeta["scored_samples"]
        rejected_count = tmeta["rejected_count"]

        if not scored_samples:
            continue
        first_fi = min(s.frame_index for _, s in scored_samples)
        last_fi = max(s.frame_index for _, s in scored_samples)
        selected = select_diverse_topk_samples(scored_samples, max_obs=max_obs, start_frame=first_fi, end_frame=last_fi)
        if not selected:
            continue

        start_f = int(tr.get("start_frame", selected[0].frame_index))
        end_f = int(tr.get("end_frame", selected[-1].frame_index))
        twin = track_global_window(recording, camera.clock_config, start_f, end_f)
        rep = selected[0]

        warnings: List[str] = []
        if not twin["timing_known"]:
            warnings.append("timing_unknown_or_unsynchronized")
        if rejected_count > 0:
            warnings.append(f"filtered_{rejected_count}_poor_quality_frames")
        if recording.source_artifact_tier == "lead":
            warnings.append("derived_from_lead_ai_enhanced_footage")

        ingested_tracks.append(
            LocalVehicleTrackRecord(
                global_track_uid=global_uid,
                case_id=case_id,
                camera_id=camera.camera_id,
                camera_name=camera.name,
                recording_id=recording.recording_id,
                local_track_id=tid,
                class_name=cls_name,
                start_frame=start_f,
                end_frame=end_f,
                observed_count=int(tr.get("observed_count", len(selected))),
                mean_detection_score=round(float(tr.get("mean_raw_score", 0.5)), 4),
                local_start_s=twin["local_start_s"],
                local_end_s=twin["local_end_s"],
                global_start_s=twin["global_start_s"],
                global_end_s=twin["global_end_s"],
                global_start_iso=twin["global_start_iso"],
                global_end_iso=twin["global_end_iso"],
                global_start_ist=twin.get("global_start_ist"),
                global_end_ist=twin.get("global_end_ist"),
                timing_known=twin["timing_known"],
                timing_uncertainty_seconds=twin["uncertainty_seconds"],
                source_artifact_tier=recording.source_artifact_tier,
                source_classification="ai_reconstructed_input_analysis" if recording.source_artifact_tier == "lead" else "neural_analysis",
                representative_crop_path=rep.raw_crop_path,
                representative_norm_crop_path=rep.norm_crop_path,
                representative_thumb_b64=rep.thumb_b64,
                observations=sorted(selected, key=lambda o: o.frame_index),
                warnings=warnings,
            )
        )

    summary = {
        "recording_id": recording.recording_id,
        "camera_id": camera.camera_id,
        "raw_m7_track_count": len(raw_tracks),
        "ingested_vehicle_tracks": len(ingested_tracks),
        "person_local_bookmarks": len(person_bookmarks),
        "biometric_reid_blocked": True,
    }
    return ingested_tracks, person_bookmarks, summary
