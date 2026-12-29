"""Explainable Object-Region Quality Scoring & Best-Frame Extraction for Downstream M6/M8/M9."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import cv2
import numpy as np

from m7_standalone.core.types import BestFrameCandidate, ObjectQualityMetrics, TrackRecord
from m7_standalone.core.validation import bbox_iou_xyxy, compute_array_sha256, compute_file_sha256


def measure_object_crop_quality(
    crop_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    detection_score: float,
    *,
    occlusion_iou_max: float = 0.0,
    bbox_stability: float = 1.0,
    motion_speed_px: float = 0.0,
    seg_completeness: Optional[float] = None,
    min_height_px: int = 20,
) -> ObjectQualityMetrics:
    """Measure independent quality signals per object crop with zero accuracy fabrication."""
    h, w = crop_bgr.shape[:2] if crop_bgr.size > 0 else (0, 0)
    area = int(h * w)
    if h < 4 or w < 4:
        return ObjectQualityMetrics(
            width_px=w,
            height_px=h,
            area_px=area,
            laplacian_sharpness=0.0,
            gradient_energy=0.0,
            underexposed_fraction=1.0,
            overexposed_fraction=0.0,
            rms_contrast=0.0,
            noise_sigma=0.0,
            motion_blur_px=round(motion_speed_px * 0.5, 3),
            aspect_ratio=1.0,
            occlusion_iou_max=round(occlusion_iou_max, 4),
            detection_score=round(detection_score, 4),
            bbox_stability=round(bbox_stability, 4),
            segmentation_completeness=seg_completeness,
            composite_rank_score=0.0,
            accepted=False,
            rejection_reasons=["TINY_OR_EMPTY_CROP"],
        )

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_var = float(lap.var()) * 1000.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = float(np.mean(np.sqrt(gx * gx + gy * gy))) * 100.0

    under = float((gray <= 0.05).mean())
    over = float((gray >= 0.96).mean())
    rms_c = float(gray.std())
    med = cv2.medianBlur(gray, 3)
    noise_sig = float(np.median(np.abs(gray - med)) * 1.4826)
    motion_blur_est = float(motion_speed_px * 0.5)
    aspect = float(w / max(1, h))

    # Explainable bounded rank score ONLY for candidate frame sorting (NOT verification probability)
    size_norm = min(1.0, h / 120.0)
    sharp_norm = min(1.0, lap_var / 15.0)
    exp_norm = max(0.0, 1.0 - (under + over) * 1.4)
    vis_norm = max(0.0, 1.0 - occlusion_iou_max * 1.2)
    motion_norm = max(0.2, 1.0 - min(0.8, motion_blur_est / 12.0))
    rank = (
        0.28 * sharp_norm
        + 0.22 * size_norm
        + 0.16 * exp_norm
        + 0.14 * vis_norm
        + 0.12 * detection_score
        + 0.08 * motion_norm
    )

    rejections: List[str] = []
    if h < min_height_px:
        rejections.append(f"TOO_SMALL_HEIGHT ({h}px < {min_height_px}px)")
    if occlusion_iou_max > 0.55:
        rejections.append(f"HIGH_OCCLUSION (IoU={occlusion_iou_max:.2f})")
    if under > 0.85:
        rejections.append(f"SEVERE_UNDEREXPOSURE ({under * 100:.1f}%)")
    if over > 0.65:
        rejections.append(f"SEVERE_OVEREXPOSURE ({over * 100:.1f}%)")
    if lap_var < 0.05 and area < 1000:
        rejections.append("EXTREME_BLUR_AND_SMALL")

    return ObjectQualityMetrics(
        width_px=w,
        height_px=h,
        area_px=area,
        laplacian_sharpness=round(lap_var, 4),
        gradient_energy=round(grad_energy, 4),
        underexposed_fraction=round(under, 4),
        overexposed_fraction=round(over, 4),
        rms_contrast=round(rms_c, 4),
        noise_sigma=round(noise_sig, 5),
        motion_blur_px=round(motion_blur_est, 3),
        aspect_ratio=round(aspect, 3),
        occlusion_iou_max=round(occlusion_iou_max, 4),
        detection_score=round(detection_score, 4),
        bbox_stability=round(bbox_stability, 4),
        segmentation_completeness=round(seg_completeness, 4) if seg_completeness is not None else None,
        composite_rank_score=round(float(rank), 4),
        accepted=len(rejections) == 0,
        rejection_reasons=rejections,
    )


def select_best_frames_for_tracks(
    tracks: List[TrackRecord],
    frames_by_idx: Dict[int, np.ndarray],
    *,
    top_k: int = 10,
    min_height_px: int = 20,
    dedup_iou_threshold: float = 0.94,
    crops_out_dir: Optional[Path] = None,
    encode_thumbnails_b64: bool = True,
) -> None:
    """Rank & select top-K distinct source observations per track with immutable original crop exports."""
    # Pre-index per-frame boxes for occlusion overlap checks
    frame_boxes: Dict[int, List[tuple[int, List[float]]]] = {}
    for tr in tracks:
        for obs in tr.observations:
            if not obs.is_predicted:
                frame_boxes.setdefault(obs.frame_index, []).append((tr.track_id, obs.bbox_xyxy))

    if crops_out_dir is not None:
        crops_out_dir.mkdir(parents=True, exist_ok=True)

    for tr in tracks:
        scored: List[tuple[BestFrameCandidate, np.ndarray]] = []
        rejected: List[BestFrameCandidate] = []
        prev_box: Optional[List[float]] = None

        for obs in tr.observations:
            if obs.is_predicted:
                continue
            fr = frames_by_idx.get(obs.frame_index)
            if fr is None:
                continue
            fh, fw = fr.shape[:2]
            x1 = max(0, min(fw - 1, int(round(obs.bbox_xyxy[0]))))
            y1 = max(0, min(fh - 1, int(round(obs.bbox_xyxy[1]))))
            x2 = max(x1 + 1, min(fw, int(round(obs.bbox_xyxy[2]))))
            y2 = max(y1 + 1, min(fh, int(round(obs.bbox_xyxy[3]))))
            crop = fr[y1:y2, x1:x2]

            occ_max = 0.0
            for other_tid, obox in frame_boxes.get(obs.frame_index, []):
                if other_tid != tr.track_id:
                    occ_max = max(occ_max, bbox_iou_xyxy(obs.bbox_xyxy, obox))

            stab = bbox_iou_xyxy(prev_box, obs.bbox_xyxy) if prev_box is not None else 1.0
            prev_box = obs.bbox_xyxy

            qm = measure_object_crop_quality(
                crop,
                obs.bbox_xyxy,
                obs.raw_score or 0.0,
                occlusion_iou_max=occ_max,
                bbox_stability=stab,
                motion_speed_px=obs.speed_px_per_frame,
                min_height_px=min_height_px,
            )
            obs.quality = qm
            obs.quality_score = qm.composite_rank_score

            b64 = None
            if encode_thumbnails_b64 and crop.size > 0:
                th_scale = min(1.0, 128.0 / max(1, crop.shape[0], crop.shape[1]))
                thumb = cv2.resize(crop, (max(8, int(crop.shape[1] * th_scale)), max(8, int(crop.shape[0] * th_scale)))) if th_scale < 1.0 else crop
                ok, buf = cv2.imencode(".png", thumb)
                if ok:
                    b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

            cand = BestFrameCandidate(
                frame_index=obs.frame_index,
                pts_us=obs.pts_us,
                track_id=tr.track_id,
                class_name=tr.class_name,
                bbox_xyxy=list(obs.bbox_xyxy),
                raw_score=obs.raw_score or 0.0,
                quality=qm,
                crop_b64=b64,
                accepted=qm.accepted,
                selection_reason="",
                rejected_reasons=list(qm.rejection_reasons),
            )
            if qm.accepted:
                scored.append((cand, crop))
            else:
                rejected.append(cand)

        # Rank descending by explainable quality score while excluding near-duplicate frames
        scored.sort(key=lambda item: -item[0].quality.composite_rank_score)
        kept_candidates: List[BestFrameCandidate] = []
        prev_crops: List[np.ndarray] = []

        for cand, crop in scored:
            is_dup = False
            for pc in prev_crops:
                # Temporal + visual diversity check (exclude duplicate identical crops)
                ch, cw = min(crop.shape[0], pc.shape[0]), min(crop.shape[1], pc.shape[1])
                if ch >= 8 and cw >= 8:
                    c1 = cv2.resize(crop, (32, 32)).astype(np.float32)
                    c2 = cv2.resize(pc, (32, 32)).astype(np.float32)
                    mad = float(np.mean(np.abs(c1 - c2))) / 255.0
                    if mad < 0.012:
                        is_dup = True
                        break
            if is_dup and len(kept_candidates) >= 1:
                cand.accepted = False
                cand.rejected_reasons.append("DUPLICATE_LOW_DIVERSITY_FRAME")
                rejected.append(cand)
                continue

            if len(kept_candidates) >= top_k:
                cand.accepted = False
                cand.rejected_reasons.append(f"BELOW_TOP_{top_k}_RANK_CUTOFF")
                rejected.append(cand)
                continue

            if crops_out_dir is not None:
                cname = f"track_{tr.track_id:04d}_f{cand.frame_index:06d}.png"
                cpath = crops_out_dir / cname
                cv2.imwrite(str(cpath), crop)
                cand.crop_path = str(cpath)
                cand.crop_sha256 = compute_file_sha256(cpath)
            else:
                cand.crop_sha256 = compute_array_sha256(crop)

            cand.selection_reason = (
                f"Rank #{len(kept_candidates)+1}: score={cand.quality.composite_rank_score:.3f}, "
                f"sharpness={cand.quality.laplacian_sharpness:.2f}, size={cand.quality.width_px}x{cand.quality.height_px}px"
            )
            kept_candidates.append(cand)
            prev_crops.append(crop)

        tr.best_frames = kept_candidates
        tr.rejected_candidates = rejected
