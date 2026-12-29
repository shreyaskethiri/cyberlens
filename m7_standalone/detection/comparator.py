"""Original vs Restored/Enhanced Footage Detection Comparison Guard (ENHANCEMENT_ONLY flag)."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from m7_standalone.core.types import DetectionRecord, M7AnalysisConfig
from m7_standalone.core.validation import bbox_iou_xyxy
from m7_standalone.detection.detector import M7ObjectDetector


def compare_original_vs_enhanced(
    original_frame: np.ndarray,
    enhanced_frame: np.ndarray,
    cfg: M7AnalysisConfig,
    detector: M7ObjectDetector | None = None,
    *,
    frame_index: int = 0,
    enhanced_is_lead: bool = False,
    match_iou_thresh: float = 0.40,
) -> Dict[str, Any]:
    """Run identical detector on original and restored frames; flag `ENHANCEMENT_ONLY` additions cleanly."""
    det = detector or M7ObjectDetector()

    orig_cfg = cfg.model_copy(update={"source_artifact_tier": "evidentiary"})
    enh_cfg = cfg.model_copy(update={"source_artifact_tier": "lead" if enhanced_is_lead else "evidentiary"})

    orig_dets, orig_tel = det.detect_frame(original_frame, orig_cfg, frame_index=frame_index)
    enh_dets, enh_tel = det.detect_frame(enhanced_frame, enh_cfg, frame_index=frame_index)

    matched_orig = set()
    matched_pairs: List[Dict[str, Any]] = []
    enhancement_only: List[DetectionRecord] = []
    class_changes: List[Dict[str, Any]] = []

    for ed in enh_dets:
        best_iou = 0.0
        best_idx = -1
        for oi, od in enumerate(orig_dets):
            if oi in matched_orig:
                continue
            iou = bbox_iou_xyxy(ed.bbox_xyxy, od.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_idx = oi
        if best_idx >= 0 and best_iou >= match_iou_thresh:
            od = orig_dets[best_idx]
            matched_orig.add(best_idx)
            ed.enhancement_status = "confirmed_in_both"
            if od.class_name != ed.class_name:
                class_changes.append(
                    {
                        "original_class": od.class_name,
                        "enhanced_class": ed.class_name,
                        "iou": round(best_iou, 4),
                        "bbox": ed.bbox_xyxy,
                    }
                )
            matched_pairs.append(
                {
                    "original_detection_id": od.detection_id,
                    "enhanced_detection_id": ed.detection_id,
                    "class_original": od.class_name,
                    "class_enhanced": ed.class_name,
                    "iou": round(best_iou, 4),
                    "score_original": od.raw_score,
                    "score_enhanced": ed.raw_score,
                    "score_delta": round(ed.raw_score - od.raw_score, 4),
                }
            )
        else:
            ed.enhancement_status = "enhancement_only"
            ed.source_classification = "enhancement_only"
            ed.warnings.append(
                "ENHANCEMENT_ONLY: Detection appeared only on enhanced input; excluded from primary evidence unless confirmed on original."
            )
            enhancement_only.append(ed)

    original_only: List[DetectionRecord] = []
    for oi, od in enumerate(orig_dets):
        if oi not in matched_orig:
            od.enhancement_status = "original_only"
            original_only.append(od)

    return {
        "frame_index": frame_index,
        "enhanced_is_lead": enhanced_is_lead,
        "original_count": len(orig_dets),
        "enhanced_count": len(enh_dets),
        "confirmed_count": len(matched_pairs),
        "enhancement_only_count": len(enhancement_only),
        "original_only_count": len(original_only),
        "class_changes": class_changes,
        "original_detections": [d.model_dump() for d in orig_dets],
        "enhanced_detections": [d.model_dump() for d in enh_dets],
        "enhancement_only_detections": [d.model_dump() for d in enhancement_only],
        "original_only_detections": [d.model_dump() for d in original_only],
        "matched_pairs": matched_pairs,
        "telemetry": {"original": orig_tel, "enhanced": enh_tel},
        "warnings": (
            [f"{len(enhancement_only)} ENHANCEMENT_ONLY detection(s) suppressed from confirmed evidence."]
            if enhancement_only
            else []
        ),
    }
