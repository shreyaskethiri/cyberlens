"""Quality & Diversity-Driven Facial Observation Selection (Zero Biometric Similarity)."""

from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np

from m9_standalone.core.types import FaceQualityMetrics


def select_best_face_observations(
    observations: List[Dict[str, Any]],
    *,
    top_n: int = 6,
    duplicate_mad_thresh: float = 0.012,
    min_frame_gap: int = 1,
) -> Dict[str, Any]:
    """Select Top-N sharp, well-exposed, geometrically reliable & non-duplicate facial observations."""
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    eligible: List[Dict[str, Any]] = []
    for obs in observations:
        q: FaceQualityMetrics = obs["quality"]
        if q.insufficient_source_detail:
            rejected.append(
                {
                    "frame_index": obs["frame_index"],
                    "accepted": False,
                    "rejection_reasons": list(q.rejection_reasons) or ["INSUFFICIENT_SOURCE_DETAIL"],
                    "quality": q,
                }
            )
        else:
            eligible.append(obs)

    # Sort best rank first
    eligible_sorted = sorted(eligible, key=lambda x: -float(x["quality"].composite_rank_score))

    accepted_thumbs: List[np.ndarray] = []
    for cand in eligible_sorted:
        raw_crop = cand["raw_crop"]
        thumb = cv2.cvtColor(cv2.resize(raw_crop, (48, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 if raw_crop.size > 0 else np.zeros((48, 48), dtype=np.float32)

        dup_reason = None
        for prev, prev_th in zip(accepted, accepted_thumbs):
            mad = float(np.mean(np.abs(thumb - prev_th)))
            if mad < duplicate_mad_thresh and abs(int(cand["frame_index"]) - int(prev["frame_index"])) <= max(1, min_frame_gap):
                dup_reason = f"DUPLICATE_LOW_DIVERSITY_FRAME (mad={mad:.4f} vs f{prev['frame_index']})"
                break

        if dup_reason is not None:
            rejected.append(
                {
                    "frame_index": cand["frame_index"],
                    "accepted": False,
                    "rejection_reasons": [dup_reason],
                    "quality": cand["quality"],
                }
            )
            continue

        if len(accepted) >= max(1, int(top_n)):
            rejected.append(
                {
                    "frame_index": cand["frame_index"],
                    "accepted": False,
                    "rejection_reasons": [f"RANK_BELOW_TOP_{top_n}"],
                    "quality": cand["quality"],
                }
            )
            continue

        accepted.append(cand)
        accepted_thumbs.append(thumb)

    # Assess spatial continuity uncertainty across adjacent selected frames (never biometric ID!)
    continuity_uncertain = False
    continuity_notes: List[str] = []
    if len(accepted) >= 2:
        by_f = sorted(accepted, key=lambda x: int(x["frame_index"]))
        for a, b in zip(by_f[:-1], by_f[1:]):
            gap = abs(int(b["frame_index"]) - int(a["frame_index"]))
            if gap > 6:
                continuity_uncertain = True
                continuity_notes.append(f"Temporal gap of {gap} frames between f{a['frame_index']} and f{b['frame_index']}; requires operator confirmation.")

    return {
        "accepted": accepted,
        "rejected": rejected,
        "continuity_uncertain": continuity_uncertain,
        "continuity_notes": continuity_notes,
    }
