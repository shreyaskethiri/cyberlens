"""Forensic JSON, CSV, and PNG contact-sheet / route-snapshot exporters for M10."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from m10_standalone.core.types import (
    CameraRecord,
    CameraTopologyEdge,
    CandidateAssociation,
    InvestigatorReviewRecord,
    LocalVehicleTrackRecord,
    M10CaseRecord,
    M10PersonBookmark,
)


def export_case_json(
    out_path: Path,
    case: M10CaseRecord,
    cameras: List[CameraRecord],
    tracks: List[LocalVehicleTrackRecord],
    candidates: List[CandidateAssociation],
    review_history: List[InvestigatorReviewRecord],
    person_bookmarks: List[M10PersonBookmark],
    topology_edges: List[CameraTopologyEdge],
    timeline_data: Dict[str, Any],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "ps09.m10.v1",
        "forensic_notice": (
            "Candidate multi-camera vehicle associations are decision-support leads only and require human verification. "
            "Automated cross-camera person Re-ID is strictly disabled."
        ),
        "case": case.model_dump(),
        "cameras": [c.model_dump() for c in cameras],
        "topology_edges": [e.model_dump() for e in topology_edges],
        "vehicle_tracks": [t.model_dump(exclude={"observations": {"__all__": {"thumb_b64"}}, "representative_thumb_b64": True}) for t in tracks],
        "candidate_associations": [c.model_dump() for c in candidates],
        "review_history": [r.model_dump() for r in review_history],
        "person_bookmarks_local_only": [b.model_dump() for b in person_bookmarks],
        "timeline": timeline_data,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_candidates_csv(
    out_path: Path,
    candidates: List[CandidateAssociation],
    tracks_by_uid: Dict[str, LocalVehicleTrackRecord],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "candidate_id",
        "rank",
        "review_status",
        "query_camera",
        "query_track",
        "query_global_start_iso",
        "query_plate",
        "target_camera",
        "target_track",
        "target_global_start_iso",
        "target_plate",
        "model_id",
        "profile",
        "raw_appearance_similarity",
        "normalized_appearance_similarity",
        "temporal_status",
        "temporal_delta_seconds",
        "plate_match_status",
        "final_rank_score",
        "warnings",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in candidates:
            q = tracks_by_uid.get(c.query_global_track_uid)
            t = tracks_by_uid.get(c.target_global_track_uid)
            writer.writerow(
                {
                    "candidate_id": c.candidate_id,
                    "rank": c.rank,
                    "review_status": c.review_status,
                    "query_camera": c.query_camera_name,
                    "query_track": c.query_local_track_id,
                    "query_global_start_iso": q.global_start_iso if q else "",
                    "query_plate": (q.plate.top_text or q.plate.partial_pattern) if (q and q.plate) else "",
                    "target_camera": c.target_camera_name,
                    "target_track": c.target_local_track_id,
                    "target_global_start_iso": t.global_start_iso if t else "",
                    "target_plate": (t.plate.top_text or t.plate.partial_pattern) if (t and t.plate) else "",
                    "model_id": c.model_id,
                    "profile": c.profile,
                    "raw_appearance_similarity": c.score.raw_appearance_similarity,
                    "normalized_appearance_similarity": c.score.normalized_appearance_similarity if c.score.normalized_appearance_similarity is not None else "",
                    "temporal_status": c.temporal.status,
                    "temporal_delta_seconds": c.temporal.delta_seconds if c.temporal.delta_seconds is not None else "",
                    "plate_match_status": c.score.plate_match_status,
                    "final_rank_score": c.score.final_rank_score,
                    "warnings": " | ".join(c.warnings),
                }
            )
    return out_path


def _load_crop_tile(path_str: Optional[str], size_wh: tuple[int, int] = (260, 180)) -> np.ndarray:
    canvas = np.full((size_wh[1], size_wh[0], 3), 36, dtype=np.uint8)
    if path_str and Path(path_str).is_file():
        img = cv2.imread(path_str)
        if img is not None and img.size > 0:
            h, w = img.shape[:2]
            scale = min(size_wh[0] / float(w), size_wh[1] / float(h))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            x0 = (size_wh[0] - nw) // 2
            y0 = (size_wh[1] - nh) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            return canvas
    cv2.putText(canvas, "NO CROP", (70, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (170, 170, 170), 2)
    return canvas


def export_candidate_contact_sheet_png(
    out_path: Path,
    cand: CandidateAssociation,
    query_track: LocalVehicleTrackRecord,
    target_track: LocalVehicleTrackRecord,
) -> Path:
    """Render a side-by-side forensic comparison PNG (raw + normalized crops, timings, plates, breakdown)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1140, 620
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (w, 64), (36, 36, 36), -1)
    cv2.putText(
        canvas,
        f"PS-09 M10 COMPARISON CONTACT SHEET | {cand.candidate_id} | Status: {cand.review_status}",
        (20, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (235, 235, 235),
        2,
    )
    cv2.putText(
        canvas,
        f"Model: {cand.model_id} ({cand.profile}) | Final Rank Score: {cand.score.final_rank_score:.4f} | Decision Support Only (Not Identity Proof)",
        (20, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (175, 175, 175),
        1,
    )

    q_raw = _load_crop_tile(query_track.representative_crop_path)
    q_norm = _load_crop_tile(query_track.representative_norm_crop_path)
    t_raw = _load_crop_tile(target_track.representative_crop_path)
    t_norm = _load_crop_tile(target_track.representative_norm_crop_path)

    # Left panel: Query
    canvas[90:270, 24:284] = q_raw
    canvas[90:270, 294:554] = q_norm
    cv2.putText(canvas, f"QUERY: {query_track.camera_name} (Track #{query_track.local_track_id})", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)
    cv2.putText(canvas, "Original Crop", (24, 288), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(canvas, "Color-Normalized View", (294, 288), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Right panel: Target
    canvas[90:270, 590:850] = t_raw
    canvas[90:270, 860:1120] = t_norm
    cv2.putText(canvas, f"CANDIDATE: {target_track.camera_name} (Track #{target_track.local_track_id})", (590, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)
    cv2.putText(canvas, "Original Crop", (590, 288), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(canvas, "Color-Normalized View", (860, 288), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Metadata & score breakdown lines
    lines = [
        f"Query Timing : {query_track.global_start_iso or 'UNSYNCHRONIZED'}  (Local frames {query_track.start_frame}-{query_track.end_frame})",
        f"Target Timing: {target_track.global_start_iso or 'UNSYNCHRONIZED'}  (Local frames {target_track.start_frame}-{target_track.end_frame})",
        f"Query Plate  : {(query_track.plate.top_text or query_track.plate.partial_pattern) if query_track.plate else 'NONE'} ({query_track.plate.status if query_track.plate else 'N/A'})",
        f"Target Plate : {(target_track.plate.top_text or target_track.plate.partial_pattern) if target_track.plate else 'NONE'} ({target_track.plate.status if target_track.plate else 'N/A'})",
        f"Appearance   : raw={cand.score.raw_appearance_similarity:.4f}, color_norm={cand.score.normalized_appearance_similarity}, effective={cand.score.effective_appearance_score:.4f}",
        f"Temporal     : {cand.temporal.status} | delta={cand.temporal.delta_seconds}s | adj={cand.score.temporal_adjustment:+.3f} | {cand.temporal.explanation[:80]}",
        f"Plate Check  : {cand.score.plate_match_status} (adj={cand.score.plate_adjustment if cand.score.plate_adjustment is not None else 0.0:+.3f})",
        f"Classification: {cand.source_classification} | Warnings: {', '.join(cand.warnings) if cand.warnings else 'None'}",
    ]
    y = 330
    for ln in lines:
        cv2.putText(canvas, ln[:120], (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 215, 215), 1)
        y += 32

    cv2.imwrite(str(out_path), canvas)
    return out_path
