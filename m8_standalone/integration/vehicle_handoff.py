"""Frame-local M7 detection/track handoff for M8; no synthetic track IDs."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


_VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def tracked_vehicle_boxes_by_frame(m7_result: Any) -> Dict[int, List[Dict[str, Any]]]:
    """Link only observed M7 detection IDs to their recording-local tracks."""
    links: Dict[Tuple[int, str], set[str]] = {}
    for track in m7_result.tracks:
        if track.class_name.lower() not in _VEHICLES:
            continue
        for obs in track.observations:
            if obs.is_predicted or not obs.detection_id:
                continue
            links.setdefault((int(obs.frame_index), obs.detection_id), set()).add(f"track_{track.track_id}")
    result: Dict[int, List[Dict[str, Any]]] = {}
    for det in m7_result.detections:
        if det.class_name.lower() not in _VEHICLES:
            continue
        ids = links.get((int(det.frame_index), det.detection_id), set())
        result.setdefault(int(det.frame_index), []).append({
            "track_id": next(iter(ids)) if len(ids) == 1 else None,
            "class_name": det.class_name,
            "bbox_xyxy": list(det.bbox_xyxy),
            "m7_detection_id": det.detection_id,
        })
    return result
