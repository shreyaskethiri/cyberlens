"""ROI Entry/Exit Events, Line Crossing Counters, and Track Lifecycle Analytics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import uuid

from m7_standalone.core.types import (
    CountingLineConfig,
    RegionConfig,
    RegionEventRecord,
    TrackRecord,
)
from m7_standalone.core.validation import line_cross_direction, point_in_region


def analyze_track_events(
    tracks: List[TrackRecord],
    regions: List[RegionConfig],
    lines: List[CountingLineConfig],
) -> Dict[str, object]:
    """Compute recording-local region entry/exit & counting line crossing events cleanly."""
    events: List[RegionEventRecord] = []
    class_counts: Dict[str, int] = {}
    line_counts: Dict[str, Dict[str, int]] = {
        ln.line_id: {"AB": 0, "BA": 0, "total": 0} for ln in lines if ln.enabled
    }
    region_unique_tracks: Dict[str, set] = {r.region_id: set() for r in regions if r.enabled}

    for tr in tracks:
        class_counts[tr.class_name] = class_counts.get(tr.class_name, 0) + 1
        obs_list = [o for o in tr.observations if not o.is_predicted]
        if not obs_list:
            continue

        prev_inside: Dict[str, bool] = {}
        prev_pt: Optional[Tuple[float, float]] = None

        for obs in obs_list:
            cx = 0.5 * (obs.bbox_xyxy[0] + obs.bbox_xyxy[2])
            cy = 0.5 * (obs.bbox_xyxy[1] + obs.bbox_xyxy[3])
            curr_pt = (cx, cy)

            for r in regions:
                if not r.enabled:
                    continue
                is_in = point_in_region(cx, cy, r)
                was_in = prev_inside.get(r.region_id, False)
                if is_in:
                    region_unique_tracks[r.region_id].add(tr.track_id)
                if not was_in and is_in:
                    events.append(
                        RegionEventRecord(
                            event_id=f"evt_{uuid.uuid4().hex[:8]}",
                            frame_index=obs.frame_index,
                            pts_us=obs.pts_us,
                            track_id=tr.track_id,
                            class_name=tr.class_name,
                            event_type="ENTER",
                            target_id=r.region_id,
                            target_name=r.name,
                        )
                    )
                elif was_in and not is_in:
                    events.append(
                        RegionEventRecord(
                            event_id=f"evt_{uuid.uuid4().hex[:8]}",
                            frame_index=obs.frame_index,
                            pts_us=obs.pts_us,
                            track_id=tr.track_id,
                            class_name=tr.class_name,
                            event_type="EXIT",
                            target_id=r.region_id,
                            target_name=r.name,
                        )
                    )
                prev_inside[r.region_id] = is_in

            if prev_pt is not None:
                for ln in lines:
                    if not ln.enabled:
                        continue
                    dir_code = line_cross_direction(prev_pt, curr_pt, ln)
                    if dir_code is not None:
                        line_counts[ln.line_id][dir_code] += 1
                        line_counts[ln.line_id]["total"] += 1
                        events.append(
                            RegionEventRecord(
                                event_id=f"evt_{uuid.uuid4().hex[:8]}",
                                frame_index=obs.frame_index,
                                pts_us=obs.pts_us,
                                track_id=tr.track_id,
                                class_name=tr.class_name,
                                event_type=f"LINE_CROSS_{dir_code}",
                                target_id=ln.line_id,
                                target_name=ln.name,
                            )
                        )
            prev_pt = curr_pt

    return {
        "events": events,
        "class_track_counts": class_counts,
        "line_counts": line_counts,
        "region_occupancy_counts": {rid: len(s) for rid, s in region_unique_tracks.items()},
    }
