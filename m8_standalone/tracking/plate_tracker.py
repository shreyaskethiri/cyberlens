"""Short-Window Local Plate Tracker for Multi-Frame Fusion (Zero Biometric / PII Linkage)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from m8_standalone.core.types import PlateDetectionRecord
from m8_standalone.core.validation import bbox_iou_xyxy


@dataclass
class PlateTrack:
    plate_track_id: str
    associated_m7_vehicle_track_id: Optional[str] = None
    scene_id: int = 0
    observations: List[PlateDetectionRecord] = field(default_factory=list)
    last_box: List[float] = field(default_factory=list)
    last_frame: int = -1
    missed_frames: int = 0


class ShortWindowPlateTracker:
    """Associates nearby detections of the same physical license plate across short video bursts."""

    def __init__(self, *, max_gap_frames: int = 6, min_iou: float = 0.22, max_center_shift_px: float = 65.0) -> None:
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.min_iou = float(min_iou)
        self.max_center_shift_px = float(max_center_shift_px)
        self._next_num = 1
        self._active: List[PlateTrack] = []
        self._finished: List[PlateTrack] = []
        self._last_scene: Optional[int] = None

    def reset_on_scene_cut(self) -> None:
        self._finished.extend(self._active)
        self._active = []

    def update(self, detections: List[PlateDetectionRecord], frame_index: int, *, scene_id: int = 0) -> List[Tuple[str, PlateDetectionRecord]]:
        if self._last_scene is not None and scene_id != self._last_scene:
            self.reset_on_scene_cut()
        self._last_scene = scene_id

        # Retire expired tracks first
        keep_active: List[PlateTrack] = []
        for tr in self._active:
            if (frame_index - tr.last_frame) > self.max_gap_frames:
                self._finished.append(tr)
            else:
                keep_active.append(tr)
        self._active = keep_active

        assigned: List[Tuple[str, PlateDetectionRecord]] = []
        used_tracks = set()

        for det in detections:
            dcx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
            dcy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
            best_idx = -1
            best_score = -1.0

            for ti, tr in enumerate(self._active):
                if ti in used_tracks:
                    continue
                if (det.associated_m7_vehicle_track_id and tr.associated_m7_vehicle_track_id
                        and det.associated_m7_vehicle_track_id != tr.associated_m7_vehicle_track_id):
                    continue
                iou = bbox_iou_xyxy(det.bbox_xyxy, tr.last_box)
                tcx = 0.5 * (tr.last_box[0] + tr.last_box[2])
                tcy = 0.5 * (tr.last_box[1] + tr.last_box[3])
                dist = float(np.hypot(dcx - tcx, dcy - tcy))
                if iou >= self.min_iou or dist <= self.max_center_shift_px:
                    same_vehicle = (det.associated_m7_vehicle_track_id is not None
                                    and det.associated_m7_vehicle_track_id == tr.associated_m7_vehicle_track_id)
                    sc = iou + max(0.0, 1.0 - dist / max(1.0, self.max_center_shift_px)) * 0.5
                    if same_vehicle:
                        sc += 1.0
                    if sc > best_score:
                        best_score = sc
                        best_idx = ti

            if best_idx >= 0:
                used_tracks.add(best_idx)
                tr = self._active[best_idx]
                tr.observations.append(det)
                if tr.associated_m7_vehicle_track_id is None:
                    tr.associated_m7_vehicle_track_id = det.associated_m7_vehicle_track_id
                tr.last_box = list(det.bbox_xyxy)
                tr.last_frame = frame_index
                assigned.append((tr.plate_track_id, det))
            else:
                tid = f"pt_{self._next_num:04d}"
                self._next_num += 1
                tr = PlateTrack(
                    plate_track_id=tid,
                    associated_m7_vehicle_track_id=det.associated_m7_vehicle_track_id,
                    scene_id=scene_id,
                    observations=[det],
                    last_box=list(det.bbox_xyxy),
                    last_frame=frame_index,
                )
                self._active.append(tr)
                assigned.append((tid, det))

        return assigned

    def finalize(self) -> List[PlateTrack]:
        all_tracks = self._finished + self._active
        self._active = []
        self._finished = []
        return all_tracks
