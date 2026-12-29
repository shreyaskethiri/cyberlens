"""Within-recording Multi-Object Tracking: ByteTrack & BoT-SORT with scene resets & explicit prediction separation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from m7_standalone.core.types import DetectionRecord, TrackObservation, TrackRecord
from m7_standalone.core.validation import bbox_iou_xyxy


def _xyxy_to_xyah(b: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(x: Sequence[float]) -> List[float]:
    cx, cy, a, h = float(x[0]), float(x[1]), float(x[2]), max(2.0, float(x[3]))
    w = max(2.0, a * h)
    return [round(cx - 0.5 * w, 2), round(cy - 0.5 * h, 2), round(cx + 0.5 * w, 2), round(cy + 0.5 * h, 2)]


def _appearance_hist(frame_bgr: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(bbox[0]))))
    y1 = max(0, min(h_img - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w_img, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h_img, int(round(bbox[3]))))
    crop = frame_bgr[y1:y2, x1:x2]
    hist = []
    for ch in range(3):
        hc = cv2.calcHist([crop], [ch], None, [16], [0, 256]).ravel()
        hist.append(hc)
    vec = np.concatenate(hist).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else vec


import cv2  # noqa: E402


class SimpleKalmanBox:
    """8-state constant-velocity Kalman filter `(cx, cy, a, h, vx, vy, va, vh)`."""

    def __init__(self, init_xyxy: Sequence[float]) -> None:
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = _xyxy_to_xyah(init_xyxy)
        self.P = np.diag([10.0, 10.0, 1.0, 10.0, 25.0, 25.0, 0.5, 25.0])
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.Q = np.diag([1.0, 1.0, 0.05, 1.0, 0.5, 0.5, 0.01, 0.5])
        self.R = np.diag([4.0, 4.0, 0.1, 4.0])

    def predict(self, camera_shift_xy: Tuple[float, float] = (0.0, 0.0)) -> List[float]:
        self.x[0] += camera_shift_xy[0]
        self.x[1] += camera_shift_xy[1]
        self.x = self.F @ self.x
        self.x[3] = max(2.0, self.x[3])
        self.x[2] = max(0.15, min(6.0, self.x[2]))
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _xyah_to_xyxy(self.x[:4])

    def update(self, meas_xyxy: Sequence[float]) -> None:
        z = _xyxy_to_xyah(meas_xyxy)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    @property
    def velocity(self) -> Tuple[float, float]:
        return (round(float(self.x[4]), 3), round(float(self.x[5]), 3))


@dataclass
class _TrackState:
    track_id: int
    class_id: int
    class_name: str
    kf: SimpleKalmanBox
    status: str = "TENTATIVE"
    hits: int = 1
    age_since_seen: int = 0
    scene_ids: List[int] = field(default_factory=list)
    appearance_feat: Optional[np.ndarray] = None
    observations: List[TrackObservation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class MultiObjectTracker:
    """ByteTrack & BoT-SORT tracker keeping observed vs predicted states explicitly separate."""

    def __init__(
        self,
        *,
        tracker_type: str = "bytetrack",
        high_thresh: float = 0.45,
        low_thresh: float = 0.12,
        iou_thresh: float = 0.28,
        max_lost: int = 12,
        confirm_hits: int = 2,
        relink_enabled: bool = True,
    ) -> None:
        self.tracker_type = (tracker_type or "bytetrack").lower()
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_lost = max(1, int(max_lost))
        self.confirm_hits = max(1, int(confirm_hits))
        self.relink_enabled = bool(relink_enabled)
        self._next_id = 1
        self._active: List[_TrackState] = []
        self._lost: List[_TrackState] = []
        self._finished: List[_TrackState] = []
        self._last_scene_id: Optional[int] = None

    def reset_for_scene_cut(self, frame_index: int) -> None:
        for tr in self._active + self._lost:
            tr.status = "TERMINATED"
            tr.warnings.append(f"Scene cut detected at frame {frame_index}; terminated local track to prevent cross-shot identity leak.")
            self._finished.append(tr)
        self._active.clear()
        self._lost.clear()

    def _match_stage(
        self,
        tracks: List[_TrackState],
        dets: List[DetectionRecord],
        det_feats: Optional[List[Optional[np.ndarray]]],
        pred_boxes: Dict[int, List[float]],
        iou_gate: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int], List[str]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets))), []

        cost = np.ones((len(tracks), len(dets)), dtype=np.float64)
        ambiguous_warnings: List[str] = []
        for ti, tr in enumerate(tracks):
            pbox = pred_boxes[tr.track_id]
            for di, det in enumerate(dets):
                if det.class_id != tr.class_id:
                    continue
                iou = bbox_iou_xyxy(pbox, det.bbox_xyxy)
                if self.tracker_type == "botsort" and tr.appearance_feat is not None and det_feats and det_feats[di] is not None:
                    app_sim = float(np.clip(np.dot(tr.appearance_feat, det_feats[di]), 0.0, 1.0))  # type: ignore[arg-type]
                    score = 0.72 * iou + 0.28 * app_sim
                else:
                    score = iou
                if iou >= iou_gate:
                    cost[ti, di] = 1.0 - min(0.999, score)

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: List[Tuple[int, int]] = []
        unmatched_t = set(range(len(tracks)))
        unmatched_d = set(range(len(dets)))

        for ti, di in zip(row_ind.tolist(), col_ind.tolist()):
            if cost[ti, di] >= 0.99:
                continue
            # Check for ambiguous competitor within tiny margin -> prevent unsafe silent swap
            row_vals = sorted([float(cost[ti, c]) for c in range(len(dets)) if c != di and cost[ti, c] < 0.99])
            if row_vals and abs(row_vals[0] - cost[ti, di]) < 0.04:
                ambiguous_warnings.append(
                    f"Ambiguous association margin ({row_vals[0] - cost[ti, di]:.3f}) near track #{tracks[ti].track_id} — flagged for human review."
                )
            matches.append((ti, di))
            unmatched_t.discard(ti)
            unmatched_d.discard(di)

        return matches, sorted(unmatched_t), sorted(unmatched_d), ambiguous_warnings

    def update(
        self,
        detections: List[DetectionRecord],
        frame_bgr: Optional[np.ndarray],
        frame_index: int,
        pts_us: Optional[int],
        *,
        scene_id: int = 0,
        camera_shift_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> List[TrackObservation]:
        """Advance tracker one step; returns frame observations keeping predicted boxes separate from observed detections."""
        if self._last_scene_id is not None and scene_id != self._last_scene_id:
            self.reset_for_scene_cut(frame_index)
        self._last_scene_id = scene_id

        if self.tracker_type == "none":
            return []

        pred_boxes: Dict[int, List[float]] = {}
        for tr in self._active + self._lost:
            pred_boxes[tr.track_id] = tr.kf.predict(camera_shift_xy=camera_shift_xy)

        det_feats: Optional[List[Optional[np.ndarray]]] = None
        if frame_bgr is not None and self.tracker_type == "botsort":
            det_feats = [_appearance_hist(frame_bgr, d.bbox_xyxy) for d in detections]

        high_idx = [i for i, d in enumerate(detections) if d.raw_score >= self.high_thresh]
        low_idx = [i for i, d in enumerate(detections) if self.low_thresh <= d.raw_score < self.high_thresh]
        high_dets = [detections[i] for i in high_idx]
        low_dets = [detections[i] for i in low_idx]
        high_feats = [det_feats[i] for i in high_idx] if det_feats else None
        low_feats = [det_feats[i] for i in low_idx] if det_feats else None

        # Stage 1: match active tracks with high-confidence detections
        m1, rem_act, rem_high, w1 = self._match_stage(self._active, high_dets, high_feats, pred_boxes, self.iou_thresh)
        frame_obs: List[TrackObservation] = []

        def _record_matched(tr: _TrackState, det: DetectionRecord, feat: Optional[np.ndarray], pbox: List[float], warn_list: List[str]):
            tr.kf.update(det.bbox_xyxy)
            tr.hits += 1
            tr.age_since_seen = 0
            if tr.hits >= self.confirm_hits:
                tr.status = "CONFIRMED"
            if scene_id not in tr.scene_ids:
                tr.scene_ids.append(scene_id)
            if feat is not None:
                tr.appearance_feat = feat if tr.appearance_feat is None else (0.7 * tr.appearance_feat + 0.3 * feat)
            vx, vy = tr.kf.velocity
            spd = round(math.hypot(vx, vy), 3)
            obs = TrackObservation(
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=list(det.bbox_xyxy),
                predicted_bbox_xyxy=pbox,
                is_predicted=False,
                observed_status="OBSERVED",
                detection_id=det.detection_id,
                raw_score=det.raw_score,
                velocity_px_per_frame=(vx, vy),
                speed_px_per_frame=spd,
            )
            tr.observations.append(obs)
            tr.warnings.extend(warn_list)
            frame_obs.append(obs)

        for ti, di in m1:
            tr = self._active[ti]
            _record_matched(tr, high_dets[di], high_feats[di] if high_feats else None, pred_boxes[tr.track_id], w1)

        # Stage 2 (ByteTrack): match remaining active tracks with low-score detections to survive blur/night dips
        rem_tracks_obj = [self._active[ti] for ti in rem_act]
        m2, rem_act2, _, w2 = self._match_stage(rem_tracks_obj, low_dets, low_feats, pred_boxes, max(0.18, self.iou_thresh * 0.8))
        for ti, di in m2:
            tr = rem_tracks_obj[ti]
            _record_matched(tr, low_dets[di], low_feats[di] if low_feats else None, pred_boxes[tr.track_id], w2)

        # Stage 3: bounded relink of lost tracks against remaining unmatched high detections
        rem_high_dets = [high_dets[di] for di in rem_high]
        rem_high_feats = [high_feats[di] for di in rem_high] if high_feats else None
        if self.relink_enabled and self._lost and rem_high_dets:
            m3, _, rem_high_final, w3 = self._match_stage(self._lost, rem_high_dets, rem_high_feats, pred_boxes, self.iou_thresh * 0.85)
            revived = set()
            for li, di in m3:
                tr = self._lost[li]
                tr.warnings.append(f"Re-linked after {tr.age_since_seen} missed frame(s) at frame {frame_index} (bounded relink).")
                _record_matched(tr, rem_high_dets[di], rem_high_feats[di] if rem_high_feats else None, pred_boxes[tr.track_id], w3)
                revived.add(li)
                self._active.append(tr)
            self._lost = [tr for idx, tr in enumerate(self._lost) if idx not in revived]
            unmatched_high_objs = [rem_high_dets[i] for i in rem_high_final]
            unmatched_high_feats = [rem_high_feats[i] for i in rem_high_final] if rem_high_feats else None
        else:
            unmatched_high_objs = rem_high_dets
            unmatched_high_feats = rem_high_feats

        # Mark remaining active tracks that were missed this frame as PREDICTED_ONLY (never OBSERVED!)
        new_active: List[_TrackState] = []
        still_lost_set = {rem_tracks_obj[ti].track_id for ti in rem_act2}
        newly_lost_ids: set[int] = set()
        for tr in self._active:
            if tr.track_id in still_lost_set:
                tr.age_since_seen += 1
                tr.status = "LOST"
                pbox = pred_boxes[tr.track_id]
                obs_pred = TrackObservation(
                    frame_index=frame_index,
                    pts_us=pts_us,
                    bbox_xyxy=pbox,
                    predicted_bbox_xyxy=pbox,
                    is_predicted=True,
                    observed_status="PREDICTED_ONLY",
                    velocity_px_per_frame=tr.kf.velocity,
                    speed_px_per_frame=round(math.hypot(*tr.kf.velocity), 3),
                )
                tr.observations.append(obs_pred)
                frame_obs.append(obs_pred)
                if tr.age_since_seen <= self.max_lost:
                    self._lost.append(tr)
                    newly_lost_ids.add(tr.track_id)
                else:
                    tr.status = "TERMINATED"
                    self._finished.append(tr)
            else:
                new_active.append(tr)
        self._active = new_active

        # Age pre-existing lost tracks that weren't revived and record PREDICTED_ONLY positions
        next_lost: List[_TrackState] = []
        for tr in self._lost:
            if tr.track_id in newly_lost_ids:
                next_lost.append(tr)
                continue
            tr.age_since_seen += 1
            pbox = pred_boxes[tr.track_id]
            obs_pred = TrackObservation(
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=pbox,
                predicted_bbox_xyxy=pbox,
                is_predicted=True,
                observed_status="PREDICTED_ONLY",
                velocity_px_per_frame=tr.kf.velocity,
                speed_px_per_frame=round(math.hypot(*tr.kf.velocity), 3),
            )
            tr.observations.append(obs_pred)
            frame_obs.append(obs_pred)
            if tr.age_since_seen > self.max_lost:
                tr.status = "TERMINATED"
                self._finished.append(tr)
            else:
                next_lost.append(tr)
        self._lost = next_lost

        # Initiate new local tracks from remaining unmatched high-confidence detections
        for idx, det in enumerate(unmatched_high_objs):
            tid = self._next_id
            self._next_id += 1
            feat = unmatched_high_feats[idx] if unmatched_high_feats else None
            st = _TrackState(
                track_id=tid,
                class_id=det.class_id,
                class_name=det.class_name,
                kf=SimpleKalmanBox(det.bbox_xyxy),
                status="CONFIRMED" if self.confirm_hits == 1 else "TENTATIVE",
                scene_ids=[scene_id],
                appearance_feat=feat,
            )
            obs = TrackObservation(
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=list(det.bbox_xyxy),
                is_predicted=False,
                observed_status="OBSERVED",
                detection_id=det.detection_id,
                raw_score=det.raw_score,
            )
            st.observations.append(obs)
            frame_obs.append(obs)
            self._active.append(st)

        return frame_obs

    def finalize_tracks(self) -> List[TrackRecord]:
        all_states = self._finished + self._active + self._lost
        records: List[TrackRecord] = []
        for st in sorted(all_states, key=lambda s: s.track_id):
            if not st.observations:
                continue
            obs_real = [o for o in st.observations if not o.is_predicted]
            obs_pred = [o for o in st.observations if o.is_predicted]
            scores = [float(o.raw_score) for o in obs_real if o.raw_score is not None]
            vx_vals = [o.velocity_px_per_frame[0] for o in obs_real if len(obs_real) > 1]
            vy_vals = [o.velocity_px_per_frame[1] for o in obs_real if len(obs_real) > 1]
            avx = float(np.mean(vx_vals)) if vx_vals else 0.0
            avy = float(np.mean(vy_vals)) if vy_vals else 0.0
            aspd = math.hypot(avx, avy)
            ang = math.degrees(math.atan2(avy, avx)) if aspd > 0.05 else None
            records.append(
                TrackRecord(
                    track_id=st.track_id,
                    class_id=st.class_id,
                    class_name=st.class_name,
                    status=st.status,
                    start_frame=st.observations[0].frame_index,
                    end_frame=st.observations[-1].frame_index,
                    duration_frames=st.observations[-1].frame_index - st.observations[0].frame_index + 1,
                    observed_count=len(obs_real),
                    predicted_count=len(obs_pred),
                    mean_raw_score=round(float(np.mean(scores)) if scores else 0.0, 4),
                    avg_velocity_px_per_frame=(round(avx, 3), round(avy, 3)),
                    avg_speed_px_per_frame=round(aspd, 3),
                    motion_direction_deg=round(ang, 1) if ang is not None else None,
                    scene_ids=list(st.scene_ids),
                    observations=list(st.observations),
                    association_warnings=list(dict.fromkeys(st.warnings)),
                )
            )
        return records
