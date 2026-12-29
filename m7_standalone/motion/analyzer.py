"""Traditional Motion Detection (Frame Diff / MOG2 / KNN) & Optical Flow (LK / Farneback)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np

from m7_standalone.core.types import FlowVectorRecord, MotionRegionRecord, RegionConfig
from m7_standalone.core.validation import check_regions_membership


class MotionAndFlowAnalyzer:
    """Deterministic motion blobs & optical flow without conflating unlabeled motion with object classes."""

    def __init__(
        self,
        *,
        motion_method: str = "none",
        flow_method: str = "lucas_kanade",
        sensitivity: float = 0.35,
        min_area: int = 250,
    ) -> None:
        self.motion_method = (motion_method or "none").lower()
        self.flow_method = (flow_method or "none").lower()
        self.sensitivity = float(np.clip(sensitivity, 0.05, 0.95))
        self.min_area = max(16, int(min_area))
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._bg_sub = None
        if self.motion_method == "mog2":
            var_thr = max(8.0, 48.0 * (1.0 - self.sensitivity))
            self._bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=var_thr, detectShadows=True)
        elif self.motion_method == "knn":
            dist_thr = max(120.0, 700.0 * (1.0 - self.sensitivity))
            self._bg_sub = cv2.createBackgroundSubtractorKNN(history=120, dist2Threshold=dist_thr, detectShadows=True)

    def reset_on_scene_cut(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        pts_us: Optional[int] = None,
        *,
        regions: Optional[List[RegionConfig]] = None,
        m4_transform: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr.copy()
        h, w = gray.shape[:2]

        # Sudden scene cut or extreme global exposure jump check
        scene_cut_suspected = False
        if self._prev_gray is not None:
            mean_diff = float(np.mean(np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32))))
            if mean_diff > 48.0:
                scene_cut_suspected = True

        # Camera-shift compensation either from M4 (full homography/affine or dx/dy) or median background flow
        camera_shift = (0.0, 0.0)
        flow_vectors: List[FlowVectorRecord] = []
        m4_prev_gray = self._prev_gray

        if m4_transform is not None:
            if "homography_3x3" in m4_transform and m4_transform["homography_3x3"] is not None:
                H_m4 = np.asarray(m4_transform["homography_3x3"], dtype=np.float32)
                camera_shift = (float(H_m4[0, 2]), float(H_m4[1, 2]))
                if self._prev_gray is not None and not scene_cut_suspected:
                    m4_prev_gray = cv2.warpPerspective(self._prev_gray, H_m4, (w, h), borderMode=cv2.BORDER_REPLICATE)
            elif "matrix_2x3" in m4_transform and m4_transform["matrix_2x3"] is not None:
                M_m4 = np.asarray(m4_transform["matrix_2x3"], dtype=np.float32)
                camera_shift = (float(M_m4[0, 2]), float(M_m4[1, 2]))
                if self._prev_gray is not None and not scene_cut_suspected:
                    m4_prev_gray = cv2.warpAffine(self._prev_gray, M_m4, (w, h), borderMode=cv2.BORDER_REPLICATE)
            else:
                camera_shift = (
                    float(m4_transform.get("dx", m4_transform.get("tx", 0.0))),  # type: ignore[arg-type]
                    float(m4_transform.get("dy", m4_transform.get("ty", 0.0))),  # type: ignore[arg-type]
                )
        elif self._prev_gray is not None and not scene_cut_suspected and self.flow_method != "none":
            if self.flow_method == "lucas_kanade":
                if self._prev_pts is None or len(self._prev_pts) < 12:
                    self._prev_pts = cv2.goodFeaturesToTrack(
                        self._prev_gray, maxCorners=120, qualityLevel=0.015, minDistance=14, blockSize=7
                    )
                if self._prev_pts is not None and len(self._prev_pts) > 0:
                    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                        self._prev_gray, gray, self._prev_pts, None, winSize=(15, 15), maxLevel=2
                    )
                    if next_pts is not None and status is not None:
                        good = status.ravel() == 1
                        p0 = self._prev_pts[good].reshape(-1, 2)
                        p1 = next_pts[good].reshape(-1, 2)
                        if len(p1) > 0:
                            d = p1 - p0
                            if len(d) >= 4:
                                camera_shift = (float(np.median(d[:, 0])), float(np.median(d[:, 1])))
                            for a, b in zip(p0[:40], p1[:40]):
                                dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
                                mag = math.hypot(dx, dy)
                                if mag >= 0.4:
                                    flow_vectors.append(
                                        FlowVectorRecord(
                                            frame_index=frame_index,
                                            p1=(round(float(a[0]), 1), round(float(a[1]), 1)),
                                            p2=(round(float(b[0]), 1), round(float(b[1]), 1)),
                                            dx=round(dx, 3),
                                            dy=round(dy, 3),
                                            magnitude_px=round(mag, 3),
                                        )
                                    )
                            self._prev_pts = p1.reshape(-1, 1, 2)
            elif self.flow_method == "farneback":
                small_w, small_h = max(120, w // 3), max(90, h // 3)
                g0 = cv2.resize(self._prev_gray, (small_w, small_h))
                g1 = cv2.resize(gray, (small_w, small_h))
                flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
                sx, sy = w / small_w, h / small_h
                camera_shift = (float(np.median(flow[..., 0]) * sx), float(np.median(flow[..., 1]) * sy))
                step_y = max(12, small_h // 8)
                step_x = max(12, small_w // 10)
                for yy in range(step_y // 2, small_h, step_y):
                    for xx in range(step_x // 2, small_w, step_x):
                        dx = float(flow[yy, xx, 0] * sx)
                        dy = float(flow[yy, xx, 1] * sy)
                        mag = math.hypot(dx, dy)
                        if mag >= 0.6:
                            ox, oy = xx * sx, yy * sy
                            flow_vectors.append(
                                FlowVectorRecord(
                                    frame_index=frame_index,
                                    p1=(round(ox, 1), round(oy, 1)),
                                    p2=(round(ox + dx, 1), round(oy + dy, 1)),
                                    dx=round(dx, 3),
                                    dy=round(dy, 3),
                                    magnitude_px=round(mag, 3),
                                )
                            )

        # Traditional foreground motion regions
        motion_regions: List[MotionRegionRecord] = []
        fg_mask = None
        if self.motion_method == "frame_diff" and m4_prev_gray is not None and not scene_cut_suspected:
            thr = int(round(12 + (1.0 - self.sensitivity) * 35))
            diff = cv2.absdiff(gray, m4_prev_gray)
            _, fg_mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
        elif self._bg_sub is not None:
            raw_fg = self._bg_sub.apply(frame_bgr, learningRate=0.05 if not scene_cut_suspected else 0.5)
            # Exclude MOG2/KNN shadow value 127 cleanly -> keep only definite foreground 255
            fg_mask = np.where(raw_fg == 255, 255, 0).astype(np.uint8)

        if fg_mask is not None and not scene_cut_suspected:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            clean = cv2.dilate(clean, kernel, iterations=2)
            num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)
            for li in range(1, num_labels):
                area = int(stats[li, cv2.CC_STAT_AREA])
                if area < self.min_area:
                    continue
                x = float(stats[li, cv2.CC_STAT_LEFT])
                y = float(stats[li, cv2.CC_STAT_TOP])
                bw = float(stats[li, cv2.CC_STAT_WIDTH])
                bh = float(stats[li, cv2.CC_STAT_HEIGHT])
                box = [x, y, x + bw, y + bh]
                if regions:
                    allowed, _ = check_regions_membership(box, regions)
                    if not allowed:
                        continue
                motion_regions.append(
                    MotionRegionRecord(
                        region_obs_id=f"mot_{frame_index}_{uuid.uuid4().hex[:6]}",
                        frame_index=frame_index,
                        pts_us=pts_us,
                        bbox_xyxy=box,
                        area_px=area,
                        centroid_xy=(round(float(centroids[li][0]), 1), round(float(centroids[li][1]), 1)),
                        method=self.motion_method,
                    )
                )

        self._prev_gray = gray
        return {
            "motion_regions": motion_regions,
            "flow_vectors": flow_vectors,
            "camera_shift_xy": (round(camera_shift[0], 3), round(camera_shift[1], 3)),
            "scene_cut_suspected": scene_cut_suspected,
        }
