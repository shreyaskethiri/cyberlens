"""Standalone Instance Segmentation & Pixel-Mask Utilities for M7."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from m7_standalone.core.types import DetectionRecord, M7AnalysisConfig
from m7_standalone.core.validation import decode_mask_rle
from m7_standalone.detection.detector import M7ObjectDetector


class M7InstanceSegmenter:
    """Runs independent pixel-level instance segmentation via `rtmdet_ins_tiny` or ROI-restricted crops."""

    def __init__(self, detector: Optional[M7ObjectDetector] = None) -> None:
        self.detector = detector or M7ObjectDetector()

    def segment_frame(
        self,
        frame: np.ndarray,
        cfg: M7AnalysisConfig,
        *,
        frame_index: int = 0,
        pts_us: Optional[int] = None,
        bit_depth: int = 8,
    ) -> Tuple[List[DetectionRecord], Dict[str, object]]:
        seg_cfg = cfg.model_copy(
            update={
                "enable_detection": True,
                "enable_segmentation": True,
                "model_id": cfg.seg_model_id,
            }
        )
        return self.detector.detect_frame(
            frame,
            seg_cfg,
            frame_index=frame_index,
            pts_us=pts_us,
            bit_depth=bit_depth,
        )

    @staticmethod
    def render_masks_overlay(frame_bgr: np.ndarray, detections: List[DetectionRecord], alpha: float = 0.35) -> np.ndarray:
        """Render non-destructive semi-transparent mask overlays & contours onto a copy of `frame_bgr`."""
        out = frame_bgr.copy()
        palette = [
            (173, 146, 120),  # Graphite slate BGR
            (129, 151, 115),  # Sage green BGR
            (106, 163, 197),  # Muted amber BGR
            (150, 125, 175),
        ]
        for idx, det in enumerate(detections):
            col = palette[idx % len(palette)]
            if det.mask_rle:
                m = decode_mask_rle(det.mask_rle)
                if m.shape[:2] == out.shape[:2]:
                    sel = m > 0
                    out[sel] = (out[sel].astype(np.float32) * (1.0 - alpha) + np.array(col, dtype=np.float32) * alpha).astype(np.uint8)
            if det.mask_polygon and len(det.mask_polygon) >= 3:
                pts = np.asarray(det.mask_polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
        return out

    @staticmethod
    def mask_iou_and_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Tuple[float, float]:
        p = pred_mask > 0
        g = gt_mask > 0
        inter = float(np.logical_and(p, g).sum())
        union = float(np.logical_or(p, g).sum())
        psum = float(p.sum() + g.sum())
        iou = inter / union if union > 0 else (1.0 if psum == 0 else 0.0)
        dice = (2.0 * inter) / psum if psum > 0 else 1.0
        return round(iou, 5), round(dice, 5)
