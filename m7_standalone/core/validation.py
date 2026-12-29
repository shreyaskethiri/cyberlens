"""Geometry, coordinate validation, hashing, RLE masks, and format checks for M7."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from m7_standalone.core.types import CountingLineConfig, RegionConfig


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            buf = fp.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def ensure_bgr_uint8_for_inference(frame: np.ndarray, bit_depth: int = 8) -> Tuple[np.ndarray, bool]:
    """Convert native frame (incl. 10/12/16-bit or GRAY) into 8-bit BGR for detectors without mutating input."""
    was_converted = False
    arr = frame
    if arr.dtype == np.uint16:
        max_v = float((1 << max(8, bit_depth)) - 1)
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / max_v)), 0, 255).astype(np.uint8)
        was_converted = True
    elif arr.dtype == np.float32 or arr.dtype == np.float64:
        arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        was_converted = True
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        was_converted = True
    return arr, was_converted


def bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-8 else 0.0


def nms_boxes_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.45,
    class_agnostic: bool = False,
) -> List[int]:
    """Deterministic class-aware (or agnostic) Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores, kind="mergesort")
    kept: List[int] = []
    while len(order) > 0:
        idx = int(order[0])
        kept.append(idx)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, (boxes[idx, 2] - boxes[idx, 0]) * (boxes[idx, 3] - boxes[idx, 1]))
        area_r = np.maximum(0.0, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
        iou = inter / np.maximum(1e-8, area_i + area_r - inter)
        if class_agnostic:
            mask = iou <= iou_thresh
        else:
            same_cls = class_ids[rest] == class_ids[idx]
            mask = np.where(same_cls, iou <= iou_thresh, True)
        order = rest[mask]
    return kept


def point_in_region(x: float, y: float, region: RegionConfig) -> bool:
    if not region.enabled or len(region.points) < 2:
        return False
    if region.shape == "rect":
        x0 = min(region.points[0][0], region.points[1][0])
        y0 = min(region.points[0][1], region.points[1][1])
        x1 = max(region.points[0][0], region.points[1][0])
        y1 = max(region.points[0][1], region.points[1][1])
        return x0 <= x <= x1 and y0 <= y <= y1
    if len(region.points) < 3:
        return False
    poly = np.asarray(region.points, dtype=np.float32)
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def check_regions_membership(
    bbox_xyxy: Sequence[float],
    regions: Sequence[RegionConfig],
) -> Tuple[bool, List[str]]:
    """Apply inclusion/exclusion ROIs using box bottom-center & center; return `(allowed, matched_ids)`."""
    if not regions:
        return True, []
    cx = 0.5 * (float(bbox_xyxy[0]) + float(bbox_xyxy[2]))
    cy = 0.5 * (float(bbox_xyxy[1]) + float(bbox_xyxy[3]))
    matched: List[str] = []
    inc_regions = [r for r in regions if r.enabled and r.zone_type == "inclusion"]
    exc_regions = [r for r in regions if r.enabled and r.zone_type == "exclusion"]
    ana_regions = [r for r in regions if r.enabled and r.zone_type == "analytics"]

    for r in exc_regions:
        if point_in_region(cx, cy, r):
            return False, []
    for r in ana_regions:
        if point_in_region(cx, cy, r):
            matched.append(r.region_id)
    if inc_regions:
        in_any = False
        for r in inc_regions:
            if point_in_region(cx, cy, r):
                in_any = True
                matched.append(r.region_id)
        if not in_any:
            return False, []
    return True, matched


def line_cross_direction(
    prev_pt: Tuple[float, float],
    curr_pt: Tuple[float, float],
    line: CountingLineConfig,
) -> Optional[str]:
    """Return `'AB'` or `'BA'` when segment prev->curr intersects counting segment `line.p1->line.p2`."""
    x1, y1 = prev_pt
    x2, y2 = curr_pt
    x3, y3 = line.p1
    x4, y4 = line.p2

    def _cross(ax: float, ay: float, bx: float, by: float) -> float:
        return ax * by - ay * bx

    d1 = _cross(x4 - x3, y4 - y3, x1 - x3, y1 - y3)
    d2 = _cross(x4 - x3, y4 - y3, x2 - x3, y2 - y3)
    d3 = _cross(x2 - x1, y2 - y1, x3 - x1, y3 - y1)
    d4 = _cross(x2 - x1, y2 - y1, x4 - x1, y4 - y1)

    if d1 != 0 and ((d1 > 0 and d2 <= 0) or (d1 < 0 and d2 >= 0)) and (d3 * d4 <= 0):
        return "AB" if d1 > 0 else "BA"
    return None


def mask_to_polygon_and_rle(binary_mask: np.ndarray) -> Tuple[List[List[float]], Dict[str, Any]]:
    """Extract primary smoothed polygon coordinates + compact lossless binary RLE dict."""
    u8 = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly: List[List[float]] = []
    if contours:
        largest = max(contours, key=cv2.contourArea)
        eps = max(1.0, 0.008 * cv2.arcLength(largest, True))
        approx = cv2.approxPolyDP(largest, eps, True)
        poly = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]

    flat = u8.ravel()
    if flat.size == 0:
        return poly, {"size": [0, 0], "counts": []}
    changes = np.nonzero(flat[1:] != flat[:-1])[0] + 1
    idx = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(idx).tolist()
    rle = {
        "size": [int(u8.shape[0]), int(u8.shape[1])],
        "start_val": int(flat[0]),
        "counts": runs,
    }
    return poly, rle


def decode_mask_rle(rle: Dict[str, Any]) -> np.ndarray:
    h, w = int(rle["size"][0]), int(rle["size"][1])
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8)
    out = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = int(rle.get("start_val", 0))
    for run in rle["counts"]:
        out[pos : pos + int(run)] = val
        pos += int(run)
        val = 1 - val
    return out.reshape((h, w))
