"""Standalone Face & Landmark Detection (YuNet MIT, SCRFD-500m-BN Apache-2.0, Manual ROI, Optional M7 Person Zoom)."""

from __future__ import annotations

import math
from threading import RLock
from typing import List, Optional, Tuple

import cv2
import numpy as np

from m9_standalone.core.types import FaceDetectionRecord, FaceLandmarks5Pt
from m9_standalone.inference.manager import get_inference_manager
from m9_standalone.landmarks.validator import parse_yunet_landmarks
from m9_standalone.models.registry import M9_MODEL_REGISTRY


_DETECT_LOCK = RLock()


def _model_sha(detector_id: str) -> str:
    spec = M9_MODEL_REGISTRY.get(detector_id)
    return spec.expected_sha256 if spec else "operator_manual"


def _clip_box(box: List[float], w: int, h: int) -> List[float]:
    x1 = max(0.0, min(float(w - 1), float(box[0])))
    y1 = max(0.0, min(float(h - 1), float(box[1])))
    x2 = max(x1 + 1.0, min(float(w), float(box[2])))
    y2 = max(y1 + 1.0, min(float(h), float(box[3])))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.40) -> List[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _detect_yunet_opencv(
    img_bgr: np.ndarray,
    *,
    frame_index: int,
    pts_us: Optional[int],
    orig_wh: Tuple[int, int],
    score_thresh: float,
    nms_thresh: float,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale_back: float = 1.0,
) -> List[FaceDetectionRecord]:
    h, w = img_bgr.shape[:2]
    det_obj, _ = get_inference_manager().load_model("yunet_2023mar", runtime="opencv_yn")
    with _DETECT_LOCK:
        det_obj.setInputSize((int(w), int(h)))
        det_obj.setScoreThreshold(float(score_thresh))
        det_obj.setNMSThreshold(float(nms_thresh))
        _, faces = det_obj.detect(img_bgr)

    if faces is None or len(faces) == 0:
        return []

    ox, oy = offset_xy
    sha = _model_sha("yunet_2023mar")
    records: List[FaceDetectionRecord] = []
    for row in faces:
        bx, by, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        conf = float(row[14]) if len(row) > 14 else 0.5
        raw_box = [
            ox + bx * scale_back,
            oy + by * scale_back,
            ox + (bx + bw) * scale_back,
            oy + (by + bh) * scale_back,
        ]
        scaled_row = row.copy()
        for j in range(4, 14, 2):
            scaled_row[j] = ox + float(row[j]) * scale_back
            scaled_row[j + 1] = oy + float(row[j + 1]) * scale_back
        lm = parse_yunet_landmarks(scaled_row, raw_box)
        lims = [lm.rejection_reason] if (lm is not None and lm.rejection_reason) else []
        records.append(
            FaceDetectionRecord(
                face_region_id="face_0",
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=raw_box,
                raw_score=round(conf, 4),
                detector_id="yunet_2023mar",
                detector_sha256=sha,
                input_resolution=orig_wh,
                proposal_source="face_detector",
                landmarks=lm,
                limitations=lims,
            )
        )
    return records


_YUNET_CANONICAL_NAMES = [
    "cls_8", "cls_16", "cls_32",
    "obj_8", "obj_16", "obj_32",
    "bbox_8", "bbox_16", "bbox_32",
    "kps_8", "kps_16", "kps_32",
]
_SCRFD_CANONICAL_NAMES = ["score_8", "score_16", "score_32", "bbox_8", "bbox_16", "bbox_32"]


def _ov_output_names(model_obj, expected_names: List[str]) -> List[str]:
    resolved: List[str] = []
    for idx, port in enumerate(model_obj.outputs):
        names = sorted(port.get_names()) if hasattr(port, "get_names") else []
        matched = next((n for n in names if n in expected_names), None)
        if matched is None:
            matched = port.get_any_name()
        if matched not in expected_names and idx < len(expected_names):
            matched = expected_names[idx]
        resolved.append(matched)
    return resolved


def _decode_yunet_onnx_outputs(
    outs: List[np.ndarray],
    out_names: List[str],
    *,
    inp_w: int,
    inp_h: int,
    score_thresh: float,
    nms_thresh: float,
) -> List[Tuple[List[float], List[float], float]]:
    """Decode YuNet 2023mar raw ONNX outputs (cls/obj/bbox/kps across strides 8,16,32)."""
    by_name = {name: arr for name, arr in zip(out_names, outs)}
    strides = [8, 16, 32]
    all_boxes: List[List[float]] = []
    all_kps: List[List[float]] = []
    all_scores: List[float] = []

    for stride in strides:
        cls = by_name[f"cls_{stride}"][0]
        obj = by_name[f"obj_{stride}"][0]
        bbox = by_name[f"bbox_{stride}"][0]
        kps = by_name[f"kps_{stride}"][0]
        score = np.sqrt(np.clip(cls[:, 0], 0.0, 1.0) * np.clip(obj[:, 0], 0.0, 1.0))
        keep_idx = np.where(score >= score_thresh)[0]
        if keep_idx.size == 0:
            continue
        cols = inp_w // stride
        for idx in keep_idx:
            r = int(idx) // cols
            c = int(idx) % cols
            cx = (c + bbox[idx, 0]) * stride
            cy = (r + bbox[idx, 1]) * stride
            bw = math.exp(float(bbox[idx, 2])) * stride
            bh = math.exp(float(bbox[idx, 3])) * stride
            x1 = cx - bw * 0.5
            y1 = cy - bh * 0.5
            x2 = cx + bw * 0.5
            y2 = cy + bh * 0.5
            pts: List[float] = []
            for n in range(5):
                px = (c + float(kps[idx, 2 * n])) * stride
                py = (r + float(kps[idx, 2 * n + 1])) * stride
                pts.extend([px, py])
            all_boxes.append([x1, y1, x2, y2])
            all_kps.append(pts)
            all_scores.append(float(score[idx]))

    if not all_boxes:
        return []
    keep = _nms(np.asarray(all_boxes, dtype=np.float32), np.asarray(all_scores, dtype=np.float32), iou_thresh=nms_thresh)
    return [(all_boxes[i], all_kps[i], all_scores[i]) for i in keep]


def _detect_yunet_ort_or_ov(
    img_bgr: np.ndarray,
    *,
    frame_index: int,
    pts_us: Optional[int],
    orig_wh: Tuple[int, int],
    runtime: str,
    score_thresh: float,
    nms_thresh: float,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale_back: float = 1.0,
) -> List[FaceDetectionRecord]:
    inp_size = 640
    h, w = img_bgr.shape[:2]
    det_scale = min(inp_size / float(w), inp_size / float(h))
    nw, nh = max(1, int(round(w * det_scale))), max(1, int(round(h * det_scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((inp_size, inp_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)

    model_obj, used_rt = get_inference_manager().load_model("yunet_2023mar", runtime=runtime)
    if used_rt == "onnxruntime":
        inp_name = model_obj.get_inputs()[0].name
        out_names = [o.name for o in model_obj.get_outputs()]
        outs = model_obj.run(out_names, {inp_name: blob})
    else:
        res = model_obj({0: blob})
        out_names = _ov_output_names(model_obj, _YUNET_CANONICAL_NAMES)
        outs = [res[o] for o in model_obj.outputs]

    decoded = _decode_yunet_onnx_outputs(
        outs, out_names, inp_w=inp_size, inp_h=inp_size, score_thresh=score_thresh, nms_thresh=nms_thresh
    )
    ox, oy = offset_xy
    inv = scale_back / max(det_scale, 1e-6)
    sha = _model_sha("yunet_2023mar")
    records: List[FaceDetectionRecord] = []
    for box, pts, sc in decoded:
        full_box = [ox + box[0] * inv, oy + box[1] * inv, ox + box[2] * inv, oy + box[3] * inv]
        row_mock = [full_box[0], full_box[1], full_box[2] - full_box[0], full_box[3] - full_box[1]]
        for p_idx in range(0, 10, 2):
            row_mock.append(ox + pts[p_idx] * inv)
            row_mock.append(oy + pts[p_idx + 1] * inv)
        row_mock.append(sc)
        lm = parse_yunet_landmarks(np.asarray(row_mock, dtype=np.float32), full_box)
        lims = [lm.rejection_reason] if (lm is not None and lm.rejection_reason) else []
        records.append(
            FaceDetectionRecord(
                face_region_id="face_0",
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=full_box,
                raw_score=round(sc, 4),
                detector_id=f"yunet_2023mar:{used_rt}",
                detector_sha256=sha,
                input_resolution=orig_wh,
                proposal_source="face_detector",
                landmarks=lm,
                limitations=lims,
            )
        )
    return records


def _detect_scrfd(
    img_bgr: np.ndarray,
    *,
    frame_index: int,
    pts_us: Optional[int],
    orig_wh: Tuple[int, int],
    runtime: str,
    score_thresh: float,
    nms_thresh: float,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale_back: float = 1.0,
) -> List[FaceDetectionRecord]:
    inp_size = 640
    h, w = img_bgr.shape[:2]
    det_scale = min(inp_size / float(w), inp_size / float(h))
    nw, nh = max(1, int(round(w * det_scale))), max(1, int(round(h * det_scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((inp_size, inp_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized

    img_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = ((img_rgb - 127.5) / 128.0).transpose(2, 0, 1)[None]

    rt = runtime if runtime in ("onnxruntime", "openvino") else "onnxruntime"
    model_obj, used_rt = get_inference_manager().load_model("scrfd_500m_bn", runtime=rt)
    if used_rt == "onnxruntime":
        inp_name = model_obj.get_inputs()[0].name
        out_names = [o.name for o in model_obj.get_outputs()]
        outs = model_obj.run(out_names, {inp_name: blob})
    else:
        res = model_obj({0: blob})
        out_names = _ov_output_names(model_obj, _SCRFD_CANONICAL_NAMES)
        outs = [res[o] for o in model_obj.outputs]

    by_name = {name: arr for name, arr in zip(out_names, outs)}
    strides = [8, 16, 32]
    num_anchors = 2
    all_boxes: List[List[float]] = []
    all_scores: List[float] = []

    for stride in strides:
        score_arr = by_name[f"score_{stride}"][0, :, 0]
        bbox_arr = by_name[f"bbox_{stride}"][0] * float(stride)
        feat_w = inp_size // stride
        feat_h = inp_size // stride
        shift_x, shift_y = np.meshgrid(np.arange(feat_w), np.arange(feat_h))
        anchor_centers = np.stack([shift_x, shift_y], axis=-1).reshape(-1, 2) * float(stride)
        anchor_centers = np.repeat(anchor_centers, num_anchors, axis=0)

        keep_idx = np.where(score_arr >= score_thresh)[0]
        for idx in keep_idx:
            cx, cy = anchor_centers[idx]
            all_boxes.append(
                [
                    float(cx - bbox_arr[idx, 0]),
                    float(cy - bbox_arr[idx, 1]),
                    float(cx + bbox_arr[idx, 2]),
                    float(cy + bbox_arr[idx, 3]),
                ]
            )
            all_scores.append(float(score_arr[idx]))

    if not all_boxes:
        return []
    keep = _nms(np.asarray(all_boxes, dtype=np.float32), np.asarray(all_scores, dtype=np.float32), iou_thresh=nms_thresh)
    ox, oy = offset_xy
    inv = scale_back / max(det_scale, 1e-6)
    sha = _model_sha("scrfd_500m_bn")
    records: List[FaceDetectionRecord] = []
    for idx in keep:
        b = all_boxes[idx]
        full_box = [ox + b[0] * inv, oy + b[1] * inv, ox + b[2] * inv, oy + b[3] * inv]
        records.append(
            FaceDetectionRecord(
                face_region_id="face_0",
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=full_box,
                raw_score=round(all_scores[idx], 4),
                detector_id=f"scrfd_500m_bn:{used_rt}",
                detector_sha256=sha,
                input_resolution=orig_wh,
                proposal_source="face_detector",
                landmarks=None,
                limitations=["SCRFD detector does not emit native 5-pt landmarks; YuNet crop landmark assist attempted."],
            )
        )
    return records


def _run_detector(
    img_bgr: np.ndarray,
    *,
    frame_index: int,
    pts_us: Optional[int],
    orig_wh: Tuple[int, int],
    detector_id: str,
    runtime: str,
    score_thresh: float,
    nms_thresh: float,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale_back: float = 1.0,
) -> List[FaceDetectionRecord]:
    if detector_id == "scrfd_500m_bn":
        return _detect_scrfd(
            img_bgr,
            frame_index=frame_index,
            pts_us=pts_us,
            orig_wh=orig_wh,
            runtime=runtime,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            offset_xy=offset_xy,
            scale_back=scale_back,
        )
    if runtime in ("onnxruntime", "openvino"):
        return _detect_yunet_ort_or_ov(
            img_bgr,
            frame_index=frame_index,
            pts_us=pts_us,
            orig_wh=orig_wh,
            runtime=runtime,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            offset_xy=offset_xy,
            scale_back=scale_back,
        )
    return _detect_yunet_opencv(
        img_bgr,
        frame_index=frame_index,
        pts_us=pts_us,
        orig_wh=orig_wh,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        offset_xy=offset_xy,
        scale_back=scale_back,
    )


def _supply_landmarks_via_yunet_zoom(frame_bgr: np.ndarray, box_xyxy: List[float]) -> Optional[FaceLandmarks5Pt]:
    h, w = frame_bgr.shape[:2]
    bw = box_xyxy[2] - box_xyxy[0]
    bh = box_xyxy[3] - box_xyxy[1]
    pad_x = bw * 0.35
    pad_y = bh * 0.35
    x1 = max(0, int(math.floor(box_xyxy[0] - pad_x)))
    y1 = max(0, int(math.floor(box_xyxy[1] - pad_y)))
    x2 = min(w, int(math.ceil(box_xyxy[2] + pad_x)))
    y2 = min(h, int(math.ceil(box_xyxy[3] + pad_y)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    scale = 256.0 / max(crop.shape[0], crop.shape[1]) if max(crop.shape[0], crop.shape[1]) < 160 else 1.0
    crop_up = (
        cv2.resize(crop, (max(16, int(round(crop.shape[1] * scale))), max(16, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_CUBIC)
        if abs(scale - 1.0) > 1e-3
        else crop
    )
    dets = _detect_yunet_ort_or_ov(
        crop_up,
        frame_index=0,
        pts_us=None,
        orig_wh=(w, h),
        runtime="onnxruntime",
        score_thresh=0.30,
        nms_thresh=0.40,
        offset_xy=(float(x1), float(y1)),
        scale_back=1.0 / scale,
    )
    if not dets:
        return None
    dets.sort(key=lambda d: d.raw_score, reverse=True)
    return dets[0].landmarks


def _m7_person_zoom_candidates(frame_bgr: np.ndarray) -> List[List[float]]:
    try:
        from m7_standalone.integration.adapter import M7DetectionConfig, M7FrameInput, M7StandaloneAdapter

        adapter = M7StandaloneAdapter()
        res = adapter.analyze_frame(
            M7FrameInput(frame=frame_bgr),
            M7DetectionConfig(target_group="people", conf_threshold=0.30),
        )
        boxes: List[List[float]] = []
        for det in getattr(res, "detections", []):
            if str(getattr(det, "class_name", "")).lower() != "person":
                continue
            x1, y1, x2, y2 = det.bbox_xyxy
            ph = max(8.0, y2 - y1)
            boxes.append([x1, y1, x2, y1 + ph * 0.55])
        return boxes[:6]
    except Exception:
        return []


def detect_faces_in_frame(
    frame_bgr: np.ndarray,
    *,
    frame_index: int = 0,
    pts_us: Optional[int] = None,
    detector_id: str = "yunet_2023mar",
    runtime: str = "onnxruntime",
    score_thresh: float = 0.45,
    nms_thresh: float = 0.35,
    roi_xyxy: Optional[List[float]] = None,
    manual_box_xyxy: Optional[List[float]] = None,
    enable_m7_person_zoom: bool = False,
    m7_person_boxes: Optional[List[List[float]]] = None,
    prefer_m7_person_rois: bool = False,
) -> List[FaceDetectionRecord]:
    """Detect faces using selected automatic detector, optional ROI zoom, M7 person zoom, or manual ROI."""
    h, w = frame_bgr.shape[:2]
    orig_wh = (int(w), int(h))

    if manual_box_xyxy is not None:
        clipped = _clip_box(manual_box_xyxy, w, h)
        lm = _supply_landmarks_via_yunet_zoom(frame_bgr, clipped)
        lims = [] if (lm and lm.accepted) else ["Manual facial box lacks validated 5-point landmarks; aspect-safe crop fallback applies."]
        return [
            FaceDetectionRecord(
                face_region_id="face_manual_0",
                frame_index=frame_index,
                pts_us=pts_us,
                bbox_xyxy=clipped,
                raw_score=1.0,
                detector_id="manual_operator",
                detector_sha256="operator_manual",
                input_resolution=orig_wh,
                proposal_source="manual_roi",
                landmarks=lm,
                limitations=lims,
            )
        ]

    if detector_id == "manual_only":
        if roi_xyxy is not None:
            clipped = _clip_box(roi_xyxy, w, h)
            lm = _supply_landmarks_via_yunet_zoom(frame_bgr, clipped)
            lims = [] if (lm and lm.accepted) else ["Manual ROI without validated 5-point landmarks; aspect-safe crop fallback applies."]
            return [
                FaceDetectionRecord(
                    face_region_id="face_roi_0",
                    frame_index=frame_index,
                    pts_us=pts_us,
                    bbox_xyxy=clipped,
                    raw_score=1.0,
                    detector_id="manual_only",
                    detector_sha256="operator_manual",
                    input_resolution=orig_wh,
                    proposal_source="manual_roi",
                    landmarks=lm,
                    limitations=lims,
                )
            ]
        return []

    results: List[FaceDetectionRecord] = []
    if roi_xyxy is not None:
        rx1, ry1, rx2, ry2 = _clip_box(roi_xyxy, w, h)
        x1, y1, x2, y2 = int(math.floor(rx1)), int(math.floor(ry1)), int(math.ceil(rx2)), int(math.ceil(ry2))
        roi_crop = frame_bgr[y1:y2, x1:x2]
        if roi_crop.size > 0:
            scale = 256.0 / max(roi_crop.shape[0], roi_crop.shape[1]) if max(roi_crop.shape[0], roi_crop.shape[1]) < 160 else 1.0
            zoom_crop = (
                cv2.resize(roi_crop, (max(16, int(round(roi_crop.shape[1] * scale))), max(16, int(round(roi_crop.shape[0] * scale)))), interpolation=cv2.INTER_CUBIC)
                if abs(scale - 1.0) > 1e-3
                else roi_crop
            )
            results = _run_detector(
                zoom_crop,
                frame_index=frame_index,
                pts_us=pts_us,
                orig_wh=orig_wh,
                detector_id=detector_id,
                runtime=runtime,
                score_thresh=score_thresh,
                nms_thresh=nms_thresh,
                offset_xy=(float(x1), float(y1)),
                scale_back=1.0 / scale,
            )
            for r in results:
                r.proposal_source = "manual_roi"
    else:
        used_person_rois_first = False
        if prefer_m7_person_rois and m7_person_boxes:
            used_person_rois_first = True
            for pbox in m7_person_boxes:
                px1, py1, px2, py2 = _clip_box(
                    [pbox[0], pbox[1], pbox[2], pbox[1] + (pbox[3] - pbox[1]) * 0.58],
                    w,
                    h,
                )
                x1, y1, x2, y2 = int(px1), int(py1), int(px2), int(py2)
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                scale = 256.0 / max(crop.shape[0], crop.shape[1]) if max(crop.shape[0], crop.shape[1]) < 160 else 1.0
                zoom = (
                    cv2.resize(crop, (max(16, int(round(crop.shape[1] * scale))), max(16, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_CUBIC)
                    if abs(scale - 1.0) > 1e-3
                    else crop
                )
                sub_hits = _run_detector(
                    zoom,
                    frame_index=frame_index,
                    pts_us=pts_us,
                    orig_wh=orig_wh,
                    detector_id=detector_id,
                    runtime=runtime,
                    score_thresh=score_thresh,
                    nms_thresh=nms_thresh,
                    offset_xy=(float(x1), float(y1)),
                    scale_back=1.0 / scale,
                )
                for sh in sub_hits:
                    sh.proposal_source = "m7_person_roi"
                results.extend(sub_hits)

        if not results:
            results = _run_detector(
                frame_bgr,
                frame_index=frame_index,
                pts_us=pts_us,
                orig_wh=orig_wh,
                detector_id=detector_id,
                runtime=runtime,
                score_thresh=score_thresh,
                nms_thresh=nms_thresh,
            )

    if not results and enable_m7_person_zoom and roi_xyxy is None:
        person_rois = (
            [[pb[0], pb[1], pb[2], pb[1] + (pb[3] - pb[1]) * 0.58] for pb in m7_person_boxes]
            if m7_person_boxes is not None
            else _m7_person_zoom_candidates(frame_bgr)
        )
        for pbox in person_rois:
            px1, py1, px2, py2 = _clip_box(pbox, w, h)
            x1, y1, x2, y2 = int(px1), int(py1), int(px2), int(py2)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            scale = 256.0 / max(crop.shape[0], crop.shape[1]) if max(crop.shape[0], crop.shape[1]) < 160 else 1.0
            zoom = (
                cv2.resize(crop, (max(16, int(round(crop.shape[1] * scale))), max(16, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_CUBIC)
                if abs(scale - 1.0) > 1e-3
                else crop
            )
            sub_hits = _run_detector(
                zoom,
                frame_index=frame_index,
                pts_us=pts_us,
                orig_wh=orig_wh,
                detector_id=detector_id,
                runtime=runtime,
                score_thresh=max(0.28, score_thresh - 0.12),
                nms_thresh=nms_thresh,
                offset_xy=(float(x1), float(y1)),
                scale_back=1.0 / scale,
            )
            for sh in sub_hits:
                sh.proposal_source = "m7_person_roi"
            results.extend(sub_hits)

    if len(results) > 1:
        keep_idx = _nms(
            np.asarray([r.bbox_xyxy for r in results], dtype=np.float32),
            np.asarray([r.raw_score for r in results], dtype=np.float32),
            iou_thresh=nms_thresh,
        )
        results = [results[i] for i in keep_idx]

    ordered = sorted(
        results,
        key=lambda d: (d.raw_score, (d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1])),
        reverse=True,
    )
    for idx, rec in enumerate(ordered):
        rec.bbox_xyxy = _clip_box(rec.bbox_xyxy, w, h)
        rec.face_region_id = f"face_f{frame_index}_{idx}"
        if rec.landmarks is None:
            lm = _supply_landmarks_via_yunet_zoom(frame_bgr, rec.bbox_xyxy)
            if lm is not None:
                rec.landmarks = lm
                if lm.accepted:
                    rec.limitations = [l for l in rec.limitations if "YuNet crop" not in l]
    return ordered
