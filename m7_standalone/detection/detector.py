"""Object Detection Engine for M7: YOLOX (Apache-2.0), RTMDet-Ins (Apache-2.0), SSDlite (BSD-3).

Supports full-frame, ROI-restricted, overlapping tiled detection, multi-scale, batch inference,
and exact stage latency telemetry without silently altering original coordinates or source frames.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import cv2
import numpy as np
import torch

from m7_standalone.core.classes import get_coco_id_to_name, resolve_allowed_classes
from m7_standalone.core.types import DetectionRecord, M7AnalysisConfig, escalate_source_classification
from m7_standalone.core.validation import (
    check_regions_membership,
    ensure_bgr_uint8_for_inference,
    mask_to_polygon_and_rle,
    nms_boxes_xyxy,
)
from m7_standalone.inference.manager import M7InferenceManager, get_inference_manager


# Official 91-category TorchVision COCO mapping for ssdlite320_mobilenet_v3_large
TV_COCO_91_LABELS: Dict[int, str] = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus",
    7: "train", 8: "truck", 9: "boat", 10: "traffic light", 11: "fire hydrant",
    13: "stop sign", 14: "parking meter", 15: "bench", 16: "bird", 17: "cat",
    18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
    24: "zebra", 25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag",
    32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl",
    52: "banana", 53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake", 62: "chair",
    63: "couch", 64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet",
    72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard",
    77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors",
    88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}

_RTM_MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)
_RTM_STD_BGR = np.array([57.375, 57.12, 58.395], dtype=np.float32)


def _decode_yolox_raw(
    raw_out: np.ndarray,
    input_hw: Tuple[int, int],
    strides: Tuple[int, ...] = (8, 16, 32),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw YOLOX `(N, 85)` anchor-free outputs `(cx,cy,w,h)` when not pre-decoded."""
    preds = raw_out.copy()
    ih, iw = input_hw
    expected_rows = sum((ih // s) * (iw // s) for s in strides)
    if preds.shape[0] == expected_rows:
        grids = []
        expanded_strides = []
        for s in strides:
            hs, ws = ih // s, iw // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((*grid.shape[:2], 1), s, dtype=np.float32))
        grid_cat = np.concatenate(grids, axis=1)[0]
        stride_cat = np.concatenate(expanded_strides, axis=1)[0]
        preds[:, :2] = (preds[:, :2] + grid_cat) * stride_cat
        preds[:, 2:4] = np.exp(np.clip(preds[:, 2:4], -10.0, 10.0)) * stride_cat

    boxes_cxcywh = preds[:, :4]
    xyxy = np.empty_like(boxes_cxcywh)
    xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
    xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
    xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5
    xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5

    obj = preds[:, 4:5]
    cls_scores = preds[:, 5:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = (obj[:, 0] * cls_scores[np.arange(len(cls_ids)), cls_ids]).astype(np.float32)
    return xyxy, scores, cls_ids


def generate_tile_boxes(h: int, w: int, tile_size: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        return [(0, 0, w, h)]
    stride = max(64, tile_size - min(overlap, tile_size // 2))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    return [(x0, y0, min(w, x0 + tile_size), min(h, y0 + tile_size)) for y0 in ys for x0 in xs]


class M7ObjectDetector:
    """Runs detection and/or instance segmentation cleanly on single or tiled source frames."""

    def __init__(self, manager: Optional[M7InferenceManager] = None) -> None:
        self.mgr = manager or get_inference_manager()
        self.id_to_name = get_coco_id_to_name()

    def _infer_single_patch(
        self,
        patch_bgr: np.ndarray,
        model_id: str,
        runtime: str,
        device: str,
        conf_threshold: float,
        nms_iou_threshold: float,
        target_size: int,
        want_masks: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """Execute detector on one BGR uint8 crop; return source-crop boxes, scores, cls_ids, optional masks & telemetry."""
        t0 = time.perf_counter()
        entry = self.mgr.load_model(model_id, runtime=runtime, device=device)
        ph, pw = patch_bgr.shape[:2]

        if model_id in ("yolox_nano", "yolox_s"):
            # Static exported ONNX graph shapes: 416 for nano, 640 for s
            net_sz = 416 if model_id == "yolox_nano" else 640
            scale = min(net_sz / max(1, ph), net_sz / max(1, pw))
            nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
            resized = cv2.resize(patch_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((net_sz, net_sz, 3), 114, dtype=np.uint8)
            canvas[:nh, :nw] = resized
            inp = np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32)
            t1 = time.perf_counter()
            outs = self.mgr.run_onnx_like(entry, inp)
            t2 = time.perf_counter()
            xyxy, scores, cls_ids = _decode_yolox_raw(outs[0][0], (net_sz, net_sz))
            keep_mask = scores >= conf_threshold
            boxes_k = xyxy[keep_mask] / scale
            scores_k = scores[keep_mask]
            cls_k = cls_ids[keep_mask]
            kept = nms_boxes_xyxy(boxes_k, scores_k, cls_k, iou_thresh=nms_iou_threshold)
            boxes_f = boxes_k[kept] if kept else np.zeros((0, 4), dtype=np.float32)
            scores_f = scores_k[kept] if kept else np.zeros((0,), dtype=np.float32)
            cls_f = cls_k[kept] if kept else np.zeros((0,), dtype=np.int64)
            masks_f = None
            t3 = time.perf_counter()
            tel = {
                "model_id": model_id,
                "weights_sha256": entry.weights_sha256,
                "inference_resolution": (net_sz, net_sz),
                "preprocess_ms": round((t1 - t0) * 1000.0, 2),
                "inference_ms": round((t2 - t1) * 1000.0, 2),
                "postprocess_ms": round((t3 - t2) * 1000.0, 2),
                "runtime": entry.runtime,
                "device": entry.device,
            }
            return boxes_f, scores_f, cls_f, masks_f, tel

        if model_id == "rtmdet_ins_tiny":
            net_sz = 640
            scale = min(net_sz / max(1, pw), net_sz / max(1, ph))
            nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
            resized = cv2.resize(patch_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((net_sz, net_sz, 3), 114, dtype=np.uint8)
            canvas[:nh, :nw] = resized
            x = ((canvas.astype(np.float32) - _RTM_MEAN_BGR) / _RTM_STD_BGR).transpose(2, 0, 1)[None]
            t1 = time.perf_counter()
            dets, labels, masks = self.mgr.run_onnx_like(entry, x)
            t2 = time.perf_counter()
            dets_0 = dets[0]
            labels_0 = labels[0]
            masks_0 = masks[0] if masks.ndim == 4 else masks

            boxes_list: List[List[float]] = []
            scores_list: List[float] = []
            cls_list: List[int] = []
            masks_list: List[np.ndarray] = []
            for idx, (lbl, det) in enumerate(zip(labels_0, dets_0)):
                sc = float(det[4])
                if sc < conf_threshold:
                    continue
                boxes_list.append([
                    float(np.clip(det[0] / scale, 0.0, pw - 1)),
                    float(np.clip(det[1] / scale, 0.0, ph - 1)),
                    float(np.clip(det[2] / scale, 0.0, pw - 1)),
                    float(np.clip(det[3] / scale, 0.0, ph - 1)),
                ])
                scores_list.append(sc)
                cls_list.append(int(lbl))
                if want_masks and idx < len(masks_0):
                    m_crop = masks_0[idx][:nh, :nw]
                    m_full = cv2.resize(m_crop.astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR) > 0.5
                    masks_list.append(m_full)
            boxes_arr = np.asarray(boxes_list, dtype=np.float32) if boxes_list else np.zeros((0, 4), dtype=np.float32)
            scores_arr = np.asarray(scores_list, dtype=np.float32) if scores_list else np.zeros((0,), dtype=np.float32)
            cls_arr = np.asarray(cls_list, dtype=np.int64) if cls_list else np.zeros((0,), dtype=np.int64)
            kept = nms_boxes_xyxy(boxes_arr, scores_arr, cls_arr, iou_thresh=nms_iou_threshold) if len(boxes_arr) else []
            boxes_f = boxes_arr[kept] if kept else np.zeros((0, 4), dtype=np.float32)
            scores_f = scores_arr[kept] if kept else np.zeros((0,), dtype=np.float32)
            cls_f = cls_arr[kept] if kept else np.zeros((0,), dtype=np.int64)
            masks_f = np.stack([masks_list[i] for i in kept], axis=0) if (want_masks and kept and masks_list) else None
            t3 = time.perf_counter()
            tel = {
                "model_id": model_id,
                "weights_sha256": entry.weights_sha256,
                "inference_resolution": (net_sz, net_sz),
                "preprocess_ms": round((t1 - t0) * 1000.0, 2),
                "inference_ms": round((t2 - t1) * 1000.0, 2),
                "postprocess_ms": round((t3 - t2) * 1000.0, 2),
                "runtime": entry.runtime,
                "device": entry.device,
            }
            return boxes_f, scores_f, cls_f, masks_f, tel

        if model_id == "ssdlite320_mobilenet_v3":
            rgb = patch_bgr[:, :, ::-1].copy()
            ten = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            if entry.device == "CUDA":
                ten = ten.to("cuda")
            t1 = time.perf_counter()
            with torch.inference_mode():
                out = entry.handle([ten])[0]
            t2 = time.perf_counter()
            sc_all = out["scores"].detach().cpu().numpy()
            keep = sc_all >= conf_threshold
            boxes_arr = out["boxes"].detach().cpu().numpy()[keep].astype(np.float32)
            scores_arr = sc_all[keep].astype(np.float32)
            raw_labels = out["labels"].detach().cpu().numpy()[keep].astype(np.int64)
            # Map TV COCO-91 ID -> standard 0..79 index using name lookup
            name_to_80 = {name: i for i, name in self.id_to_name.items()}
            cls_80 = np.asarray(
                [name_to_80.get(TV_COCO_91_LABELS.get(int(rl), "unknown"), -1) for rl in raw_labels],
                dtype=np.int64,
            )
            valid = cls_80 >= 0
            boxes_arr, scores_arr, cls_80 = boxes_arr[valid], scores_arr[valid], cls_80[valid]
            kept = nms_boxes_xyxy(boxes_arr, scores_arr, cls_80, iou_thresh=nms_iou_threshold) if len(boxes_arr) else []
            boxes_f = boxes_arr[kept] if kept else np.zeros((0, 4), dtype=np.float32)
            scores_f = scores_arr[kept] if kept else np.zeros((0,), dtype=np.float32)
            cls_f = cls_80[kept] if kept else np.zeros((0,), dtype=np.int64)
            t3 = time.perf_counter()
            tel = {
                "model_id": model_id,
                "weights_sha256": entry.weights_sha256,
                "inference_resolution": (320, 320),
                "preprocess_ms": round((t1 - t0) * 1000.0, 2),
                "inference_ms": round((t2 - t1) * 1000.0, 2),
                "postprocess_ms": round((t3 - t2) * 1000.0, 2),
                "runtime": entry.runtime,
                "device": entry.device,
            }
            return boxes_f, scores_f, cls_f, None, tel

        raise KeyError(f"Unsupported detector model_id: {model_id}")

    def detect_frame(
        self,
        frame: np.ndarray,
        cfg: M7AnalysisConfig,
        *,
        frame_index: int = 0,
        pts_us: Optional[int] = None,
        bit_depth: int = 8,
    ) -> Tuple[List[DetectionRecord], Dict[str, Any]]:
        if not cfg.enable_detection and not cfg.enable_segmentation:
            return [], {"preprocess_ms": 0.0, "inference_ms": 0.0, "postprocess_ms": 0.0, "skipped": True}

        bgr8, converted_8bit = ensure_bgr_uint8_for_inference(frame, bit_depth=bit_depth)
        h, w = bgr8.shape[:2]
        allowed = resolve_allowed_classes(cfg.target_group, cfg.custom_classes)

        active_model = cfg.seg_model_id if cfg.enable_segmentation and cfg.model_id != "rtmdet_ins_tiny" else cfg.model_id
        if cfg.enable_segmentation and not cfg.enable_detection:
            active_model = cfg.seg_model_id
        want_masks = bool(cfg.enable_segmentation and active_model == "rtmdet_ins_tiny")

        patches: List[Tuple[int, int, int, int]]
        if cfg.enable_tiling and (w > cfg.tile_size or h > cfg.tile_size):
            patches = generate_tile_boxes(h, w, cfg.tile_size, cfg.tile_overlap)
        else:
            patches = [(0, 0, w, h)]

        scales = [1.0, 1.4] if cfg.multi_scale else [1.0]

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_cls: List[np.ndarray] = []
        all_masks: List[Optional[np.ndarray]] = []
        pre_ms = 0.0
        inf_ms = 0.0
        post_ms = 0.0
        last_tel: Dict[str, Any] = {}

        for x0, y0, x1, y1 in patches:
            crop = bgr8[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            for sc in scales:
                if abs(sc - 1.0) > 1e-3:
                    scaled_crop = cv2.resize(crop, (max(16, int(round(cw * sc))), max(16, int(round(ch * sc)))), interpolation=cv2.INTER_LINEAR)
                else:
                    scaled_crop = crop
                b, s, c, mks, tel = self._infer_single_patch(
                    scaled_crop,
                    active_model,
                    cfg.runtime,
                    cfg.device,
                    cfg.conf_threshold,
                    cfg.nms_iou_threshold,
                    cfg.input_size,
                    want_masks=want_masks,
                )
                pre_ms += float(tel["preprocess_ms"])
                inf_ms += float(tel["inference_ms"])
                post_ms += float(tel["postprocess_ms"])
                last_tel = tel
                if len(b) == 0:
                    continue
                b = b.copy() / sc
                b[:, 0] = np.clip(b[:, 0] + x0, 0, w - 1)
                b[:, 1] = np.clip(b[:, 1] + y0, 0, h - 1)
                b[:, 2] = np.clip(b[:, 2] + x0, 0, w - 1)
                b[:, 3] = np.clip(b[:, 3] + y0, 0, h - 1)
                all_boxes.append(b)
                all_scores.append(s)
                all_cls.append(c)
                if mks is not None:
                    for mk in mks:
                        full_mask = np.zeros((h, w), dtype=np.uint8)
                        mk_crop = cv2.resize(mk.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) if abs(sc - 1.0) > 1e-3 else mk.astype(np.uint8)
                        full_mask[y0:y1, x0:x1] = mk_crop
                        all_masks.append(full_mask)
                else:
                    all_masks.extend([None] * len(b))

        if not all_boxes:
            return [], {
                **last_tel,
                "preprocess_ms": round(pre_ms, 2),
                "inference_ms": round(inf_ms, 2),
                "postprocess_ms": round(post_ms, 2),
                "tiles_evaluated": len(patches),
                "converted_8bit_input": converted_8bit,
            }

        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_cls = np.concatenate(all_cls, axis=0)
        kept = nms_boxes_xyxy(cat_boxes, cat_scores, cat_cls, iou_thresh=cfg.nms_iou_threshold)

        # Optional separate segmentation pass ONLY when user selected a non-seg detector + enable_segmentation=True
        extra_seg_masks: List[Tuple[np.ndarray, int, np.ndarray]] = []
        if cfg.enable_segmentation and not want_masks and len(kept) > 0:
            # Restrict segmentation cleanly to union ROI around detected boxes if boxes exist
            sb, ss, sc_ids, smks, stel = self._infer_single_patch(
                bgr8, cfg.seg_model_id, cfg.runtime, cfg.device, cfg.conf_threshold, cfg.nms_iou_threshold, 640, want_masks=True
            )
            inf_ms += float(stel.get("inference_ms", 0.0))
            if smks is not None:
                for si in range(len(sb)):
                    extra_seg_masks.append((sb[si], int(sc_ids[si]), smks[si].astype(np.uint8)))

        src_cls_tag = escalate_source_classification(cfg.source_artifact_tier, True)
        records: List[DetectionRecord] = []
        base_warnings: List[str] = []
        if cfg.source_artifact_tier.lower() == "lead":
            base_warnings.append("LEAD_INPUT_ANALYSIS: Detection ran on AI-reconstructed LEAD footage; verify against original raw frame.")
        if cfg.multi_scale or len(patches) > 1:
            base_warnings.append(f"TILED_OR_MULTISCALE: Evaluated {len(patches)} spatial tile(s) at {scales}; source coords preserved.")
        if converted_8bit:
            base_warnings.append(f"BIT_DEPTH_DERIVATIVE_FOR_MODEL: Converted {bit_depth}-bit source to 8-bit BGR input tensor while retaining native evidence.")

        for k_idx in kept:
            bx = [round(float(v), 2) for v in cat_boxes[k_idx].tolist()]
            if bx[2] - bx[0] < 2 or bx[3] - bx[1] < 2:
                continue
            cid = int(cat_cls[k_idx])
            cname = self.id_to_name.get(cid, f"class_{cid}")
            if allowed is not None and cname.lower() not in allowed:
                continue
            in_zone, matched_rois = check_regions_membership(bx, cfg.regions)
            if not in_zone:
                continue

            mask_poly = None
            mask_rle = None
            mask_area = None
            raw_mk = all_masks[k_idx]
            if raw_mk is None and extra_seg_masks:
                # Match best segmentation mask by IoU & class
                best_iou = 0.35
                for sb_box, sb_cid, sb_mk in extra_seg_masks:
                    if sb_cid != cid:
                        continue
                    ix1, iy1 = max(bx[0], sb_box[0]), max(bx[1], sb_box[1])
                    ix2, iy2 = min(bx[2], sb_box[2]), min(bx[3], sb_box[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_u = max(1e-6, (bx[2]-bx[0])*(bx[3]-bx[1]) + (sb_box[2]-sb_box[0])*(sb_box[3]-sb_box[1]) - inter)
                    if inter / area_u > best_iou:
                        best_iou = inter / area_u
                        raw_mk = sb_mk
            if raw_mk is not None:
                mask_area = int((raw_mk > 0).sum())
                mask_poly, mask_rle = mask_to_polygon_and_rle(raw_mk)

            records.append(
                DetectionRecord(
                    detection_id=f"det_{frame_index}_{uuid.uuid4().hex[:6]}",
                    frame_index=int(frame_index),
                    pts_us=pts_us,
                    class_id=cid,
                    class_name=cname,
                    bbox_xyxy=bx,
                    raw_score=round(float(cat_scores[k_idx]), 4),
                    model_id=str(last_tel.get("model_id", active_model)),
                    model_sha256=str(last_tel.get("weights_sha256", "")),
                    inference_resolution=last_tel.get("inference_resolution", (cfg.input_size, cfg.input_size)),
                    mask_polygon=mask_poly,
                    mask_area_px=mask_area,
                    mask_rle=mask_rle,
                    roi_ids=matched_rois,
                    source_classification=src_cls_tag,
                    enhancement_status="enhanced_lead_observed" if cfg.source_artifact_tier.lower() == "lead" else "original_observed",
                    warnings=list(base_warnings),
                )
            )

        return records, {
            **last_tel,
            "preprocess_ms": round(pre_ms, 2),
            "inference_ms": round(inf_ms, 2),
            "postprocess_ms": round(post_ms, 2),
            "tiles_evaluated": len(patches),
            "tiled": bool(cfg.enable_tiling),
            "segmentation_enabled": bool(cfg.enable_segmentation or active_model == "rtmdet_ins_tiny"),
            "converted_8bit_input": converted_8bit,
        }
