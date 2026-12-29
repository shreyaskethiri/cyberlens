"""Standalone plate detectors with optional M7 vehicle ROI proposals."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np

from m8_standalone.core.types import M8AnalysisConfig, PlateDetectionRecord
from m8_standalone.core.validation import bbox_iou_xyxy, ensure_bgr_uint8
from m8_standalone.inference.manager import M8InferenceManager, get_inference_manager


def _nms_single_cls(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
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
        ai = max(1e-6, (boxes[idx, 2] - boxes[idx, 0]) * (boxes[idx, 3] - boxes[idx, 1]))
        ar = np.maximum(1e-6, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
        iou = inter / np.maximum(1e-6, ai + ar - inter)
        order = rest[iou <= iou_thresh]
    return kept


class M8PlateDetector:
    """Detects license plates via YOLOv9/RT-DETR, optional M7 vehicle ROIs, or manual operator box fallback."""

    def __init__(self, mgr: Optional[M8InferenceManager] = None) -> None:
        self.mgr = mgr or get_inference_manager()
        self._m7_adapter = None

    def _get_m7_adapter(self):
        if self._m7_adapter is None:
            try:
                from m7_standalone.integration import M7StandaloneAdapter
                self._m7_adapter = M7StandaloneAdapter()
            except Exception:
                self._m7_adapter = False
        return None if self._m7_adapter is False else self._m7_adapter

    def _run_model_on_bgr(
        self,
        bgr: np.ndarray,
        model_id: str,
        runtime: str,
        device: str,
        conf_thresh: float,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        h0, w0 = bgr.shape[:2]
        entry = self.mgr.get_model(model_id, runtime=runtime, device=device)
        t0 = time.perf_counter()

        if model_id in {"yolov9_t384_plate", "yolov9_s608_plate"}:
            sz = 384 if model_id == "yolov9_t384_plate" else 608
            # Letterbox resize keeping aspect ratio for authentic license plate proportions
            scale = min(sz / max(1, w0), sz / max(1, h0))
            nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
            resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
            dw = (sz - nw) // 2
            dh = (sz - nh) // 2
            canvas[dh : dh + nh, dw : dw + nw] = resized
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)

            if entry.runtime == "openvino":
                ir = entry.handle["compiled"].create_infer_request()
                out_map = ir.infer({0: inp})
                out0 = np.asarray(list(out_map.values())[0])
            else:
                out0 = np.asarray(entry.handle["session"].run(None, {entry.handle["input_name"]: inp})[0])

            boxes_list, scores_list = [], []
            if out0.ndim == 2 and out0.shape[1] >= 7:
                for row in out0:
                    sc = float(row[6])
                    if sc < conf_thresh:
                        continue
                    x1 = np.clip((float(row[1]) - dw) / scale, 0.0, float(w0))
                    y1 = np.clip((float(row[2]) - dh) / scale, 0.0, float(h0))
                    x2 = np.clip((float(row[3]) - dw) / scale, 0.0, float(w0))
                    y2 = np.clip((float(row[4]) - dh) / scale, 0.0, float(h0))
                    if x2 - x1 >= 6 and y2 - y1 >= 4:
                        boxes_list.append([x1, y1, x2, y2])
                        scores_list.append(sc)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            boxes = np.asarray(boxes_list, dtype=np.float32) if boxes_list else np.zeros((0, 4), dtype=np.float32)
            scores = np.asarray(scores_list, dtype=np.float32) if scores_list else np.zeros((0,), dtype=np.float32)
            return boxes, scores, {"model_id": model_id, "sha256": entry.weights_sha256, "runtime": entry.runtime, "device": entry.device, "ms": round(inf_ms, 2)}

        # plate_rtdetr (`[1, 3, 640, 640]`, ImageNet normalization, logits + cxcywh [0,1])
        sz = 640
        resized = cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
        if entry.runtime == "openvino":
            ir = entry.handle["compiled"].create_infer_request()
            out_vals = list(ir.infer({0: inp}).values())
            logits = np.asarray(out_vals[0])[0]
            pboxes = np.asarray(out_vals[1])[0]
        else:
            outs = entry.handle["session"].run(None, {entry.handle["input_name"]: inp})
            logits = np.asarray(outs[0])[0]
            pboxes = np.asarray(outs[1])[0]

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -30.0, 30.0)))
        keep_mask = probs >= conf_thresh
        sel_p = probs[keep_mask]
        sel_b = pboxes[keep_mask]
        boxes_list, scores_list = [], []
        for sc, (cx, cy, bw, bh) in zip(sel_p.tolist(), sel_b.tolist()):
            x1 = np.clip((cx - 0.5 * bw) * w0, 0.0, float(w0))
            y1 = np.clip((cy - 0.5 * bh) * h0, 0.0, float(h0))
            x2 = np.clip((cx + 0.5 * bw) * w0, 0.0, float(w0))
            y2 = np.clip((cy + 0.5 * bh) * h0, 0.0, float(h0))
            if x2 - x1 >= 6 and y2 - y1 >= 4:
                boxes_list.append([x1, y1, x2, y2])
                scores_list.append(float(sc))
        inf_ms = (time.perf_counter() - t0) * 1000.0
        boxes = np.asarray(boxes_list, dtype=np.float32) if boxes_list else np.zeros((0, 4), dtype=np.float32)
        scores = np.asarray(scores_list, dtype=np.float32) if scores_list else np.zeros((0,), dtype=np.float32)
        return boxes, scores, {"model_id": model_id, "sha256": entry.weights_sha256, "runtime": entry.runtime, "device": entry.device, "ms": round(inf_ms, 2)}

    def detect_plates_in_frame(
        self,
        frame: np.ndarray,
        cfg: M8AnalysisConfig,
        *,
        frame_index: int = 0,
        pts_us: Optional[int] = None,
        bit_depth: int = 8,
        m7_vehicle_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[PlateDetectionRecord], Dict[str, Any]]:
        """Detect license plates across full-frame, optional M7 vehicle ROIs, or manual bbox fallback."""
        bgr8, converted = ensure_bgr_uint8(frame, bit_depth=bit_depth)
        h, w = bgr8.shape[:2]

        # Explicit manual box override / fallback
        if cfg.detector_id == "manual_only" or cfg.manual_bbox_xyxy is not None:
            if cfg.manual_bbox_xyxy and len(cfg.manual_bbox_xyxy) == 4:
                x1, y1, x2, y2 = [float(v) for v in cfg.manual_bbox_xyxy]
                rec = PlateDetectionRecord(
                    plate_det_id=f"pdet_man_{frame_index}_{uuid.uuid4().hex[:6]}",
                    frame_index=frame_index,
                    pts_us=pts_us,
                    bbox_xyxy=[max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)],
                    raw_score=1.0,
                    detector_id="manual_roi",
                    detector_sha256="manual",
                    proposal_source="manual_roi",
                    source_classification="evidentiary",
                    warnings=["MANUAL_ROI_SUPPLY: Operator specified plate bounding box manually."],
                )
                return [rec], {"detector_id": "manual_roi", "ms": 0.0, "converted_8bit": converted, "inference_calls": 0, "roi_inference_calls": 0}

        all_boxes: List[List[float]] = []
        all_scores: List[float] = []
        all_meta: List[Tuple[str, Optional[str], Optional[List[float]], Optional[str]]] = []

        b_full, s_full, tel = self._run_model_on_bgr(
            bgr8, cfg.detector_id, cfg.detector_runtime, cfg.device, cfg.detector_conf
        )
        tel = dict(tel)
        roi_inference_calls = 0
        for bx, sc in zip(b_full.tolist(), s_full.tolist()):
            all_boxes.append(bx)
            all_scores.append(float(sc))
            all_meta.append(("plate_detector", None, None, None))

        # Optionally run M7 vehicle detection / consume supplied M7 vehicle boxes for small-plate zoom
        veh_proposals = list(m7_vehicle_boxes) if m7_vehicle_boxes is not None else []
        if m7_vehicle_boxes is None and cfg.use_m7_vehicle_proposals:
            m7 = self._get_m7_adapter()
            if m7 is not None:
                try:
                    from m7_standalone.integration import M7DetectionConfig, M7FrameInput
                    m7_res = m7.analyze_frame(
                        M7FrameInput(frame=bgr8, frame_index=frame_index, pts_us=pts_us),
                        M7DetectionConfig(model_id="yolox_nano", runtime="onnxruntime", target_group="vehicles", conf_threshold=0.35),
                    )
                    for vd in m7_res.detections:
                        veh_proposals.append(
                            {
                                "track_id": None,
                                "class_name": vd.class_name,
                                "bbox_xyxy": vd.bbox_xyxy,
                            }
                        )
                except Exception:
                    pass

        for vp in veh_proposals:
            vb = vp["bbox_xyxy"]
            if len(vb) != 4 or not np.all(np.isfinite(vb)) or vb[0] < 0 or vb[1] < 0 or vb[2] > w or vb[3] > h or vb[2] <= vb[0] or vb[3] <= vb[1]:
                raise ValueError("M7 vehicle proposal has an invalid frame-local bounding box")
            vw, vh = float(vb[2] - vb[0]), float(vb[3] - vb[1])
            if vw < 40 or vh < 30:
                continue
            x0 = max(0, int(np.floor(vb[0] - 0.04 * vw)))
            y0 = max(0, int(np.floor(vb[1] - 0.04 * vh)))
            x1 = min(w, int(np.ceil(vb[2] + 0.04 * vw)))
            y1 = min(h, int(np.ceil(vb[3] + 0.04 * vh)))
            crop = bgr8[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            cb, cs, _ = self._run_model_on_bgr(crop, cfg.detector_id, cfg.detector_runtime, cfg.device, cfg.detector_conf)
            roi_inference_calls += 1
            for lbox, lsc in zip(cb.tolist(), cs.tolist()):
                gbox = [float(lbox[0] + x0), float(lbox[1] + y0), float(lbox[2] + x0), float(lbox[3] + y0)]
                all_boxes.append(gbox)
                all_scores.append(float(lsc))
                all_meta.append(("m7_vehicle_roi", str(vp["track_id"]) if vp.get("track_id") is not None else None, list(vb), vp.get("class_name")))

        tel["inference_calls"] = 1 + roi_inference_calls
        tel["roi_inference_calls"] = roi_inference_calls
        if not all_boxes:
            return [], tel

        b_arr = np.asarray(all_boxes, dtype=np.float32)
        s_arr = np.asarray(all_scores, dtype=np.float32)
        kept_idx = _nms_single_cls(b_arr, s_arr, cfg.detector_nms_iou)

        # Link any surviving full-frame plate to containing M7 vehicle box if present
        records: List[PlateDetectionRecord] = []
        src_cls = "ai_reconstructed_input_analysis" if cfg.source_artifact_tier.lower() == "lead" else "neural_analysis"
        for k in kept_idx:
            bx = [round(float(v), 2) for v in b_arr[k].tolist()]
            prop_src, _m7_tid, _m7_vb, _m7_vc = all_meta[k]
            # Proposal origin is not proof of vehicle identity. Associate only
            # when exactly one same-frame vehicle contains the plate centre.
            pcx, pcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            containing = [vp for vp in veh_proposals if vp["bbox_xyxy"][0] <= pcx <= vp["bbox_xyxy"][2]
                          and vp["bbox_xyxy"][1] <= pcy <= vp["bbox_xyxy"][3]]
            m7_tid = str(containing[0]["track_id"]) if len(containing) == 1 and containing[0].get("track_id") is not None else None
            m7_vb = list(containing[0]["bbox_xyxy"]) if len(containing) == 1 else None
            m7_vc = containing[0].get("class_name") if len(containing) == 1 else None
            warns = []
            if len(containing) > 1:
                warns.append("AMBIGUOUS_M7_VEHICLE_ASSOCIATION: overlapping vehicle proposals; no track assigned")
            if converted:
                warns.append(f"BIT_DEPTH_DERIVATIVE_FOR_DETECTOR: {bit_depth}-bit mapped to 8-bit BGR cleanly.")
            records.append(
                PlateDetectionRecord(
                    plate_det_id=f"pdet_{frame_index}_{uuid.uuid4().hex[:6]}",
                    frame_index=frame_index,
                    pts_us=pts_us,
                    bbox_xyxy=bx,
                    raw_score=round(float(s_arr[k]), 4),
                    detector_id=cfg.detector_id,
                    detector_sha256=str(tel.get("sha256", "")),
                    proposal_source=prop_src,
                    associated_m7_vehicle_track_id=m7_tid,
                    m7_vehicle_bbox_xyxy=m7_vb,
                    m7_vehicle_class=m7_vc,
                    source_classification=src_cls,
                    warnings=warns,
                )
            )
        return records, tel
