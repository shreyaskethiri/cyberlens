"""Labelled Ground-Truth Evaluation Metrics (Precision/Recall/AP/mAP, MOTA/IDF1/HOTA, Mask IoU/Dice)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment

from m7_standalone.core.validation import bbox_iou_xyxy


def compute_ap_from_pr(precisions: Sequence[float], recalls: Sequence[float]) -> float:
    if not precisions or not recalls:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detection_predictions(
    preds: List[Dict[str, Any]],
    gts: List[Dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute per-class AP, Precision, Recall, FP, FN and overall mAP strictly against labelled GT."""
    classes = sorted({str(x["class_name"]) for x in gts} | {str(x["class_name"]) for x in preds})
    if not gts:
        raise ValueError("Ground-truth detections list cannot be empty when evaluating labelled metrics.")

    gt_by_frame_cls: Dict[tuple[int, str], List[Dict[str, Any]]] = {}
    for g in gts:
        key = (int(g["frame_index"]), str(g["class_name"]))
        gt_by_frame_cls.setdefault(key, []).append({"bbox": g["bbox_xyxy"], "matched": False})

    per_class: Dict[str, Dict[str, Any]] = {}
    aps: List[float] = []
    tot_tp = tot_fp = tot_fn = 0

    for cls in classes:
        cls_preds = sorted([p for p in preds if str(p["class_name"]) == cls], key=lambda x: -float(x["raw_score"]))
        cls_gt_count = sum(len(v) for (_, c), v in gt_by_frame_cls.items() if c == cls)
        tp_flags = np.zeros(len(cls_preds), dtype=np.float64)
        fp_flags = np.zeros(len(cls_preds), dtype=np.float64)
        matched_ious: List[float] = []

        for pi, p in enumerate(cls_preds):
            candidates = gt_by_frame_cls.get((int(p["frame_index"]), cls), [])
            best_iou = 0.0
            best_gi = -1
            for gi, g in enumerate(candidates):
                if g["matched"]:
                    continue
                iou = bbox_iou_xyxy(p["bbox_xyxy"], g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_threshold:
                candidates[best_gi]["matched"] = True
                tp_flags[pi] = 1.0
                matched_ious.append(best_iou)
            else:
                fp_flags[pi] = 1.0

        tp_cum = np.cumsum(tp_flags)
        fp_cum = np.cumsum(fp_flags)
        rec = tp_cum / max(1, cls_gt_count)
        prec = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
        ap = compute_ap_from_pr(prec.tolist(), rec.tolist()) if cls_gt_count > 0 else 0.0
        tp_sum = int(tp_flags.sum())
        fp_sum = int(fp_flags.sum())
        fn_sum = max(0, cls_gt_count - tp_sum)
        tot_tp += tp_sum
        tot_fp += fp_sum
        tot_fn += fn_sum
        if cls_gt_count > 0:
            aps.append(ap)
        per_class[cls] = {
            "gt_count": cls_gt_count,
            "tp": tp_sum,
            "fp": fp_sum,
            "fn": fn_sum,
            "precision": round(tp_sum / max(1, tp_sum + fp_sum), 4),
            "recall": round(tp_sum / max(1, cls_gt_count), 4),
            "ap": round(ap, 4),
            "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        }

    return {
        "iou_threshold": iou_threshold,
        "map": round(float(np.mean(aps)) if aps else 0.0, 4),
        "precision": round(tot_tp / max(1, tot_tp + tot_fp), 4),
        "recall": round(tot_tp / max(1, tot_tp + tot_fn), 4),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "per_class": per_class,
    }


def evaluate_tracking_predictions(
    pred_observations: List[Dict[str, Any]],
    gt_observations: List[Dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute MOTA, IDF1, ID switches, fragmentation, and HOTA-style AssA/DetA product."""
    if not gt_observations:
        raise ValueError("Ground-truth track observations required.")

    frames = sorted({int(x["frame_index"]) for x in gt_observations} | {int(x["frame_index"]) for x in pred_observations})
    gt_by_f: Dict[int, List[Dict[str, Any]]] = {}
    pred_by_f: Dict[int, List[Dict[str, Any]]] = {}
    for g in gt_observations:
        gt_by_f.setdefault(int(g["frame_index"]), []).append(g)
    for p in pred_observations:
        if p.get("is_predicted"):
            continue
        pred_by_f.setdefault(int(p["frame_index"]), []).append(p)

    last_gt_to_pred: Dict[Any, Any] = {}
    id_switches = 0
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    gt_seen: Dict[Any, int] = {}
    gt_prev_matched: Dict[Any, bool] = {}
    fragmentations = 0
    pair_tp: Dict[tuple[Any, Any], int] = {}
    gt_len: Dict[Any, int] = {}
    pred_len: Dict[Any, int] = {}

    for g in gt_observations:
        gt_len[g["track_id"]] = gt_len.get(g["track_id"], 0) + 1
    for p in pred_observations:
        if not p.get("is_predicted"):
            pred_len[p["track_id"]] = pred_len.get(p["track_id"], 0) + 1

    for f in frames:
        gs = gt_by_f.get(f, [])
        ps = pred_by_f.get(f, [])
        total_gt += len(gs)
        if not gs and not ps:
            continue
        if gs and ps:
            cost = np.ones((len(gs), len(ps)), dtype=np.float64)
            for gi, g in enumerate(gs):
                for pi, p in enumerate(ps):
                    iou = bbox_iou_xyxy(g["bbox_xyxy"], p["bbox_xyxy"])
                    if iou >= iou_threshold:
                        cost[gi, pi] = 1.0 - iou
            ri, ci = linear_sum_assignment(cost)
            matched_g, matched_p = set(), set()
            for gi, pi in zip(ri.tolist(), ci.tolist()):
                if cost[gi, pi] >= 0.99:
                    continue
                matched_g.add(gi)
                matched_p.add(pi)
                gid = gs[gi]["track_id"]
                pid = ps[pi]["track_id"]
                total_tp += 1
                pair_tp[(gid, pid)] = pair_tp.get((gid, pid), 0) + 1
                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    id_switches += 1
                last_gt_to_pred[gid] = pid
                if gid in gt_prev_matched and not gt_prev_matched[gid]:
                    fragmentations += 1
                gt_prev_matched[gid] = True
                gt_seen[gid] = gt_seen.get(gid, 0) + 1
            for gi in range(len(gs)):
                if gi not in matched_g:
                    total_fn += 1
                    gt_prev_matched[gs[gi]["track_id"]] = False
            total_fp += len(ps) - len(matched_p)
        else:
            total_fn += len(gs)
            total_fp += len(ps)
            for g in gs:
                gt_prev_matched[g["track_id"]] = False

    mota = 1.0 - (total_fn + total_fp + id_switches) / max(1, total_gt)

    # Global optimal GT-to-Pred ID assignment for IDF1
    gids = sorted(gt_len.keys())
    pids = sorted(pred_len.keys())
    idtp = 0
    if gids and pids:
        id_cost = np.zeros((len(gids), len(pids)), dtype=np.float64)
        for gi, gid in enumerate(gids):
            for pi, pid in enumerate(pids):
                id_cost[gi, pi] = -pair_tp.get((gid, pid), 0)
        ri, ci = linear_sum_assignment(id_cost)
        idtp = sum(pair_tp.get((gids[gi], pids[pi]), 0) for gi, pi in zip(ri.tolist(), ci.tolist()))

    idf1 = (2.0 * idtp) / max(1, total_gt + sum(pred_len.values()))
    det_a = total_tp / max(1, total_tp + total_fp + total_fn)
    ass_a = (idtp / max(1, total_tp + total_fp + total_fn)) if total_tp > 0 else 0.0
    hota = math.sqrt(max(0.0, det_a * ass_a))

    return {
        "mota": round(float(mota), 4),
        "idf1": round(float(idf1), 4),
        "hota": round(float(hota), 4),
        "det_a": round(float(det_a), 4),
        "ass_a": round(float(ass_a), 4),
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
    }
