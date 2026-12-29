"""Labelled Ground-Truth Evaluation Metrics for ALPR (CER, Exact/Top-N Acc, Detection IoU, ECE)."""

from __future__ import annotations

import re
from typing import Any, Dict, List
import numpy as np

from m8_standalone.core.validation import bbox_iou_xyxy


def levenshtein_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        return levenshtein_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            ins = prev[j + 1] + 1
            dlt = curr[j] + 1
            sub = prev[j] + (0 if ca == cb else 1)
            curr.append(min(ins, dlt, sub))
        prev = curr
    return prev[-1]


def compute_ece(confidences: List[float], correct_flags: List[int], *, num_bins: int = 10) -> float:
    """Compute Expected Calibration Error strictly against labelled correctness observations."""
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    corrs = np.asarray(correct_flags, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(confs)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs >= b0) & (confs <= b1 if b1 == 1.0 else confs < b1)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(corrs[mask].mean())
        conf = float(confs[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return round(float(ece), 5)


def evaluate_alpr_predictions(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
    *,
    det_iou_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Compute Exact Seq Acc, Character Error Rate, Top-N Recall, ECE & Detection P/R against GT."""
    if not ground_truth:
        raise ValueError("Ground-truth annotations required for labelled ALPR metric evaluation.")

    def _clean(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(s).upper())

    exact_hits = 0
    topn_hits = 0
    total_chars = 0
    total_edit_dist = 0
    confs: List[float] = []
    corrs: List[int] = []
    ious: List[float] = []
    det_tp = 0

    for idx, gt in enumerate(ground_truth):
        gt_text = _clean(gt.get("plate_text", ""))
        gt_box = gt.get("bbox_xyxy")
        pred = predictions[idx] if idx < len(predictions) else {}

        p_top = _clean(pred.get("top_text", pred.get("text", "")))
        p_cands = [_clean(c.get("text", c) if isinstance(c, dict) else c) for c in pred.get("candidates", [p_top])]
        p_conf = float(pred.get("calibrated_confidence", 0.0))

        is_exact = int(bool(gt_text) and p_top == gt_text)
        exact_hits += is_exact
        if gt_text and gt_text in p_cands:
            topn_hits += 1

        if gt_text:
            total_chars += len(gt_text)
            total_edit_dist += levenshtein_distance(p_top, gt_text)
            confs.append(p_conf)
            corrs.append(is_exact)

        if gt_box and pred.get("bbox_xyxy"):
            iou = bbox_iou_xyxy(gt_box, pred["bbox_xyxy"])
            ious.append(iou)
            if iou >= det_iou_threshold:
                det_tp += 1

    n = len(ground_truth)
    return {
        "samples_evaluated": n,
        "sequence_exact_accuracy": round(exact_hits / max(1, n), 4),
        "top_n_recall": round(topn_hits / max(1, n), 4),
        "character_error_rate": round(total_edit_dist / max(1, total_chars), 4),
        "expected_calibration_error": compute_ece(confs, corrs),
        "detection_recall_at_iou": round(det_tp / max(1, n), 4) if ious else None,
        "mean_detection_iou": round(float(np.mean(ious)), 4) if ious else None,
    }
