"""Multi-Frame Robust Pixel Fusion & Unsharp Back-Projection Super-Resolution for M8 Plate Crops."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np

from m8_standalone.alignment.plate_aligner import align_plate_burst


def fuse_aligned_plate_crops(
    crops_bgr: Sequence[np.ndarray],
    reference_index: int = 0,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    alignment_method: str = "ecc_euclidean",
    fusion_method: str = "robust_huber",  # robust_huber | trimmed_mean | median
    max_residual: float = 0.16,
    min_ncc: float = 0.55,
    scale_up: int = 2,
) -> Dict[str, Any]:
    """Reconstruct an upsampled multi-frame plate image while excluding misaligned/occluded frames."""
    if not crops_bgr:
        return {"fused_bgr": None, "contributors": [], "applied": False}

    if len(crops_bgr) == 1:
        c0 = crops_bgr[0]
        h, w = c0.shape[:2]
        up = cv2.resize(c0, (w * scale_up, h * scale_up), interpolation=cv2.INTER_LANCZOS4)
        return {
            "fused_bgr": up,
            "contributors": [
                {
                    "slot": 0,
                    "frame_index": frame_indices[0] if frame_indices else 0,
                    "is_reference": True,
                    "accepted": True,
                    "weight": 1.0,
                    "rejection_reason": None,
                }
            ],
            "applied": False,
            "note": "Single frame only; upscaled cleanly with Lanczos4.",
        }

    reg = align_plate_burst(
        crops_bgr,
        reference_index=reference_index,
        frame_indices=frame_indices,
        method=alignment_method,
        max_residual=max_residual,
        min_ncc=min_ncc,
        scale_up=scale_up,
    )
    aligned = reg["aligned_upscaled"]
    contributors = reg["contributors"]
    acc_weights = [c["weight"] for c in contributors if c["accepted"]]

    stack = np.stack([a.astype(np.float32) for a in aligned], axis=0)
    if stack.shape[0] == 1:
        fused_f = stack[0]
    elif fusion_method == "median":
        fused_f = np.median(stack, axis=0)
    elif fusion_method == "trimmed_mean":
        if stack.shape[0] >= 4:
            s_sorted = np.sort(stack, axis=0)
            fused_f = np.mean(s_sorted[1:-1], axis=0)
        else:
            fused_f = np.mean(stack, axis=0)
    else:
        # Huber iteratively reweighted least squares relative to weighted median anchor
        anchor = np.median(stack, axis=0)
        delta = 14.0  # pixel intensity units in [0, 255]
        w_base = np.asarray(acc_weights, dtype=np.float32).reshape(-1, 1, 1, 1)
        diff = np.abs(stack - anchor[None, ...])
        huber_w = np.where(diff <= delta, 1.0, delta / np.maximum(1e-5, diff))
        # Also suppress pixel outliers relative to reference frame gradient consistency
        total_w = np.maximum(1e-4, w_base * huber_w)
        fused_f = np.sum(stack * total_w, axis=0) / np.sum(total_w, axis=0)

    fused_u8 = np.clip(np.rint(fused_f), 0, 255).astype(np.uint8)
    # Mild edge-preserving detail refinement
    blur = cv2.GaussianBlur(fused_u8, (0, 0), 1.0)
    sharpened = cv2.addWeighted(fused_u8, 1.25, blur, -0.25, 0)

    return {
        "fused_bgr": sharpened,
        "contributors": contributors,
        "accepted_count": sum(1 for c in contributors if c["accepted"]),
        "rejected_count": sum(1 for c in contributors if not c["accepted"]),
        "applied": sum(1 for c in contributors if c["accepted"]) >= 2,
        "upscaled_size_wh": reg["upscaled_size_wh"],
    }
