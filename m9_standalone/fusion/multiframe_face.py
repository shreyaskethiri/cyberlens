"""Compatible Multi-Frame Facial Reconstruction with Non-Rigid Outlier Rejection (No Biometric Identity Matching)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import cv2
import numpy as np

from m9_standalone.core.types import FaceLandmarks5Pt, FaceQualityMetrics


def _ssim_masked(a: np.ndarray, b: np.ndarray, mask_u8: np.ndarray) -> float:
    ag = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 if a.ndim == 3 else a.astype(np.float32) / 255.0
    bg = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 if b.ndim == 3 else b.astype(np.float32) / 255.0
    valid = mask_u8 > 0
    if valid.sum() < 50:
        return 0.0
    va = ag[valid]
    vb = bg[valid]
    a0 = va - va.mean()
    b0 = vb - vb.mean()
    den = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    return float((a0 * b0).sum() / max(1e-7, den))


def fuse_compatible_face_observations(
    aligned_items: Sequence[Dict[str, Any]],
    *,
    method: str = "robust_weighted",  # robust_weighted | median | huber
    max_yaw_diff: float = 0.28,
    max_mad_residual: float = 0.14,
    min_structural_corr: float = 0.58,
) -> Dict[str, Any]:
    """Reconstruct a multi-frame facial image strictly from geometrically & photometrically compatible frames.

    Explicitly checks landmark pose/expression divergence, occlusion, and local residual; rejects incompatible frames!
    """
    if not aligned_items:
        return {"applied": False, "fused_bgr": None, "reason": "NO_OBSERVATIONS", "contributors": []}

    if len(aligned_items) == 1:
        it0 = aligned_items[0]
        return {
            "applied": False,
            "fused_bgr": it0["aligned_img"].copy(),
            "reason": "SINGLE_FRAME_ONLY_RETAINED",
            "accepted_count": 1,
            "rejected_count": 0,
            "contributors": [
                {
                    "frame_index": it0["frame_index"],
                    "pts_us": it0.get("pts_us"),
                    "is_reference": True,
                    "accepted": True,
                    "weight": 1.0,
                    "rejection_reason": None,
                }
            ],
        }

    ref = aligned_items[0]
    ref_img = ref["aligned_img"]
    ref_mask = ref["validity_mask"]
    ref_lm: Optional[FaceLandmarks5Pt] = ref["detection"].landmarks
    ref_q: FaceQualityMetrics = ref["quality"]
    h, w = ref_img.shape[:2]

    accepted_imgs: List[np.ndarray] = [ref_img.astype(np.float32)]
    accepted_masks: List[np.ndarray] = [ref_mask > 0]
    accepted_weights: List[float] = [max(0.1, float(ref_q.composite_rank_score))]
    contributors: List[Dict[str, Any]] = [
        {
            "frame_index": ref["frame_index"],
            "pts_us": ref.get("pts_us"),
            "is_reference": True,
            "alignment_mad": 0.0,
            "structural_corr": 1.0,
            "yaw_diff": 0.0,
            "accepted": True,
            "weight": round(accepted_weights[0], 4),
            "rejection_reason": None,
        }
    ]

    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    for item in aligned_items[1:]:
        fidx = int(item["frame_index"])
        cand_img = cv2.resize(item["aligned_img"], (w, h), interpolation=cv2.INTER_CUBIC)
        cand_mask = cv2.resize(item["validity_mask"], (w, h), interpolation=cv2.INTER_NEAREST)
        cand_lm: Optional[FaceLandmarks5Pt] = item["detection"].landmarks
        cand_q: FaceQualityMetrics = item["quality"]

        rej = None
        yaw_diff = 0.0
        if ref_lm and ref_lm.accepted and cand_lm and cand_lm.accepted:
            yaw_diff = abs(ref_lm.yaw_symmetry_ratio - cand_lm.yaw_symmetry_ratio)
            if yaw_diff > max_yaw_diff:
                rej = f"INCOMPATIBLE_POSE_YAW_CHANGE ({yaw_diff:.3f} > {max_yaw_diff:.2f})"
            elif abs(ref_lm.roll_deg - cand_lm.roll_deg) > 25.0:
                rej = f"LARGE_ROLL_CHANGE ({abs(ref_lm.roll_deg - cand_lm.roll_deg):.1f} deg)"

        if rej is None and abs(ref_q.exposure_mean - cand_q.exposure_mean) > 0.35:
            rej = f"EXPOSURE_MISMATCH ({abs(ref_q.exposure_mean - cand_q.exposure_mean):.2f})"

        warped = cand_img.copy()
        w_mask = cand_mask.copy()
        if rej is None:
            # Fine sub-pixel Euclidean + masked ECC alignment (protects against small landmark jitter)
            cand_gray = cv2.cvtColor(cand_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            try:
                warp_m = np.eye(2, 3, dtype=np.float32)
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
                joint_mask = ((ref_mask > 0) & (cand_mask > 0)).astype(np.uint8) * 255
                _, warp_m = cv2.findTransformECC(ref_gray, cand_gray, warp_m, cv2.MOTION_EUCLIDEAN, crit, inputMask=joint_mask)
                warped = cv2.warpAffine(cand_img, warp_m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                w_mask = cv2.warpAffine(cand_mask, warp_m, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            except Exception:
                pass

        joint_valid = (ref_mask > 0) & (w_mask > 0)
        if rej is None and joint_valid.sum() < 0.35 * (h * w):
            rej = "INSUFFICIENT_VALID_MASK_OVERLAP"

        px_diff = np.abs(ref_img.astype(np.float32) - warped.astype(np.float32))[joint_valid] / 255.0 if joint_valid.sum() > 0 else np.array([1.0], dtype=np.float32)
        mad = float(np.mean(px_diff))
        outlier_frac = float((px_diff > 0.14).mean())
        corr = _ssim_masked(ref_img, warped, (joint_valid.astype(np.uint8) * 255))

        if rej is None and (mad > max_mad_residual or outlier_frac > 0.15):
            rej = f"NON_RIGID_EXPRESSION_OR_OCCLUSION_RESIDUAL (mad={mad:.3f}, outlier={outlier_frac:.1%})"
        elif rej is None and corr < min_structural_corr:
            rej = f"LOW_STRUCTURAL_CORRELATION ({corr:.3f} < {min_structural_corr:.2f})"

        accepted = rej is None
        wt = max(0.05, round(float(cand_q.composite_rank_score) * max(0.1, corr) * (1.0 - mad), 4)) if accepted else 0.0
        if accepted:
            accepted_imgs.append(warped.astype(np.float32))
            accepted_masks.append(w_mask > 0)
            accepted_weights.append(wt)

        contributors.append(
            {
                "frame_index": fidx,
                "pts_us": item.get("pts_us"),
                "is_reference": False,
                "alignment_mad": round(mad, 4),
                "structural_corr": round(corr, 4),
                "yaw_diff": round(yaw_diff, 4),
                "accepted": accepted,
                "weight": wt,
                "rejection_reason": rej,
            }
        )

    if len(accepted_imgs) < 2:
        return {
            "applied": False,
            "fused_bgr": ref_img.copy(),
            "reason": "ALL_NEIGHBOR_OBSERVATIONS_INCOMPATIBLE_OR_REJECTED",
            "accepted_count": len(accepted_imgs),
            "rejected_count": len(contributors) - len(accepted_imgs),
            "contributors": contributors,
        }

    # Validity-mask-aware fusion (zero invalid borders bleed into output pixels!)
    stack = np.stack(accepted_imgs, axis=0)  # [N, H, W, 3]
    masks = np.stack(accepted_masks, axis=0)[..., None].astype(np.float32)  # [N, H, W, 1]
    base_w = np.asarray(accepted_weights, dtype=np.float32).reshape(-1, 1, 1, 1) * masks

    if method == "median":
        med = np.median(stack, axis=0)
        fused = np.where(np.any(masks > 0, axis=0), med, ref_img.astype(np.float32))
    elif method == "huber":
        anchor = np.median(stack, axis=0)
        delta = 12.0
        diff = np.abs(stack - anchor[None, ...])
        hub = np.where(diff <= delta, 1.0, delta / np.maximum(1e-5, diff))
        tot_w = base_w * hub
        wsum = tot_w.sum(axis=0)
        fused = np.where(wsum > 1e-4, np.sum(stack * tot_w, axis=0) / np.maximum(1e-4, wsum), ref_img.astype(np.float32))
    else:
        wsum = base_w.sum(axis=0)
        fused = np.where(wsum > 1e-4, np.sum(stack * base_w, axis=0) / np.maximum(1e-4, wsum), ref_img.astype(np.float32))

    fused_u8 = np.clip(np.rint(fused), 0, 255).astype(np.uint8)
    # Conservative edge-preserving polish
    blur = cv2.GaussianBlur(fused_u8, (0, 0), 0.9)
    out = cv2.addWeighted(fused_u8, 1.18, blur, -0.18, 0)

    return {
        "applied": True,
        "fused_bgr": out,
        "method": method,
        "accepted_count": len(accepted_imgs),
        "rejected_count": len(contributors) - len(accepted_imgs),
        "contributors": contributors,
        "assumptions": "5-pt similarity normalization followed by masked Euclidean refinement and pose/exposure/residual outlier exclusion; rejects non-rigid mismatches cleanly.",
    }
