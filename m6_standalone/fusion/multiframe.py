"""Sections 13.3 & 13.4: Robust Multi-Frame Fusion and Subpixel MAP/IBP Super-Resolution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from m6_standalone.alignment.registration import select_and_align_frames
from m6_standalone.blur_estimation.estimator import build_psf
from m6_standalone.core.color import from_normalized_float, to_normalized_float
from m6_standalone.core.types import (
    BlurKernelSpec,
    ConsistencyVerdict,
    FrameFormatInfo,
    MultiFrameContributorRecord,
)


def _norm_stack(frames: Sequence[np.ndarray], bit_depth: int) -> np.ndarray:
    arrs = [to_normalized_float(f, bit_depth)[0] for f in frames]
    return np.stack(arrs, axis=0).astype(np.float64)


def fuse_multiframe_observations(
    frames: Sequence[np.ndarray],
    reference_index: int,
    fmt: FrameFormatInfo,
    *,
    method: str = "robust_huber",
    alignment_method: str = "phase_correlation",
    frame_indices: Optional[Sequence[int]] = None,
    pts_list: Optional[Sequence[Optional[int]]] = None,
    scene_ids: Optional[Sequence[int]] = None,
    gop_types: Optional[Sequence[Optional[str]]] = None,
    qp_values: Optional[Sequence[Optional[float]]] = None,
    external_transforms: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    validity_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    occlusion_threshold: float = 0.08,
    max_residual: float = 0.14,
) -> Dict[str, Any]:
    """Select, align and robustly fuse compatible observations while blocking ghosting & scene bleed."""
    aligned, contributors, sel_summary = select_and_align_frames(
        frames,
        reference_index,
        fmt,
        frame_indices=frame_indices,
        pts_list=pts_list,
        scene_ids=scene_ids,
        gop_types=gop_types,
        qp_values=qp_values,
        external_transforms=external_transforms,
        alignment_method=alignment_method,
        max_residual=max_residual,
    )
    ref_frame = frames[max(0, min(len(frames) - 1, int(reference_index)))]
    h, w = ref_frame.shape[:2]

    acc_recs = [c for c in contributors if c.accepted]
    if len(aligned) < 2:
        return {
            "fused_frame": ref_frame.copy(),
            "verdict": ConsistencyVerdict.INSUFFICIENT_INFORMATION.value,
            "support_map": np.ones((h, w), dtype=np.float32),
            "uncertainty_map": np.ones((h, w), dtype=np.float32),
            "contributors": [c.model_dump() for c in contributors],
            "summary": {**sel_summary, "method": method, "fallback_single_frame": True},
            "warnings": [
                f"INSUFFICIENT_INFORMATION: Only {len(aligned)} compatible same-scene frame(s) passed selection/registration; returned anchor frame untouched."
            ],
        }

    stack = _norm_stack(aligned, fmt.bit_depth)  # (K, H, W[, C])
    base_weights = np.array([max(1e-4, c.fusion_weight) for c in acc_recs], dtype=np.float64)

    # Pixel-level validity masks (matching accepted contributors cleanly)
    acc_orig_positions = [i for i, c in enumerate(contributors) if c.accepted]
    pix_w = np.broadcast_to(base_weights.reshape((-1, 1, 1)), stack.shape[:3]).copy()
    if validity_masks is not None:
        for k_idx, orig_i in enumerate(acc_orig_positions):
            vm = validity_masks[orig_i] if orig_i < len(validity_masks) else None
            if vm is not None and vm.shape[:2] == (h, w):
                pix_w[k_idx] *= np.clip(vm.astype(np.float64), 0.0, 1.0)

    med = np.median(stack, axis=0)
    diff = np.abs(stack - med[None, ...])
    pix_diff = diff.mean(axis=-1) if stack.ndim == 4 else diff

    m = method.lower()
    if m == "median":
        fused_norm = med
        eff_w = np.where(pix_diff <= occlusion_threshold * 1.5, pix_w, 0.0)
    elif m == "weighted_mean":
        w_exp = pix_w[..., None] if stack.ndim == 4 else pix_w
        w_sum = np.maximum(w_exp.sum(axis=0), 1e-8)
        fused_norm = (stack * w_exp).sum(axis=0) / w_sum
        eff_w = pix_w
    elif m in ("occlusion_aware", "validity_mask_aware"):
        # Down-weight pixels deviating from temporal consensus above occlusion threshold to block moving-object ghosting
        occ_gate = np.exp(-np.square(np.maximum(pix_diff - occlusion_threshold * 0.5, 0.0)) / max(1e-5, 2.0 * (occlusion_threshold ** 2)))
        eff_w = pix_w * np.where(pix_diff > occlusion_threshold * 2.5, 0.0, occ_gate)
        # Keep anchor frame weight non-zero so reference stays defined everywhere
        ref_k = next((idx for idx, c in enumerate(acc_recs) if c.registration_method == "reference_anchor"), 0)
        eff_w[ref_k] = np.maximum(eff_w[ref_k], 0.25)
        w_exp = eff_w[..., None] if stack.ndim == 4 else eff_w
        fused_norm = (stack * w_exp).sum(axis=0) / np.maximum(w_exp.sum(axis=0), 1e-8)
    else:
        # `robust_huber` (IRLS): Huber M-estimator against outliers + occlusion cut
        delta = max(0.015, occlusion_threshold * 0.65)
        huber_w = np.where(pix_diff <= delta, 1.0, delta / np.maximum(pix_diff, 1e-6))
        occ_gate = np.where(pix_diff > occlusion_threshold * 2.5, 0.0, 1.0)
        eff_w = pix_w * huber_w * occ_gate
        ref_k = next((idx for idx, c in enumerate(acc_recs) if c.registration_method == "reference_anchor"), 0)
        eff_w[ref_k] = np.maximum(eff_w[ref_k], 0.15)
        w_exp = eff_w[..., None] if stack.ndim == 4 else eff_w
        fused_norm = (stack * w_exp).sum(axis=0) / np.maximum(w_exp.sum(axis=0), 1e-8)

    support_map = (eff_w > 1e-4).sum(axis=0).astype(np.float32)
    uncertainty_map = np.std(stack, axis=0).mean(axis=-1).astype(np.float32) if stack.ndim == 4 else np.std(stack, axis=0).astype(np.float32)

    # Flag localized ghosting/occlusion suppression
    occluded_pct = float((support_map < len(aligned)).mean() * 100.0)
    warnings: List[str] = []
    if occluded_pct > 5.0:
        warnings.append(
            f"OCCLUSION_GUARD_TRIGGERED: {occluded_pct:.1f}% pixels had outliers rejected from misaligned/moving foreground frames."
        )

    out_frame = from_normalized_float(np.clip(fused_norm, 0.0, 1.0), ref_frame.dtype, fmt.bit_depth)
    return {
        "fused_frame": out_frame,
        "verdict": ConsistencyVerdict.CONSISTENT.value,
        "support_map": support_map,
        "uncertainty_map": uncertainty_map,
        "contributors": [c.model_dump() for c in contributors],
        "summary": {
            **sel_summary,
            "method": m,
            "fallback_single_frame": False,
            "mean_support_frames": round(float(support_map.mean()), 2),
            "occluded_suppressed_pct": round(occluded_pct, 2),
            "mean_uncertainty_std": round(float(uncertainty_map.mean()), 5),
        },
        "warnings": warnings,
    }


def _forward_degrade_hr(
    hr: np.ndarray,
    psf: Optional[np.ndarray],
    shift_xy: Tuple[float, float],
    scale: int,
    lr_hw: Tuple[int, int],
) -> np.ndarray:
    """Apply `y_hat_k = D * B * M_k * x` cleanly matching physical observation model."""
    hr_h, hr_w = hr.shape[:2]
    lr_h, lr_w = lr_hw
    dx_hr, dy_hr = shift_xy[0] * scale, shift_xy[1] * scale
    # M_k maps HR reference frame to frame k (opposite of cand->ref alignment shift)
    M = np.array([[1.0, 0.0, -dx_hr], [0.0, 1.0, -dy_hr]], dtype=np.float32)
    warped = cv2.warpAffine(hr, M, (hr_w, hr_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    if psf is not None:
        warped = cv2.filter2D(warped, -1, psf, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(warped, (lr_w, lr_h), interpolation=cv2.INTER_AREA)


def _solve_ibp_map(
    lr_stack: np.ndarray,
    shifts: List[Tuple[float, float]],
    weights: np.ndarray,
    psf: Optional[np.ndarray],
    scale: int,
    iterations: int,
    tv_reg: float,
    step_size: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative Back-Projection + TV Regularization solving `sum_k w_k ||D B M_k x - y_k||^2 + tv TV(x)`."""
    lr_h, lr_w = lr_stack.shape[1:3]
    hr_h, hr_w = lr_h * scale, lr_w * scale
    k_cnt = lr_stack.shape[0]

    # Initial Shift-and-Add baseline weighted on HR canvas
    x_hr = np.zeros((hr_h, hr_w) + (() if lr_stack.ndim == 3 else (lr_stack.shape[3],)), dtype=np.float64)
    w_sum = 0.0
    for k in range(k_cnt):
        up_k = cv2.resize(lr_stack[k], (hr_w, hr_h), interpolation=cv2.INTER_CUBIC)
        dx_hr, dy_hr = shifts[k][0] * scale, shifts[k][1] * scale
        M_fwd = np.array([[1.0, 0.0, dx_hr], [0.0, 1.0, dy_hr]], dtype=np.float32)
        shifted_k = cv2.warpAffine(up_k, M_fwd, (hr_w, hr_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        x_hr += weights[k] * shifted_k
        w_sum += weights[k]
    x_hr /= max(w_sum, 1e-8)

    psf_flip = psf[::-1, ::-1].copy() if psf is not None else None
    last_residuals = np.zeros_like(lr_stack)

    for _ in range(max(1, int(iterations))):
        grad_accum = np.zeros_like(x_hr)
        for k in range(k_cnt):
            y_hat_k = _forward_degrade_hr(x_hr, psf, shifts[k], scale, (lr_h, lr_w))
            err_k = lr_stack[k] - y_hat_k
            last_residuals[k] = err_k
            # Huber-clip outlier pixel residuals so sudden lighting/occlusion never blows up HR pixels
            err_k = np.clip(err_k, -0.15, 0.15)
            err_hr = cv2.resize(err_k, (hr_w, hr_h), interpolation=cv2.INTER_CUBIC)
            if psf_flip is not None:
                err_hr = cv2.filter2D(err_hr, -1, psf_flip, borderType=cv2.BORDER_REFLECT_101)
            dx_hr, dy_hr = shifts[k][0] * scale, shifts[k][1] * scale
            M_back = np.array([[1.0, 0.0, dx_hr], [0.0, 1.0, dy_hr]], dtype=np.float32)
            bp_k = cv2.warpAffine(err_hr, M_back, (hr_w, hr_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            grad_accum += weights[k] * bp_k

        # Smoothness / Total Variation step suppresses high-frequency subpixel ringing
        if tv_reg > 0.0:
            gx = np.roll(x_hr, -1, axis=1) - x_hr
            gy = np.roll(x_hr, -1, axis=0) - x_hr
            eps = 1e-3
            if x_hr.ndim == 3:
                mag = np.sqrt(gx * gx + gy * gy + eps * eps)
            else:
                mag = np.sqrt(gx * gx + gy * gy + eps * eps)
            div = (gx / mag - np.roll(gx / mag, 1, axis=1)) + (gy / mag - np.roll(gy / mag, 1, axis=0))
            grad_accum += tv_reg * div

        x_hr = np.clip(x_hr + step_size * (grad_accum / max(w_sum, 1e-8)), 0.0, 1.0)

    # Final forward observation residuals for consistency evaluation
    res_list = [lr_stack[k] - _forward_degrade_hr(x_hr, psf, shifts[k], scale, (lr_h, lr_w)) for k in range(k_cnt)]
    rms_res_map = np.sqrt(np.mean(np.square(np.stack(res_list, axis=0)), axis=0))
    return x_hr, rms_res_map, last_residuals


def super_resolve_multiframe_map(
    frames: Sequence[np.ndarray],
    reference_index: int,
    fmt: FrameFormatInfo,
    *,
    scale_factor: int = 2,
    iterations: int = 12,
    tv_reg: float = 0.015,
    blur_kernel: Optional[BlurKernelSpec] = None,
    alignment_method: str = "phase_correlation",
    frame_indices: Optional[Sequence[int]] = None,
    pts_list: Optional[Sequence[Optional[int]]] = None,
    scene_ids: Optional[Sequence[int]] = None,
    gop_types: Optional[Sequence[Optional[str]]] = None,
    qp_values: Optional[Sequence[Optional[float]]] = None,
    external_transforms: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    compute_bootstrap: bool = True,
    require_diversity: bool = True,
) -> Dict[str, Any]:
    """Spec 13.4: Subpixel Multi-Frame MAP Super-Resolution with Support, Residual & Bootstrap Maps."""
    sf = int(scale_factor)
    if sf not in (2, 3, 4):
        raise ValueError(f"Multi-frame SR scale_factor must be 2, 3, or 4; got {sf}")

    # Align and score frames cleanly (keep ORIGINAL unwarped LR pixels `frames[orig_i]` paired with `(dx, dy)`!)
    aligned, contributors, sel_summary = select_and_align_frames(
        frames,
        reference_index,
        fmt,
        frame_indices=frame_indices,
        pts_list=pts_list,
        scene_ids=scene_ids,
        gop_types=gop_types,
        qp_values=qp_values,
        external_transforms=external_transforms,
        alignment_method=alignment_method,
    )
    ref_pos = max(0, min(len(frames) - 1, int(reference_index)))
    ref_frame = frames[ref_pos]
    lr_h, lr_w = ref_frame.shape[:2]
    acc_orig = [(i, c) for i, c in enumerate(contributors) if c.accepted]

    # Gate 1: Minimum compatible frame count + Subpixel diversity check (Spec 3.2 & 3.10)
    insufficient_reasons: List[str] = []
    if len(acc_orig) < 2:
        insufficient_reasons.append(f"Only {len(acc_orig)} compatible frame(s) accepted (minimum 2 required).")
    if sel_summary["duplicate_frame_ratio"] > 0.7 and len(acc_orig) >= 2:
        insufficient_reasons.append(
            f"Repeated identical frames ({sel_summary['duplicate_frame_ratio']*100:.0f}% duplicates); no multi-frame sampling gain."
        )
    if require_diversity and len(acc_orig) >= 2 and sel_summary["unique_subpixel_phases"] < 2:
        insufficient_reasons.append(
            "Zero subpixel shift diversity detected across observations; multi-frame aliasing recovery is physically unsupported."
        )

    if insufficient_reasons:
        bic = cv2.resize(ref_frame, (lr_w * sf, lr_h * sf), interpolation=cv2.INTER_CUBIC)
        if np.issubdtype(ref_frame.dtype, np.integer):
            bic = np.clip(bic, 0, fmt.max_value).astype(ref_frame.dtype)
        return {
            "sr_frame": bic,
            "verdict": ConsistencyVerdict.INSUFFICIENT_INFORMATION.value,
            "scale_factor": sf,
            "support_map": np.ones((lr_h * sf, lr_w * sf), dtype=np.float32),
            "residual_map": np.zeros((lr_h, lr_w), dtype=np.float32),
            "bootstrap_variance_map": np.zeros((lr_h * sf, lr_w * sf), dtype=np.float32),
            "contributors": [c.model_dump() for c in contributors],
            "summary": {**sel_summary, "scale_factor": sf, "fallback_to_bicubic": True},
            "warnings": [f"INSUFFICIENT_INFORMATION: {' '.join(insufficient_reasons)}"],
        }

    lr_selected = _norm_stack([frames[i] for i, _ in acc_orig], fmt.bit_depth)
    shifts = [c.subpixel_shift_xy for _, c in acc_orig]
    weights = np.array([max(1e-4, c.fusion_weight) for _, c in acc_orig], dtype=np.float64)

    psf = build_psf(blur_kernel) if blur_kernel is not None else None
    # Scale PSF onto HR domain (`psf_hr`) when provided
    psf_hr = None
    if psf is not None:
        kh_hr = max(3, (psf.shape[0] * sf) | 1)
        psf_hr = cv2.resize(psf, (kh_hr, kh_hr), interpolation=cv2.INTER_LINEAR)
        psf_hr /= max(float(psf_hr.sum()), 1e-12)

    hr_norm, res_map_lr, _ = _solve_ibp_map(
        lr_selected, shifts, weights, psf_hr, sf, iterations=iterations, tv_reg=tv_reg
    )

    # Compute support coverage on HR canvas by splatting pixel observation weights
    support_hr = np.zeros((lr_h * sf, lr_w * sf), dtype=np.float32)
    ones_lr = np.ones((lr_h, lr_w), dtype=np.float32)
    for k in range(len(acc_orig)):
        up_ones = cv2.resize(ones_lr, (lr_w * sf, lr_h * sf), interpolation=cv2.INTER_NEAREST)
        dx_hr, dy_hr = shifts[k][0] * sf, shifts[k][1] * sf
        M_fwd = np.array([[1.0, 0.0, dx_hr], [0.0, 1.0, dy_hr]], dtype=np.float32)
        support_hr += cv2.warpAffine(up_ones, M_fwd, (lr_w * sf, lr_h * sf), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Spec 3.6 & 3.8: Bootstrap variance across subsets when >= 3 frames available
    boot_std_map = np.zeros((lr_h * sf, lr_w * sf), dtype=np.float32)
    if compute_bootstrap and len(acc_orig) >= 3:
        rng = np.random.default_rng(42)
        sub_hrs = []
        sub_k = max(2, int(np.ceil(len(acc_orig) * 0.7)))
        for _ in range(3):
            idx_sub = sorted(rng.choice(len(acc_orig), size=sub_k, replace=False).tolist())
            h_sub, _, _ = _solve_ibp_map(
                lr_selected[idx_sub],
                [shifts[j] for j in idx_sub],
                weights[idx_sub],
                psf_hr,
                sf,
                iterations=max(4, iterations // 2),
                tv_reg=tv_reg,
            )
            sub_hrs.append(h_sub)
        std_arr = np.std(np.stack(sub_hrs, axis=0), axis=0)
        boot_std_map = (std_arr.mean(axis=-1) if std_arr.ndim == 3 else std_arr).astype(np.float32)

    mean_res = float(res_map_lr.mean())
    verdict = ConsistencyVerdict.CONSISTENT if mean_res < 0.08 else ConsistencyVerdict.INCONSISTENT
    warnings = []
    if verdict == ConsistencyVerdict.INCONSISTENT:
        warnings.append(f"MF_SR_HIGH_RESIDUAL: Forward observation residual RMS ({mean_res:.4f}) suggests misregistration or motion unmodeled.")

    sr_frame = from_normalized_float(hr_norm, ref_frame.dtype, fmt.bit_depth)
    return {
        "sr_frame": sr_frame,
        "verdict": verdict.value,
        "scale_factor": sf,
        "support_map": support_hr,
        "residual_map": (res_map_lr.mean(axis=-1) if res_map_lr.ndim == 3 else res_map_lr).astype(np.float32),
        "bootstrap_variance_map": boot_std_map,
        "contributors": [c.model_dump() for c in contributors],
        "summary": {
            **sel_summary,
            "scale_factor": sf,
            "fallback_to_bicubic": False,
            "mean_observation_residual": round(mean_res, 5),
            "mean_support_frames": round(float(support_hr.mean()), 2),
            "bootstrap_mean_std": round(float(boot_std_map.mean()), 5),
        },
        "warnings": warnings,
    }
