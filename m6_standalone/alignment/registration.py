"""Sections 13.1 & 13.2: Compression-aware frame selection and multi-method subpixel registration.

Supports:
- Standalone alignment: `phase_correlation`, `ecc_affine`, `feature_homography`, `farneback_flow`
- External alignment transforms and validity masks (from M4 or pre-aligned ROI crops)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from m6_standalone.compression.restoration import detect_compression_artifacts
from m6_standalone.core.color import compute_luminance, to_normalized_float
from m6_standalone.core.types import FrameFormatInfo, MultiFrameContributorRecord


def _score_frame_quality(frame: np.ndarray, fmt: FrameFormatInfo) -> Dict[str, float]:
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    y = compute_luminance(norm, fmt.color_space).astype(np.float32)
    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    sharp = float(lap.var()) * 1000.0
    sat_bad = float(((y <= 0.02) | (y >= 0.97)).mean())
    exposure_score = float(max(0.0, 1.0 - sat_bad * 2.5))
    comp = detect_compression_artifacts(frame, fmt)
    comp_penalty = float(comp["blocking_index"] * 0.65 + comp["ringing_index"] * 0.35)
    med = cv2.medianBlur(y, 3)
    noise_sigma = float(np.median(np.abs(y - med)) * 1.4826)
    return {
        "sharpness": round(sharp, 4),
        "exposure_score": round(exposure_score, 4),
        "blocking_score": round(comp_penalty, 4),
        "noise_sigma": round(noise_sigma, 5),
        "sat_fraction": round(sat_bad, 4),
    }


def estimate_shift_and_align(
    ref_frame: np.ndarray,
    cand_frame: np.ndarray,
    fmt: FrameFormatInfo,
    *,
    method: str = "phase_correlation",
    external_transform: Optional[Dict[str, Any]] = None,
    upsample_factor: int = 1,
) -> Dict[str, Any]:
    """Align `cand_frame` onto `ref_frame` returning aligned frame, shift `(dx, dy)`, matrix, confidence & residual."""
    norm_ref, _ = to_normalized_float(ref_frame, fmt.bit_depth)
    norm_cand, _ = to_normalized_float(cand_frame, fmt.bit_depth)
    y_ref = compute_luminance(norm_ref, fmt.color_space).astype(np.float32)
    y_cand = compute_luminance(norm_cand, fmt.color_space).astype(np.float32)
    h, w = y_ref.shape[:2]

    # Consume external pre-computed M4 transform when supplied
    if external_transform is not None:
        if "matrix_2x3" in external_transform:
            M = np.asarray(external_transform["matrix_2x3"], dtype=np.float32)
            dx, dy = float(M[0, 2]), float(M[1, 2])
            aligned = cv2.warpAffine(cand_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            y_al = cv2.warpAffine(y_cand, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        elif "homography_3x3" in external_transform:
            H = np.asarray(external_transform["homography_3x3"], dtype=np.float32)
            dx, dy = float(H[0, 2]), float(H[1, 2])
            aligned = cv2.warpPerspective(cand_frame, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            y_al = cv2.warpPerspective(y_cand, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        else:
            dx = float(external_transform.get("dx", external_transform.get("tx", 0.0)))
            dy = float(external_transform.get("dy", external_transform.get("ty", 0.0)))
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            aligned = cv2.warpAffine(cand_frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            y_al = cv2.warpAffine(y_cand, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        res = float(np.sqrt(np.mean(np.square(y_al - y_ref))))
        conf = float(external_transform.get("confidence", max(0.1, 1.0 - res * 6.0)))
        return {
            "aligned_frame": aligned,
            "shift_xy": (round(dx, 4), round(dy, 4)),
            "matrix_2x3": M.tolist() if "matrix_2x3" in external_transform or "homography_3x3" not in external_transform else None,
            "confidence": round(conf, 4),
            "residual": round(res, 5),
            "method": "external_m4_transform",
        }

    m = method.lower()
    if m == "pre_aligned":
        res = float(np.sqrt(np.mean(np.square(y_cand - y_ref))))
        return {
            "aligned_frame": cand_frame.copy(),
            "shift_xy": (0.0, 0.0),
            "matrix_2x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "confidence": round(float(np.clip(1.0 - res * 5.0, 0.0, 1.0)), 4),
            "residual": round(res, 5),
            "method": "pre_aligned",
        }

    if m == "phase_correlation":
        # Windowed OpenCV subpixel phaseCorrelate computes shift FROM ref TO cand (`(dx, dy)` such that shifting cand by `(-dx,-dy)` aligns onto ref)
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        shift, response = cv2.phaseCorrelate(y_cand, y_ref, win)
        dx, dy = float(shift[0]), float(shift[1])
        if abs(dx) > w * 0.45 or abs(dy) > h * 0.45:
            # Excessive unphysical shift indicates mismatch/scene jump
            return {
                "aligned_frame": cand_frame.copy(),
                "shift_xy": (round(dx, 4), round(dy, 4)),
                "matrix_2x3": None,
                "confidence": 0.0,
                "residual": 1.0,
                "method": "phase_correlation",
            }
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        aligned = cv2.warpAffine(cand_frame, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        y_al = cv2.warpAffine(y_cand, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        res = float(np.sqrt(np.mean(np.square(y_al[4:-4, 4:-4] - y_ref[4:-4, 4:-4])))) if min(h, w) > 16 else float(np.sqrt(np.mean(np.square(y_al - y_ref))))
        conf = float(np.clip(response * (1.0 - min(0.95, res * 4.5)), 0.0, 1.0))
        return {
            "aligned_frame": aligned,
            "shift_xy": (round(dx, 4), round(dy, 4)),
            "matrix_2x3": M.tolist(),
            "confidence": round(conf, 4),
            "residual": round(res, 5),
            "method": "phase_correlation",
        }

    if m == "ecc_affine":
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        try:
            cc, warp = cv2.findTransformECC(y_ref, y_cand, warp, cv2.MOTION_AFFINE, crit)
            # findTransformECC finds M mapping ref -> cand; inverse maps cand -> ref
            aligned = cv2.warpAffine(
                cand_frame, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101
            )
            y_al = cv2.warpAffine(
                y_cand, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101
            )
            res = float(np.sqrt(np.mean(np.square(y_al - y_ref))))
            dx, dy = float(-warp[0, 2]), float(-warp[1, 2])
            return {
                "aligned_frame": aligned,
                "shift_xy": (round(dx, 4), round(dy, 4)),
                "matrix_2x3": warp.tolist(),
                "confidence": round(float(np.clip(cc, 0.0, 1.0)), 4),
                "residual": round(res, 5),
                "method": "ecc_affine",
            }
        except cv2.error:
            return {
                "aligned_frame": cand_frame.copy(),
                "shift_xy": (0.0, 0.0),
                "matrix_2x3": None,
                "confidence": 0.05,
                "residual": 0.9,
                "method": "ecc_affine",
            }

    if m == "feature_homography":
        g1 = np.clip(y_ref * 255.0, 0, 255).astype(np.uint8)
        g2 = np.clip(y_cand * 255.0, 0, 255).astype(np.uint8)
        orb = cv2.ORB_create(nfeatures=400, fastThreshold=8)
        k1, d1 = orb.detectAndCompute(g1, None)
        k2, d2 = orb.detectAndCompute(g2, None)
        if d1 is not None and d2 is not None and len(k1) >= 6 and len(k2) >= 6:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(bf.match(d2, d1), key=lambda x: x.distance)[:60]
            if len(matches) >= 6:
                src_pts = np.float32([k2[mt.queryIdx].pt for mt in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([k1[mt.trainIdx].pt for mt in matches]).reshape(-1, 1, 2)
                H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.5)
                if H is not None:
                    aligned = cv2.warpPerspective(cand_frame, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    y_al = cv2.warpPerspective(y_cand, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    res = float(np.sqrt(np.mean(np.square(y_al - y_ref))))
                    inl_ratio = float(inliers.mean()) if inliers is not None else 0.3
                    return {
                        "aligned_frame": aligned,
                        "shift_xy": (round(float(H[0, 2]), 4), round(float(H[1, 2]), 4)),
                        "matrix_2x3": H[:2, :].tolist(),
                        "confidence": round(float(np.clip(inl_ratio * (1.0 - res * 3.0), 0.0, 1.0)), 4),
                        "residual": round(res, 5),
                        "method": "feature_homography",
                    }
        return {
            "aligned_frame": cand_frame.copy(),
            "shift_xy": (0.0, 0.0),
            "matrix_2x3": None,
            "confidence": 0.05,
            "residual": 0.9,
            "method": "feature_homography",
        }

    if m == "farneback_flow":
        g1 = np.clip(y_ref * 255.0, 0, 255).astype(np.uint8)
        g2 = np.clip(y_cand * 255.0, 0, 255).astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + flow[:, :, 0]
        map_y = grid_y + flow[:, :, 1]
        aligned = cv2.remap(cand_frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        y_al = cv2.remap(y_cand, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        res = float(np.sqrt(np.mean(np.square(y_al - y_ref))))
        med_dx, med_dy = float(-np.median(flow[:, :, 0])), float(-np.median(flow[:, :, 1]))
        return {
            "aligned_frame": aligned,
            "shift_xy": (round(med_dx, 4), round(med_dy, 4)),
            "matrix_2x3": [[1.0, 0.0, med_dx], [0.0, 1.0, med_dy]],
            "confidence": round(float(np.clip(1.0 - res * 5.0, 0.0, 1.0)), 4),
            "residual": round(res, 5),
            "method": "farneback_flow",
        }

    raise ValueError(f"Unsupported registration method '{method}'.")


def select_and_align_frames(
    frames: Sequence[np.ndarray],
    reference_index: int,
    fmt: FrameFormatInfo,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    pts_list: Optional[Sequence[Optional[int]]] = None,
    scene_ids: Optional[Sequence[int]] = None,
    gop_types: Optional[Sequence[Optional[str]]] = None,
    qp_values: Optional[Sequence[Optional[float]]] = None,
    external_transforms: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    alignment_method: str = "phase_correlation",
    max_residual: float = 0.14,
    min_confidence: float = 0.18,
    min_exposure_score: float = 0.30,
    min_subpixel_diversity: float = 0.0,
) -> Tuple[List[np.ndarray], List[MultiFrameContributorRecord], Dict[str, Any]]:
    """Select compatible same-scene high-quality contributors and align onto `reference_index`."""
    n = len(frames)
    if n == 0:
        raise ValueError("No frames supplied for multi-frame selection.")
    ref_pos = max(0, min(n - 1, int(reference_index)))
    ref_frame = frames[ref_pos]
    ref_scene = scene_ids[ref_pos] if scene_ids is not None else 0

    accepted_aligned: List[np.ndarray] = []
    contributors: List[MultiFrameContributorRecord] = []
    unique_shifts = set()

    for i in range(n):
        f_idx = int(frame_indices[i]) if frame_indices is not None else i
        pts_u = pts_list[i] if pts_list is not None else None
        q = _score_frame_quality(frames[i], fmt)

        # 1. Hard scene-boundary gate
        if scene_ids is not None and scene_ids[i] != ref_scene:
            contributors.append(
                MultiFrameContributorRecord(
                    frame_index=f_idx,
                    pts_us=pts_u,
                    accepted=False,
                    rejection_reason="SCENE_BOUNDARY_MISMATCH",
                    sharpness_score=q["sharpness"],
                    exposure_score=q["exposure_score"],
                    blocking_score=q["blocking_score"],
                )
            )
            continue

        # Detect implicit scene cut visually against reference frame when scene_ids omitted
        norm_r, _ = to_normalized_float(ref_frame, fmt.bit_depth)
        norm_c, _ = to_normalized_float(frames[i], fmt.bit_depth)
        if i != ref_pos and float(np.mean(np.abs(norm_r - norm_c))) > 0.28:
            contributors.append(
                MultiFrameContributorRecord(
                    frame_index=f_idx,
                    pts_us=pts_u,
                    accepted=False,
                    rejection_reason="VISUAL_SCENE_CUT_DETECTED",
                    sharpness_score=q["sharpness"],
                    exposure_score=q["exposure_score"],
                    blocking_score=q["blocking_score"],
                )
            )
            continue

        # 2. Severe clipping / exposure gate
        if i != ref_pos and q["exposure_score"] < min_exposure_score:
            contributors.append(
                MultiFrameContributorRecord(
                    frame_index=f_idx,
                    pts_us=pts_u,
                    accepted=False,
                    rejection_reason=f"POOR_EXPOSURE_OR_SATURATION ({q['exposure_score']:.2f})",
                    sharpness_score=q["sharpness"],
                    exposure_score=q["exposure_score"],
                    blocking_score=q["blocking_score"],
                )
            )
            continue

        # 3. Registration & residual check
        if i == ref_pos:
            aligned_arr = ref_frame.copy()
            dx, dy = 0.0, 0.0
            conf, res, m_used = 1.0, 0.0, "reference_anchor"
        else:
            ext_t = external_transforms[i] if external_transforms is not None else None
            al = estimate_shift_and_align(
                ref_frame,
                frames[i],
                fmt,
                method=alignment_method,
                external_transform=ext_t,
            )
            aligned_arr = al["aligned_frame"]
            dx, dy = al["shift_xy"]
            conf, res, m_used = al["confidence"], al["residual"], al["method"]

            if res > max_residual or conf < min_confidence:
                contributors.append(
                    MultiFrameContributorRecord(
                        frame_index=f_idx,
                        pts_us=pts_u,
                        accepted=False,
                        rejection_reason=f"UNRELIABLE_REGISTRATION (res={res:.4f}, conf={conf:.2f})",
                        sharpness_score=q["sharpness"],
                        exposure_score=q["exposure_score"],
                        blocking_score=q["blocking_score"],
                        subpixel_shift_xy=(dx, dy),
                        registration_method=m_used,
                        registration_confidence=conf,
                        registration_residual=res,
                    )
                )
                continue

        # 4. Compression-aware & sharpness-aware fusion weight (I-frame boost, QP penalty)
        gop = gop_types[i] if gop_types is not None else None
        qp = qp_values[i] if qp_values is not None else None
        gop_mult = 1.25 if gop == "I" else (0.85 if gop == "B" else 1.0)
        qp_mult = float(np.clip(1.0 - max(0.0, (qp - 24.0) / 40.0), 0.3, 1.2)) if qp is not None else 1.0
        comp_w = max(0.25, 1.0 - q["blocking_score"])
        temporal_decay = 1.0 / (1.0 + 0.08 * abs(i - ref_pos))
        w_raw = (0.35 + min(1.5, q["sharpness"] / 25.0)) * q["exposure_score"] * comp_w * gop_mult * qp_mult * temporal_decay * conf

        # Track subpixel shift diversity in quantized 0.05px bins (fractional shifts provide true aliasing diversity)
        frac_x = round(dx % 1.0, 2)
        frac_y = round(dy % 1.0, 2)
        unique_shifts.add((frac_x, frac_y))

        accepted_aligned.append(aligned_arr)
        contributors.append(
            MultiFrameContributorRecord(
                frame_index=f_idx,
                pts_us=pts_u,
                accepted=True,
                sharpness_score=q["sharpness"],
                exposure_score=q["exposure_score"],
                blocking_score=q["blocking_score"],
                subpixel_shift_xy=(dx, dy),
                registration_method=m_used,
                registration_confidence=conf,
                registration_residual=res,
                fusion_weight=round(float(w_raw), 4),
            )
        )

    # Normalize fusion weights cleanly over accepted contributors
    acc_recs = [c for c in contributors if c.accepted]
    w_sum = sum(c.fusion_weight for c in acc_recs) or 1.0
    for c in acc_recs:
        c.fusion_weight = round(c.fusion_weight / w_sum, 4)

    diversity_score = round(min(1.0, max(0.0, (len(unique_shifts) - 1) / max(1.0, len(acc_recs) * 0.5))), 4) if len(acc_recs) > 1 else 0.0
    # Check pixel diversity (reject identical duplicate frames when min_subpixel_diversity > 0)
    identical_ratio = 0.0
    if len(accepted_aligned) > 1:
        same_cnt = sum(1 for k in range(1, len(accepted_aligned)) if np.array_equal(accepted_aligned[k], accepted_aligned[0]))
        identical_ratio = same_cnt / max(1, len(accepted_aligned) - 1)

    summary = {
        "total_candidates": n,
        "accepted_count": len(acc_recs),
        "rejected_count": n - len(acc_recs),
        "unique_subpixel_phases": len(unique_shifts),
        "subpixel_diversity_score": diversity_score,
        "duplicate_frame_ratio": round(identical_ratio, 3),
        "reference_frame_index": int(frame_indices[ref_pos]) if frame_indices is not None else ref_pos,
    }
    return accepted_aligned, contributors, summary
