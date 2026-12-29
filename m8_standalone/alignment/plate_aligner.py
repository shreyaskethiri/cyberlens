"""Multi-Frame Plate Burst Sub-Pixel Alignment & Outlier Rejection for M8."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


def _photometric_metrics(ref_bgr: np.ndarray, cand_bgr: np.ndarray) -> Tuple[float, float]:
    """Return normalized Mean Absolute Difference (MAD) and Normalized Cross-Correlation (NCC)."""
    r = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    c = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    # Crop 10% border to avoid warp boundary artifacts
    h, w = r.shape
    my, mx = max(1, int(0.1 * h)), max(1, int(0.1 * w))
    r_in = r[my : h - my, mx : w - mx]
    c_in = c[my : h - my, mx : w - mx]
    if r_in.size == 0:
        r_in, c_in = r, c
    mad = float(np.mean(np.abs(r_in - c_in)))
    r0 = r_in - r_in.mean()
    c0 = c_in - c_in.mean()
    denom = float(np.sqrt((r0 * r0).sum() * (c0 * c0).sum()))
    ncc = float((r0 * c0).sum() / denom) if denom > 1e-6 else 0.0
    return mad, ncc


def align_plate_burst(
    crops_bgr: Sequence[np.ndarray],
    reference_index: int = 0,
    *,
    frame_indices: Optional[Sequence[int]] = None,
    method: str = "ecc_euclidean",  # phase_correlation | ecc_euclidean | orb_homography | optical_flow
    max_residual: float = 0.16,
    min_ncc: float = 0.55,
    scale_up: int = 2,
) -> Dict[str, Any]:
    """Align usable plate crops sub-pixel-accurately onto `reference_index` and reject occluded/misaligned outliers."""
    if not crops_bgr:
        return {"aligned_upscaled": [], "contributors": [], "reference_index": reference_index}

    ref_idx = max(0, min(len(crops_bgr) - 1, int(reference_index)))
    ref_raw = crops_bgr[ref_idx]
    h0, w0 = ref_raw.shape[:2]
    tw, th = w0 * scale_up, h0 * scale_up

    ref_up = cv2.resize(ref_raw, (tw, th), interpolation=cv2.INTER_CUBIC)
    ref_gray = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    aligned_list: List[np.ndarray] = []
    contributors: List[Dict[str, Any]] = []

    for i, c in enumerate(crops_bgr):
        fnum = int(frame_indices[i]) if frame_indices and i < len(frame_indices) else i
        c_res = cv2.resize(c, (w0, h0), interpolation=cv2.INTER_CUBIC)
        c_up = cv2.resize(c_res, (tw, th), interpolation=cv2.INTER_CUBIC)

        if i == ref_idx:
            aligned_list.append(ref_up.copy())
            contributors.append(
                {
                    "slot": i,
                    "frame_index": fnum,
                    "is_reference": True,
                    "method": "reference",
                    "mad_residual": 0.0,
                    "ncc": 1.0,
                    "accepted": True,
                    "weight": 1.0,
                    "rejection_reason": None,
                }
            )
            continue

        c_gray = cv2.cvtColor(c_up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        warped_up = c_up.copy()
        used_m = method

        try:
            if method == "phase_correlation":
                (dx, dy), _ = cv2.phaseCorrelate(c_gray, ref_gray)
                M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                warped_up = cv2.warpAffine(c_up, M, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            elif method == "orb_homography":
                orb = cv2.ORB_create(300)
                k1, d1 = orb.detectAndCompute((c_gray * 255).astype(np.uint8), None)
                k2, d2 = orb.detectAndCompute((ref_gray * 255).astype(np.uint8), None)
                if d1 is not None and d2 is not None and len(k1) >= 6 and len(k2) >= 6:
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)[:40]
                    if len(matches) >= 6:
                        src_p = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                        dst_p = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                        H, _ = cv2.findHomography(src_p, dst_p, cv2.RANSAC, 2.5)
                        if H is not None:
                            warped_up = cv2.warpPerspective(c_up, H, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        else:
                            used_m = "ecc_fallback"
                else:
                    used_m = "ecc_fallback"
            elif method == "optical_flow":
                flow = cv2.calcOpticalFlowFarneback(ref_gray, c_gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                gx, gy = np.meshgrid(np.arange(tw, dtype=np.float32), np.arange(th, dtype=np.float32))
                map_x = gx + flow[:, :, 0]
                map_y = gy + flow[:, :, 1]
                warped_up = cv2.remap(c_up, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if method == "ecc_euclidean" or used_m == "ecc_fallback":
                warp_m = np.eye(2, 3, dtype=np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
                try:
                    _, warp_m = cv2.findTransformECC(ref_gray, c_gray, warp_m, cv2.MOTION_EUCLIDEAN, criteria)
                    warped_up = cv2.warpAffine(
                        c_up, warp_m, (tw, th), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
                    )
                except cv2.error:
                    # Fallback to phase correlation shift
                    (dx, dy), _ = cv2.phaseCorrelate(c_gray, ref_gray)
                    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    warped_up = cv2.warpAffine(c_up, M, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    used_m = "phase_fallback"
        except Exception:
            warped_up = c_up.copy()

        mad, ncc = _photometric_metrics(ref_up, warped_up)
        rej = None
        if mad > max_residual:
            rej = f"ALIGNMENT_RESIDUAL_EXCEEDED ({mad:.3f} > {max_residual:.2f})"
        elif ncc < min_ncc:
            rej = f"LOW_STRUCTURAL_NCC ({ncc:.3f} < {min_ncc:.2f})"

        accepted = rej is None
        weight = max(0.05, round(ncc * (1.0 - mad), 4)) if accepted else 0.0
        if accepted:
            aligned_list.append(warped_up)

        contributors.append(
            {
                "slot": i,
                "frame_index": fnum,
                "is_reference": False,
                "method": used_m,
                "mad_residual": round(mad, 4),
                "ncc": round(ncc, 4),
                "accepted": accepted,
                "weight": weight,
                "rejection_reason": rej,
            }
        )

    return {
        "aligned_upscaled": aligned_list,
        "contributors": contributors,
        "reference_index": ref_idx,
        "upscaled_size_wh": (tw, th),
    }
