"""Forward Degradation Data-Consistency Residual & Multi-Model Uncertainty Analyzer for M9."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from m9_standalone.core.types import FaceQualityMetrics, RestorationAlternativeRecord


def evaluate_forward_degradation_consistency(
    restored_bgr: np.ndarray,
    original_raw_crop: np.ndarray,
    *,
    blur_sigma: float = 1.4,
    geometry: Optional[Any] = None,
    validity_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Re-apply documented downscale + Gaussian blur degradation model to restored output and compare with raw observation.

    When a 5-point similarity `geometry` with `inverse_matrix_2x3` is available, inverts the aligned restoration back
    into the raw crop pixel grid over the valid mask so roll/scale alignment does not create false residual spikes.
    NOTE: Satisfying forward consistency NEVER proves generative details match true unrecorded face identity.
    """
    oh, ow = original_raw_crop.shape[:2]
    if oh < 4 or ow < 4 or restored_bgr.size == 0:
        return {"residual_rms": 1.0, "residual_max": 1.0, "consistent_within_bound": False, "note": "Invalid shape for forward check."}

    degraded = cv2.GaussianBlur(restored_bgr, (0, 0), max(0.3, float(blur_sigma)))
    valid_proj: Optional[np.ndarray] = None
    used_inverse_warp = False

    if (
        geometry is not None
        and getattr(geometry, "applied_alignment", False)
        and getattr(geometry, "inverse_matrix_2x3", None) is not None
        and len(getattr(geometry, "expanded_bbox_xyxy", [])) >= 2
    ):
        inv_M = np.array(geometry.inverse_matrix_2x3, dtype=np.float64).copy()
        ex1, ey1 = float(geometry.expanded_bbox_xyxy[0]), float(geometry.expanded_bbox_xyxy[1])
        inv_M[0, 2] -= ex1
        inv_M[1, 2] -= ey1
        aw, ah = getattr(geometry, "aligned_wh", (degraded.shape[1], degraded.shape[0]))
        work_deg = degraded if (degraded.shape[1] == aw and degraded.shape[0] == ah) else cv2.resize(degraded, (aw, ah), interpolation=cv2.INTER_AREA)
        reproj = cv2.warpAffine(work_deg, inv_M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if validity_mask is not None and validity_mask.size > 0:
            vm = validity_mask if (validity_mask.shape[1] == aw and validity_mask.shape[0] == ah) else cv2.resize(validity_mask, (aw, ah), interpolation=cv2.INTER_NEAREST)
            warped_mask = cv2.warpAffine(vm, inv_M, (ow, oh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_proj = warped_mask > 127
        else:
            ones = np.full((ah, aw), 255, dtype=np.uint8)
            warped_mask = cv2.warpAffine(ones, inv_M, (ow, oh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_proj = warped_mask > 127
        used_inverse_warp = True
    else:
        reproj = cv2.resize(degraded, (ow, oh), interpolation=cv2.INTER_AREA)

    rf = reproj.astype(np.float32) / 255.0
    if original_raw_crop.dtype == np.uint16:
        of = (original_raw_crop >> 8).astype(np.float32) / 255.0
    else:
        of = original_raw_crop.astype(np.float32) / 255.0
    diff = np.abs(rf - of)
    if valid_proj is not None and int(valid_proj.sum()) >= 16:
        masked = diff[valid_proj]
        rms = float(np.sqrt(np.mean(masked * masked)))
        mad = float(np.mean(masked))
        mx = float(np.max(masked))
    else:
        rms = float(np.sqrt(np.mean(diff * diff)))
        mad = float(np.mean(diff))
        mx = float(np.max(diff))
    consistent = rms <= 0.085
    return {
        "degradation_model": f"gaussian_sigma={blur_sigma:.2f} + {'inverse_affine_' if used_inverse_warp else ''}area_downsample_{ow}x{oh}",
        "used_inverse_warp": used_inverse_warp,
        "residual_mad": round(mad, 4),
        "residual_rms": round(rms, 4),
        "residual_max": round(mx, 4),
        "consistent_within_bound": consistent,
        "limitation": "Forward residual consistency only verifies low-frequency compatibility with the blurry crop; many distinct high-frequency faces share the exact same degraded observation.",
    }


def build_uncertainty_report(
    quality: FaceQualityMetrics,
    alternatives: Dict[str, RestorationAlternativeRecord],
    *,
    continuity_uncertain: bool = False,
    temporal_consistency: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Synthesize non-identity inter-model divergence & source information constraints."""
    alt_keys = [k for k in alternatives.keys() if k != "original_crop" and alternatives[k].image_b64]
    max_unsp = max(
        [float(alternatives[k].comparison_vs_original.get("unsupported_detail_addition_fraction", 0.0)) for k in alt_keys] + [0.0]
    )
    high_residuals = [
        k
        for k in alt_keys
        if alternatives[k].forward_degradation_residual
        and not alternatives[k].forward_degradation_residual.get("consistent_within_bound", True)
    ]

    summary_lines: List[str] = []
    if quality.insufficient_source_detail:
        summary_lines.append(
            f"INSUFFICIENT SOURCE DETAIL: Recorded crop ({quality.face_width_px}x{quality.face_height_px}px, inter-ocular {quality.inter_ocular_px}px, sharpness {quality.laplacian_sharpness}) lacks reliable high-frequency evidence."
        )
    if any(k.startswith(("gfpgan", "codeformer")) for k in alt_keys):
        summary_lines.append(
            "Generative face priors (GFPGAN / CodeFormer) synthesize plausible skin/eye/mouth structures from learned statistics; visual sharpness or agreement across models does NOT verify identity."
        )
    if high_residuals:
        summary_lines.append(f"Forward-degradation residual exceeded conservative bound on variants: {', '.join(high_residuals)}.")
    if continuity_uncertain:
        summary_lines.append("Temporal gaps exist across candidate frames; multi-frame continuity awaits operator confirmation.")

    return {
        "insufficient_source_detail": quality.insufficient_source_detail,
        "source_information_score": quality.source_information_score,
        "max_unsupported_detail_fraction": round(max_unsp, 4),
        "forward_inconsistent_variants": high_residuals,
        "temporal_flicker_index": (temporal_consistency or {}).get("flicker_index", 0.0),
        "statements": summary_lines,
        "forensic_disclosure": (
            "Multiple distinct identities can re-project to the exact same degraded CCTV face crop. "
            "Neither forward-degradation consistency nor multi-model agreement constitutes identification proof."
        ),
    }
