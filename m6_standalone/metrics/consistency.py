"""Section 15 & Spec 3.7: Physics-Informed Forward Restoration Consistency Verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from m6_standalone.blur_estimation.estimator import build_psf
from m6_standalone.core.color import compute_luminance, to_normalized_float
from m6_standalone.core.types import (
    BlurKernelSpec,
    ConsistencyVerdict,
    FrameFormatInfo,
    OperationalTier,
)
from m6_standalone.core.validation import infer_frame_format


def _spatial_autocorrelation_2d(residual: np.ndarray) -> float:
    """Measure lag-1 spatial correlation of residuals; random sensor noise is near 0, missed structure > 0.3."""
    r = residual - float(residual.mean())
    var = float(np.mean(r * r))
    if var < 1e-10:
        return 0.0
    if r.shape[0] < 4 or r.shape[1] < 4:
        return 0.0
    corr_x = float(np.mean(r[:, :-1] * r[:, 1:]) / var)
    corr_y = float(np.mean(r[:-1, :] * r[1:, :]) / var)
    return round(float(np.clip(max(abs(corr_x), abs(corr_y)), 0.0, 1.0)), 4)


def evaluate_restoration_consistency(
    observed_frame: np.ndarray,
    restored_frame: np.ndarray,
    *,
    fmt_obs: Optional[FrameFormatInfo] = None,
    scale_factor: float = 1.0,
    blur_kernel: Optional[BlurKernelSpec] = None,
    effective_tier: OperationalTier = OperationalTier.EVIDENTIARY,
    rms_sigma_mult: float = 1.8,
) -> Dict[str, Any]:
    """Re-degrade `restored_frame` by `(D, B)` and verify consistency against `observed_frame`."""
    info_o = fmt_obs or infer_frame_format(observed_frame)
    no, _ = to_normalized_float(observed_frame, info_o.bit_depth)
    yo = compute_luminance(no, info_o.color_space).astype(np.float64)

    info_r = infer_frame_format(restored_frame)
    nr, _ = to_normalized_float(restored_frame, info_r.bit_depth)
    yr = compute_luminance(nr, info_r.color_space).astype(np.float64)

    oh, ow = yo.shape[:2]
    rh, rw = yr.shape[:2]

    # Forward degradation pass: optional blur B + downsample D back to observation dimensions `(oh, ow)`
    re_deg = yr.copy()
    if blur_kernel is not None and blur_kernel.blur_type != "unknown":
        psf = build_psf(blur_kernel)
        if abs(rw / max(1, ow) - 1.0) > 0.15:
            sf_est = max(1, int(round(rw / max(1, ow))))
            kh = max(3, (psf.shape[0] * sf_est) | 1)
            psf_hr = cv2.resize(psf, (kh, kh), interpolation=cv2.INTER_LINEAR)
            psf_hr /= max(float(psf_hr.sum()), 1e-12)
            re_deg = cv2.filter2D(re_deg, cv2.CV_64F, psf_hr, borderType=cv2.BORDER_REFLECT_101)
        else:
            re_deg = cv2.filter2D(re_deg, cv2.CV_64F, psf, borderType=cv2.BORDER_REFLECT_101)

    if (rh, rw) != (oh, ow):
        re_deg = cv2.resize(re_deg, (ow, oh), interpolation=cv2.INTER_AREA)

    # Ignore 4px borders to avoid padding-edge bias when image is larger than 24px
    if min(oh, ow) > 24:
        r_diff = yo[4:-4, 4:-4] - re_deg[4:-4, 4:-4]
    else:
        r_diff = yo - re_deg

    res_rms = float(np.sqrt(np.mean(r_diff * r_diff)))
    res_max = float(np.max(np.abs(r_diff)))
    autocorr = _spatial_autocorrelation_2d(r_diff)

    # Estimate observation sensor noise sigma via MAD on high-pass median residual
    med_o = cv2.medianBlur(yo.astype(np.float32), 3).astype(np.float64)
    obs_sigma = max(0.012, float(np.median(np.abs(yo - med_o)) * 1.4826))
    tol_rms = max(0.045, obs_sigma * rms_sigma_mult)

    # Color consistency check (for color inputs downscaled to obs size)
    color_shift = 0.0
    if no.ndim == 3 and nr.ndim == 3:
        nr_small = cv2.resize(nr, (ow, oh), interpolation=cv2.INTER_AREA) if (rh, rw) != (oh, ow) else nr
        color_shift = float(np.mean(np.abs(nr_small.mean(axis=(0, 1)) - no.mean(axis=(0, 1)))))

    # Verdict logic
    warnings: List[str] = []
    if res_rms > tol_rms or (autocorr > 0.72 and res_rms > 0.032):
        if effective_tier == OperationalTier.LEAD:
            verdict = ConsistencyVerdict.POSSIBLE_HALLUCINATION
            warnings.append(
                f"POSSIBLE_HALLUCINATION: Re-degraded AI output deviates from observation "
                f"(RMS={res_rms:.4f} > bound={tol_rms:.4f}, autocorr={autocorr:.2f}). Details may be fabricated."
            )
        else:
            verdict = ConsistencyVerdict.INCONSISTENT
            warnings.append(
                f"INCONSISTENT_RESTORATION: Re-degraded output fails forward residual check "
                f"(RMS={res_rms:.4f} > bound={tol_rms:.4f}, autocorr={autocorr:.2f}). Likely wrong kernel/transform."
            )
    else:
        verdict = ConsistencyVerdict.CONSISTENT

    if color_shift > 0.035:
        warnings.append(f"COLOR_DRIFT_WARNING: Mean channel shift {color_shift:.3f} vs original observation.")

    return {
        "verdict": verdict.value,
        "observation_residual_rms": round(res_rms, 5),
        "observation_residual_max": round(res_max, 5),
        "noise_sigma_est": round(obs_sigma, 5),
        "residual_tolerance_rms": round(tol_rms, 5),
        "residual_autocorrelation": autocorr,
        "color_drift": round(color_shift, 4),
        "ambiguity_note": (
            "Forward observation consistency is a necessary sanity check, not proof of uniqueness: "
            "distinct textures (e.g., ambiguous plate characters 8 vs B) can project similarly under blur + downsampling."
        ),
        "warnings": warnings,
    }
