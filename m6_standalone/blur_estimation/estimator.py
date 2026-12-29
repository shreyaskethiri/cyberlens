"""Section 8: Physical PSF builders, edge-spread LSF estimator, FFT blur indicator & kernel search."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m6_standalone.core.color import compute_luminance, extract_roi, to_normalized_float
from m6_standalone.core.types import BlurKernelSpec, FrameFormatInfo, ParameterSource
from m6_standalone.core.validation import infer_frame_format


def build_psf(spec: BlurKernelSpec) -> np.ndarray:
    """Build unit-sum 2D float64 PSF kernel for Gaussian, Disk Defocus, or Linear Motion."""
    ksize = max(3, int(spec.kernel_size) | 1)  # Always odd >= 3
    center = ksize // 2

    if spec.blur_type == "gaussian":
        sigma = max(0.2, float(spec.sigma))
        ax = np.arange(-center, center + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        psf = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    elif spec.blur_type == "defocus":
        radius = max(0.5, float(spec.defocus_radius))
        # Ensure kernel fits disk cleanly
        ksize = max(ksize, int(np.ceil(radius * 2.0 + 3.0)) | 1)
        center = ksize // 2
        yy, xx = np.ogrid[-center : center + 1, -center : center + 1]
        dist = np.sqrt(xx * xx + yy * yy)
        # Soft anti-aliased edge at disk boundary prevents staircase FFT artifacts
        psf = np.clip(radius + 0.5 - dist, 0.0, 1.0).astype(np.float64)
    elif spec.blur_type == "motion":
        length = max(1.5, float(spec.motion_length))
        ksize = max(ksize, int(np.ceil(length + 4.0)) | 1)
        center = ksize // 2
        angle_rad = np.deg2rad(float(spec.motion_angle_deg))
        psf = np.zeros((ksize, ksize), dtype=np.float64)
        dx = 0.5 * (length - 1.0) * np.cos(angle_rad)
        dy = 0.5 * (length - 1.0) * np.sin(angle_rad)
        # Sample densely with subpixel bilinear splatting so non-axis-aligned angles remain exact
        steps = max(32, int(np.ceil(length * 8.0)))
        for t in np.linspace(-1.0, 1.0, steps):
            px = center + t * dx
            py = center + t * dy
            x0, y0 = int(np.floor(px)), int(np.floor(py))
            fx, fy = px - x0, py - y0
            for ix, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                for iy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
                    if 0 <= ix < ksize and 0 <= iy < ksize:
                        psf[iy, ix] += wx * wy
    else:
        # Delta fallback when blur_type == custom/unknown
        psf = np.zeros((ksize, ksize), dtype=np.float64)
        psf[center, center] = 1.0

    s = float(psf.sum())
    if s <= 1e-12:
        psf[center, center] = 1.0
        s = 1.0
    return psf / s


def blur_kernel_to_png_bytes(spec: BlurKernelSpec, upscale_display: int = 180) -> bytes:
    """Render normalized logarithmic/linear visualization PNG of PSF for UI inspection."""
    psf = build_psf(spec)
    peak = max(float(psf.max()), 1e-12)
    vis = np.round((psf / peak) * 255.0).astype(np.uint8)
    vis_big = cv2.resize(vis, (upscale_display, upscale_display), interpolation=cv2.INTER_NEAREST)
    colored = cv2.applyColorMap(vis_big, cv2.COLORMAP_INFERNO)
    cv2.putText(
        colored,
        f"{spec.blur_type.upper()} {psf.shape[0]}x{psf.shape[1]}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 245, 255),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("Failed to encode PSF visualization PNG")
    return buf.tobytes()


def estimate_edge_spread_gaussian(
    frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Estimate optical blur via 10%-90% rise width on strong step edges (LSF ~ Gaussian sigma)."""
    info = fmt or infer_frame_format(frame)
    sub, vroi = extract_roi(frame, roi)
    norm, _ = to_normalized_float(sub, info.bit_depth)
    y = compute_luminance(norm, info.color_space).astype(np.float32)

    h, w = y.shape
    if h < 20 or w < 20:
        return {"sigma_est": 1.2, "confidence": 0.0, "edges_sampled": 0, "rejected": True, "reason": "ROI too small (<20px)."}

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    mag = np.sqrt(gx * gx + gy * gy)
    top_thresh = max(0.08, float(np.percentile(mag, 96)))
    ys_idx, xs_idx = np.where(mag >= top_thresh)
    if len(ys_idx) < 12:
        return {
            "sigma_est": 1.2,
            "confidence": 0.0,
            "edges_sampled": 0,
            "rejected": True,
            "reason": "Low texture / no reliable high-contrast step edges found for edge-spread PSF measurement.",
        }

    # Sample along strongest candidate points perpendicular to edge gradient
    sigmas: List[float] = []
    stride = max(1, len(ys_idx) // 160)
    for k in range(0, len(ys_idx), stride):
        cy, cx = int(ys_idx[k]), int(xs_idx[k])
        if cy < 6 or cy >= h - 6 or cx < 6 or cx >= w - 6:
            continue
        g = float(mag[cy, cx])
        if g < 1e-4:
            continue
        nx, ny = float(gx[cy, cx]) / g, float(gy[cy, cx]) / g
        pts = np.linspace(-5.0, 5.0, 41)
        prof = np.array(
            [
                y[
                    int(np.clip(round(cy + t * ny), 0, h - 1)),
                    int(np.clip(round(cx + t * nx), 0, w - 1)),
                ]
                for t in pts
            ],
            dtype=np.float32,
        )
        pmin, pmax = float(prof.min()), float(prof.max())
        rng_v = pmax - pmin
        if rng_v < 0.08:
            continue
        pnorm = (prof - pmin) / rng_v
        i10 = np.searchsorted(pnorm, 0.15)
        i90 = np.searchsorted(pnorm, 0.85)
        width_15_85 = abs(pts[min(i90, len(pts) - 1)] - pts[min(i10, len(pts) - 1)])
        # For error function ERF, 15%->85% spans ~2.07 * sigma
        sig = float(np.clip(width_15_85 / 2.07, 0.4, 5.5))
        sigmas.append(sig)

    if len(sigmas) < 5:
        return {
            "sigma_est": 1.4,
            "confidence": 0.1,
            "edges_sampled": len(sigmas),
            "rejected": True,
            "reason": "Insufficient monotonic step edges to measure optical blur width reliably.",
        }

    med_sig = float(np.median(sigmas))
    iqr = float(np.percentile(sigmas, 75) - np.percentile(sigmas, 25))
    conf = float(np.clip(min(1.0, len(sigmas) / 45.0) * (1.0 - min(0.8, iqr / 2.5)), 0.15, 0.92))
    return {
        "sigma_est": round(med_sig, 3),
        "confidence": round(conf, 3),
        "edges_sampled": len(sigmas),
        "rejected": False,
        "roi": vroi,
        "assumption": "Gaussian step-edge spread fit on stationary contrast edges; JPEG/H.26x blocking biases narrow edges.",
    }


def estimate_blur_from_frame(
    frame: np.ndarray,
    fmt: Optional[FrameFormatInfo] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    m7_velocity_vector: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Compute measured blur severity, directional FFT indicators & candidate PSF specification."""
    info = fmt or infer_frame_format(frame)
    sub, vroi = extract_roi(frame, roi)
    norm, _ = to_normalized_float(sub, info.bit_depth)
    y = compute_luminance(norm, info.color_space).astype(np.float32)

    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    lap_var = float(lap.var()) * 1000.0

    # Directional gradient anisotropy ratio detects predominant directional blur vs isotropic defocus
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag_sq = gx * gx + gy * gy
    mean_mag = float(mag_sq.mean())
    if mean_mag < 1e-6:
        return {
            "laplacian_sharpness": round(lap_var, 4),
            "blur_severity": 0.95,
            "dominant_blur_indicator": "flat_featureless",
            "anisotropy": 0.0,
            "recommended_kernel": BlurKernelSpec(
                blur_type="gaussian",
                sigma=1.2,
                kernel_size=9,
                estimation_method="insufficient_texture",
                param_source=ParameterSource.DEFAULT,
                confidence=0.0,
                assumptions=["Flat/low-texture region; physical blur kernel cannot be uniquely identified."],
                rejection_reason="INSUFFICIENT_TEXTURE",
            ).model_dump(),
        }

    # Structure tensor coherence & orientation (orthogonal to sharpest gradient = motion axis)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    trace = jxx + jyy
    diff = jxx - jyy
    eig_diff = float(np.sqrt(diff * diff + 4.0 * jxy * jxy))
    coherence = float(np.clip(eig_diff / max(trace, 1e-8), 0.0, 1.0))

    # Dominant gradient angle -> perpendicular direction is candidate motion streak axis
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, diff)
    motion_angle_deg = float((np.rad2deg(grad_angle) + 90.0) % 180.0)

    # 2D FFT high-frequency energy fraction
    win = np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1])).astype(np.float32)
    f_shift = np.fft.fftshift(np.fft.fft2((y - float(y.mean())) * win))
    psd = np.abs(f_shift) ** 2
    cy, cx = psd.shape[0] // 2, psd.shape[1] // 2
    yy, xx = np.ogrid[: psd.shape[0], : psd.shape[1]]
    dist = np.sqrt(((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2)
    hf_ratio = float(psd[dist >= 0.35].sum() / max(float(psd.sum()), 1e-9))

    edge_res = estimate_edge_spread_gaussian(frame, info, roi)
    blur_sev = float(np.clip(1.0 - min(1.0, hf_ratio / 0.18), 0.05, 0.98))

    if m7_velocity_vector is not None:
        vx, vy = m7_velocity_vector
        speed = float(np.hypot(vx, vy))
        est_len = float(np.clip(speed * 0.45, 2.5, 29.0))
        ang = float(np.rad2deg(np.arctan2(vy, vx)) % 180.0)
        ker = BlurKernelSpec(
            blur_type="motion",
            kernel_size=int(np.ceil(est_len + 4.0)) | 1,
            motion_length=round(est_len, 2),
            motion_angle_deg=round(ang, 1),
            estimation_method="m7_velocity_derived",
            param_source=ParameterSource.EXTERNAL_M4_M7,
            confidence=0.65,
            assumptions=[
                f"External velocity v=({vx:.2f},{vy:.2f}) px/frame scaled by nominal 0.45 shutter fraction (actual exposure fraction unverified)."
            ],
        )
        indicator = "motion_dominant"
    elif coherence >= 0.32 and blur_sev >= 0.35:
        est_len = float(np.clip(3.0 + blur_sev * 11.0, 3.0, 21.0))
        ker = BlurKernelSpec(
            blur_type="motion",
            kernel_size=int(np.ceil(est_len + 4.0)) | 1,
            motion_length=round(est_len, 2),
            motion_angle_deg=round(motion_angle_deg, 1),
            estimation_method="fft_structure_tensor_indicator",
            param_source=ParameterSource.AUTO_ESTIMATED,
            confidence=round(float(np.clip(coherence * 0.8, 0.2, 0.72)), 3),
            assumptions=[
                "Gradient coherence indicator suggests directional smear; not an exact calibrated shutter measurement."
            ],
        )
        indicator = "directional_motion_indicator"
    else:
        sig = float(edge_res["sigma_est"]) if not edge_res["rejected"] else round(0.8 + blur_sev * 1.8, 2)
        ker = BlurKernelSpec(
            blur_type="gaussian",
            kernel_size=max(7, int(np.ceil(sig * 4.5)) | 1),
            sigma=round(sig, 3),
            estimation_method="edge_spread_lsf" if not edge_res["rejected"] else "fft_falloff_heuristic",
            param_source=ParameterSource.AUTO_ESTIMATED,
            confidence=round(float(edge_res.get("confidence", 0.35)), 3),
            assumptions=[edge_res.get("assumption", "Estimated isotropic optical Gaussian PSF.")],
        )
        indicator = "optical_defocus_or_soft"

    return {
        "laplacian_sharpness": round(lap_var, 4),
        "hf_fft_energy_ratio": round(hf_ratio, 5),
        "blur_severity": round(blur_sev, 3),
        "gradient_coherence": round(coherence, 3),
        "candidate_motion_angle_deg": round(motion_angle_deg, 1),
        "dominant_blur_indicator": indicator,
        "edge_spread": edge_res,
        "roi": vroi,
        "recommended_kernel": ker.model_dump(),
    }


def search_best_kernel_via_consistency(
    frame: np.ndarray,
    blur_type: str = "motion",
    fmt: Optional[FrameFormatInfo] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Any]:
    """Grid-search PSF parameters over ROI comparing sharpness vs forward observation residual."""
    from m6_standalone.deconvolution.classical import wiener_deconvolve

    info = fmt or infer_frame_format(frame)
    sub, vroi = extract_roi(frame, roi)
    norm, _ = to_normalized_float(sub, info.bit_depth)
    y_obs = compute_luminance(norm, info.color_space).astype(np.float64)

    est = estimate_blur_from_frame(sub, info)
    base_ang = float(est["candidate_motion_angle_deg"])

    candidates: List[Tuple[BlurKernelSpec, float, float]] = []
    if blur_type == "motion":
        lengths = [4.0, 7.0, 10.0, 14.0]
        angles = sorted({round((base_ang + da) % 180.0, 1) for da in (-20.0, 0.0, 20.0)})
        specs = [
            BlurKernelSpec(
                blur_type="motion",
                kernel_size=int(np.ceil(L + 4.0)) | 1,
                motion_length=L,
                motion_angle_deg=a,
                estimation_method="semi_blind_wiener_grid_search",
                param_source=ParameterSource.AUTO_ESTIMATED,
                assumptions=[f"Searched L={lengths}, angles={angles} on ROI."],
            )
            for L in lengths
            for a in angles
        ]
    elif blur_type == "defocus":
        radii = [1.5, 2.5, 3.5, 5.0]
        specs = [
            BlurKernelSpec(
                blur_type="defocus",
                kernel_size=int(np.ceil(r * 2.0 + 3.0)) | 1,
                defocus_radius=r,
                estimation_method="semi_blind_defocus_search",
                param_source=ParameterSource.AUTO_ESTIMATED,
                assumptions=[f"Searched defocus_radius={radii}."],
            )
            for r in radii
        ]
    else:
        sigmas = [0.9, 1.4, 2.0, 2.8]
        specs = [
            BlurKernelSpec(
                blur_type="gaussian",
                kernel_size=max(7, int(np.ceil(s * 4.0)) | 1),
                sigma=s,
                estimation_method="semi_blind_gaussian_search",
                param_source=ParameterSource.AUTO_ESTIMATED,
                assumptions=[f"Searched sigma={sigmas}."],
            )
            for s in sigmas
        ]

    best_score = -1e9
    best_spec = specs[0]
    for sp in specs:
        psf = build_psf(sp)
        restored = wiener_deconvolve(y_obs, psf, k_nsr=0.025, edge_taper=True)
        # Forward re-blur consistency + gradient kurtosis sharpness score (penalizes ringing spikes)
        reblur = cv2.filter2D(restored, cv2.CV_64F, psf[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101)
        rms_res = float(np.sqrt(np.mean((reblur - y_obs) ** 2)))
        lap_r = cv2.Laplacian(restored.astype(np.float32), cv2.CV_32F, ksize=3)
        tv = float(np.mean(np.abs(np.diff(restored, axis=0))) + np.mean(np.abs(np.diff(restored, axis=1))))
        sharp = float(np.percentile(np.abs(lap_r), 95))
        score = sharp - 25.0 * rms_res - 1.5 * tv
        candidates.append((sp, round(rms_res, 5), round(score, 4)))
        if score > best_score:
            best_score = score
            best_spec = sp

    best_spec.confidence = 0.62
    best_rms = min((c[1] for c in candidates), default=0.0)
    return {
        "best_kernel": best_spec.model_dump(),
        "best_consistency_rms": best_rms,
        "candidates_tested": len(candidates),
        "roi": vroi,
    }
