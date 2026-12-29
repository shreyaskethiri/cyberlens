"""Section 9.2 - 9.5: Numerically stable Wiener & damped Richardson-Lucy deconvolution."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def _normalize_psf(psf: np.ndarray) -> np.ndarray:
    k = np.maximum(np.asarray(psf, dtype=np.float64), 0.0)
    s = float(k.sum())
    if s <= 1e-12:
        raise ValueError("PSF kernel sum must be positive (> 1e-12).")
    return k / s


def _edgetaper_2d(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Attenuate boundary step transitions via blurred mirror padding before FFT to stop border ringing."""
    kh, kw = psf.shape[:2]
    pad_y, pad_x = max(8, kh), max(8, kw)
    padded = cv2.copyMakeBorder(img.astype(np.float64), pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
    h, w = padded.shape[:2]
    wy = np.ones(h, dtype=np.float64)
    wx = np.ones(w, dtype=np.float64)
    wy[:pad_y] = 0.5 * (1.0 - np.cos(np.pi * np.arange(pad_y) / pad_y))
    wy[h - pad_y :] = wy[:pad_y][::-1]
    wx[:pad_x] = 0.5 * (1.0 - np.cos(np.pi * np.arange(pad_x) / pad_x))
    wx[w - pad_x :] = wx[:pad_x][::-1]
    alpha = np.outer(wy, wx)
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=max(2.0, max(kh, kw) / 3.0))
    return alpha * padded + (1.0 - alpha) * blurred, pad_y, pad_x  # type: ignore[return-value]


def wiener_deconvolve(
    channel_float01: np.ndarray,
    psf: np.ndarray,
    *,
    k_nsr: float = 0.015,
    edge_taper: bool = True,
) -> np.ndarray:
    """Apply boundary-tapered FFT Wiener filter `conj(H) / (|H|^2 + K) * Y` cleanly."""
    k = _normalize_psf(psf)
    nsr = max(1e-5, float(k_nsr))
    h0, w0 = channel_float01.shape[:2]

    if edge_taper:
        work, py, px = _edgetaper_2d(channel_float01, k)
    else:
        py = max(4, k.shape[0] // 2)
        px = max(4, k.shape[1] // 2)
        work = cv2.copyMakeBorder(channel_float01.astype(np.float64), py, py, px, px, cv2.BORDER_REFLECT_101)

    H_pad, W_pad = work.shape
    otf = np.zeros((H_pad, W_pad), dtype=np.float64)
    kh, kw = k.shape
    otf[:kh, :kw] = k
    # Roll kernel center cleanly to (0, 0) for zero-phase OTF alignment
    otf = np.roll(otf, -(kh // 2), axis=0)
    otf = np.roll(otf, -(kw // 2), axis=1)

    H = np.fft.rfft2(otf)
    Y = np.fft.rfft2(work)
    denom = (H.real * H.real + H.imag * H.imag) + nsr
    X = (np.conj(H) / np.maximum(denom, 1e-10)) * Y
    restored_pad = np.fft.irfft2(X, s=(H_pad, W_pad))
    cropped = restored_pad[py : py + h0, px : px + w0]
    return np.clip(cropped, 0.0, 1.0)


def _tv_gradient_div(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Compute normalized divergence `div(grad(x) / |grad(x)|)` for TV-regularized RL damping."""
    gx = np.roll(x, -1, axis=1) - x
    gy = np.roll(x, -1, axis=0) - x
    mag = np.sqrt(gx * gx + gy * gy + eps * eps)
    nx = gx / mag
    ny = gy / mag
    px = nx - np.roll(nx, 1, axis=1)
    py = ny - np.roll(ny, 1, axis=0)
    return px + py


def richardson_lucy_deconvolve(
    channel_float01: np.ndarray,
    psf: np.ndarray,
    *,
    iterations: int = 12,
    tv_reg: float = 0.002,
    damping: float = 0.02,
    convergence_tol: float = 1e-4,
    max_noise_gain: float = 2.6,
) -> Tuple[np.ndarray, Dict[str, Any], List[str]]:
    """Bounded iterative TV-regularized Richardson-Lucy with early stopping & explosion guard."""
    k = _normalize_psf(psf)
    k_flip = k[::-1, ::-1].copy()
    y = np.maximum(channel_float01.astype(np.float64), 1e-5)

    kh, kw = k.shape
    py, px = max(4, kh), max(4, kw)
    y_pad = cv2.copyMakeBorder(y, py, py, px, px, cv2.BORDER_REFLECT_101)
    est = y_pad.copy()

    # Track Laplacian high-frequency variance ratio to catch noise explosion early
    lap_init = float(cv2.Laplacian(y_pad.astype(np.float32), cv2.CV_32F, ksize=3).var()) + 1e-8
    warnings: List[str] = []
    iters_run = 0
    stopped_reason = "completed_max_iterations"
    rel_change = 1.0

    for it in range(1, max(1, int(iterations)) + 1):
        conv = cv2.filter2D(est, cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT_101)
        conv = np.maximum(conv, 1e-5)
        # Damping near noisy regions suppresses amplification when y / conv ~ 1
        ratio = y_pad / conv
        if damping > 0.0:
            ratio = 1.0 + np.tanh((ratio - 1.0) / max(0.05, 1.0 - damping)) * max(0.05, 1.0 - damping)
        corr = cv2.filter2D(ratio, cv2.CV_64F, k_flip, borderType=cv2.BORDER_REFLECT_101)

        if tv_reg > 0.0:
            div_tv = np.clip(_tv_gradient_div(est), -20.0, 20.0)
            reg_denom = np.maximum(1.0 - tv_reg * div_tv, 0.25)
            candidate = est * corr / reg_denom
        else:
            candidate = est * corr

        candidate = np.clip(candidate, 0.0, 1.0)
        rel_change = float(np.sqrt(np.mean(np.square(candidate - est))))
        est = candidate
        iters_run = it

        lap_cur = float(cv2.Laplacian(est.astype(np.float32), cv2.CV_32F, ksize=3).var()) + 1e-8
        noise_gain = float(np.sqrt(lap_cur / lap_init))
        if noise_gain > max_noise_gain and it >= 3:
            stopped_reason = "early_stop_noise_amplification_guard"
            warnings.append(
                f"RL early stop at iteration {it}: high-frequency gain ({noise_gain:.2f}x) exceeded safety bound ({max_noise_gain:.1f}x)."
            )
            break
        if rel_change < convergence_tol and it >= 2:
            stopped_reason = "converged"
            break

    h0, w0 = channel_float01.shape[:2]
    out = np.clip(est[py : py + h0, px : px + w0], 0.0, 1.0)
    return out, {
        "iterations_run": iters_run,
        "stopped_reason": stopped_reason,
        "final_rms_step": round(rel_change, 6),
        "tv_reg": tv_reg,
        "damping": damping,
    }, warnings
