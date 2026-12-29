"""Modular Intelligent Preprocessing Decision Engine (Phase 7C: P05, P11, P17)."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import psutil


class DecisionRecorder:
    """Records human-readable, evidence-linked processing decisions."""

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []

    def record(
        self,
        stage: str,
        decision: str,
        reason: str,
        *,
        plain_summary: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        actions: Optional[List[str]] = None,
        duration_ms: float = 0.0,
    ) -> Dict[str, Any]:
        item = {
            "step_index": len(self._entries) + 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "decision": decision,
            "reason": reason,
            "plain_summary": plain_summary or reason,
            "metrics": metrics or {},
            "actions": actions or [],
            "duration_ms": round(float(duration_ms), 2),
        }
        self._entries.append(item)
        return item

    def entries(self) -> List[Dict[str, Any]]:
        return list(self._entries)


class ResourceManager:
    """Assesses local CPU, RAM, and available acceleration runtimes."""

    def inspect(self) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        avail_mb = round(vm.available / (1024 ** 2), 1)
        total_mb = round(vm.total / (1024 ** 2), 1)
        cpu_count = int(os.cpu_count() or 4)
        runtimes = ["cpu"]
        try:
            import onnxruntime as ort  # noqa: F401
            runtimes.append("onnxruntime")
        except Exception:
            pass
        try:
            import openvino  # noqa: F401
            runtimes.append("openvino")
        except Exception:
            pass
        return {
            "available_ram_mb": avail_mb,
            "total_ram_mb": total_mb,
            "cpu_threads": cpu_count,
            "supported_runtimes": runtimes,
            "memory_pressure": "tight" if avail_mb < 1600 else ("moderate" if avail_mb < 3500 else "healthy"),
        }


class QualityProfiler:
    """Multi-segment photometric, blur, noise, compression, haze, and motion-jitter profiler."""

    def profile_video(self, src: Path, *, max_samples: int = 9) -> Dict[str, Any]:
        from m5_standalone.metrics.analyzer import analyze_video_sample
        from m5_standalone.video.io import probe_video, sample_video_frames

        t0 = time.perf_counter()
        meta = probe_video(src)
        # Keep long recordings represented without retaining a full frame buffer.
        # At most one additional sample per 30 seconds, capped by max_samples.
        duration_s = (int(meta.frame_count or 0) / float(meta.fps)) if meta.frame_count and meta.fps else 0.0
        desired = max(9, int(np.ceil(duration_s / 30.0)))
        n_samples = min(max_samples, max(1, int(meta.frame_count or max_samples)), desired)
        indices, frames, _ = sample_video_frames(src, max_samples=n_samples, meta=meta)
        phot = analyze_video_sample(
            frames,
            meta.to_format_info(),
            frame_indices=indices,
            allow_ai_recommendation=False,
        )
        summary = dict(phot.get("summary") or {})

        blur_vals: List[float] = []
        noise_vals: List[float] = []
        block_vals: List[float] = []
        haze_vals: List[float] = []
        clip_hi_vals: List[float] = []
        jitter_vals: List[float] = []
        sampled_luminance: List[float] = []

        prev_gray: Optional[np.ndarray] = None
        for fr in frames:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            g_f = gray.astype(np.float32)
            sampled_luminance.append(float(np.mean(g_f) / 255.0))

            # Focus / blur sharpness score via Laplacian variance
            lap = cv2.Laplacian(g_f, cv2.CV_32F)
            blur_vals.append(float(np.var(lap)))

            # Noise estimate via high-frequency median residual (MAD)
            med = cv2.medianBlur(gray, 3).astype(np.float32)
            resid = np.abs(g_f - med)
            noise_vals.append(float(np.median(resid) * 1.4826))

            # 8x8 DCT/block boundary artifact indicator
            if gray.shape[0] >= 32 and gray.shape[1] >= 32:
                col_diff = np.mean(np.abs(g_f[:, 7::8] - g_f[:, 6::8]))
                inner_diff = np.mean(np.abs(g_f[:, 3::8] - g_f[:, 2::8]))
                block_vals.append(float(max(0.0, col_diff - inner_diff)))

            # Dark-channel minimum proxy for haze/washout
            if fr.ndim == 3:
                dark = np.min(fr.astype(np.float32) / 255.0, axis=2)
                haze_vals.append(float(np.percentile(dark, 50)))

            clip_hi_vals.append(float(np.mean(gray >= 250) * 100.0))

            if prev_gray is not None and prev_gray.shape == gray.shape:
                shift, _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(gray))
                jitter_vals.append(float(np.hypot(shift[0], shift[1])))
            prev_gray = gray

        lum = float(summary.get("luminance_mean") if summary.get("luminance_mean") is not None else 0.5)
        rms = float(summary.get("rms_contrast") if summary.get("rms_contrast") is not None else 0.2)
        under = float(summary.get("underexposed_pct") if summary.get("underexposed_pct") is not None else 0.0)
        sharpness = float(np.median(blur_vals)) if blur_vals else 0.0
        noise_mad = float(np.median(noise_vals)) if noise_vals else 0.0
        blocking = float(np.median(block_vals)) if block_vals else 0.0
        haze_score = float(np.median(haze_vals)) if haze_vals else 0.0
        clip_pct = float(np.median(clip_hi_vals)) if clip_hi_vals else 0.0
        motion_shift = float(np.median(jitter_vals)) if jitter_vals else 0.0
        mixed_lighting = bool(sampled_luminance and min(sampled_luminance) < 0.18 and max(sampled_luminance) > 0.35)

        degradations: List[str] = []
        if lum < 0.22 or under > 45.0:
            degradations.append("low_light")
        if rms < 0.11:
            degradations.append("low_contrast")
        if noise_mad > 4.2:
            degradations.append("sensor_noise")
        if sharpness < 75.0:
            degradations.append("soft_focus_or_blur")
        if blocking > 1.6:
            degradations.append("compression_blocking")
        if haze_score > 0.34 and rms < 0.16:
            degradations.append("haze_or_glare")
        if not degradations:
            degradations.append("acceptable_source_quality")

        return {
            "width": int(meta.width),
            "height": int(meta.height),
            "frame_count": int(meta.frame_count),
            "fps": float(meta.fps or 25.0),
            "sampled_indices": list(indices),
            "sampled_luminance": [round(value, 4) for value in sampled_luminance],
            "mixed_lighting": mixed_lighting,
            "sampling_policy": "uniform_span; short_clip_target_9; additional_long_clip_sample_per_30s",
            "sample_cap": int(max_samples),
            "luminance_mean": round(lum, 4),
            "rms_contrast": round(rms, 4),
            "underexposed_pct": round(under, 2),
            "overexposed_pct": round(clip_pct, 2),
            "sharpness_lap_var": round(sharpness, 2),
            "noise_mad": round(noise_mad, 3),
            "blocking_score": round(blocking, 3),
            "haze_proxy": round(haze_score, 3),
            "interframe_shift_px": round(motion_shift, 2),
            "degradations": degradations,
            "m5_recommendations": [str(s.get("operation")) for s in (phot.get("recommendations") or {}).get("recommended_steps") or []],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


class ProcessingPlanner:
    """Selects conservative, evidence-justified preprocessing only when measurements warrant it."""

    def build_plan(
        self,
        profile: Dict[str, Any],
        objectives: List[str],
        *,
        processing_profile: str = "balanced",
        enable_auto_restoration: bool = True,
        force_global_preprocess: bool = False,
        allow_lead: bool = False,
        resources: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prof_mode = str(processing_profile or "balanced").strip().lower()
        degs = set(profile.get("degradations") or [])
        lum = float(0.5 if profile.get("luminance_mean") is None else profile["luminance_mean"])
        rms = float(0.2 if profile.get("rms_contrast") is None else profile["rms_contrast"])
        under = float(profile.get("underexposed_pct") or 0.0)
        noise = float(profile.get("noise_mad") or 0.0)
        want_objects = "objects_people" in objectives

        global_steps: List[Dict[str, Any]] = []
        apply_global = False
        apply_detail_cleanup = False
        reason_lines: List[str] = []

        if bool(profile.get("mixed_lighting")) and not force_global_preprocess:
            reason_lines.append("Sampled footage contains both dark and bright intervals; withholding one global correction and reserving recovery for local target crops.")
        elif not enable_auto_restoration and not force_global_preprocess:
            reason_lines.append("Operator disabled global preprocessing; analyzing verified original imagery directly.")
        elif prof_mode == "fast" and not force_global_preprocess:
            reason_lines.append("Fast profile active: skipping global re-encode and reserving enhancement for local Pass-2 target crops.")
        elif force_global_preprocess or (want_objects and ("low_light" in degs or (under > 45.0 and rms < 0.10))):
            apply_global = True
            global_steps.append({"module": "M5", "operation": "gamma", "params": {"gamma": 1.35 if lum < 0.16 else 1.25, "luminance_only": True}})
            global_steps.append({"module": "M5", "operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}})
            reason_lines.append(
                f"Low illumination detected (mean brightness={lum:.2f}, dark area={under:.1f}%, contrast={rms:.2f}); "
                "applying balanced brightness & contrast lift before scanning."
            )
        elif prof_mode == "thorough" and "haze_or_glare" in degs:
            apply_global = True
            global_steps.append({"module": "M5", "operation": "dark_channel_prior", "params": {"omega": 0.75, "t0": 0.18}})
            reason_lines.append("Measured washout/haze across sample segments; applying conservative contrast recovery.")
        else:
            reason_lines.append(
                f"Measured footage visibility is usable (brightness={lum:.2f}, contrast={rms:.2f}, noise={noise:.2f}). "
                "Preserving original pixels for first-pass detection; localized recovery will run only on difficult plate or face crops."
            )

        if apply_global and prof_mode in ("thorough", "ai_assisted") and "compression_blocking" in degs:
            apply_detail_cleanup = True
            global_steps.append({"module": "M6", "operation": "h26x_deblock", "params": {"strength": 0.45}})
            reason_lines.append("Compression block boundaries detected; adding gentle deblocking filter.")

        mem_pressure = (resources or {}).get("memory_pressure", "healthy")
        if mem_pressure == "tight" and prof_mode == "thorough":
            reason_lines.append("System memory headroom is tight; keeping temporal buffers compact.")

        return {
            "apply_global_preprocess": apply_global,
            "apply_detail_cleanup": apply_detail_cleanup,
            "allow_lead": bool(allow_lead or prof_mode == "ai_assisted"),
            "processing_profile": prof_mode,
            "planned_steps": global_steps,
            "analysis_summary": profile,
            "reason": " ".join(reason_lines),
            "pass2_local_recovery_enabled": True,
        }


class QualityEvaluator:
    """Verifies whether preprocessing improved metrics without introducing clipping or degradation."""

    def compare(self, orig_src: Path, derived_src: Path, *, max_samples: int = 5) -> Dict[str, Any]:
        profiler = QualityProfiler()
        before = profiler.profile_video(orig_src, max_samples=max_samples)
        after = profiler.profile_video(derived_src, max_samples=max_samples)
        d_lum = round(float(after["luminance_mean"]) - float(before["luminance_mean"]), 4)
        d_rms = round(float(after["rms_contrast"]) - float(before["rms_contrast"]), 4)
        d_sharp = round(float(after["sharpness_lap_var"]) - float(before["sharpness_lap_var"]), 2)
        d_clip = round(float(after["overexposed_pct"]) - float(before["overexposed_pct"]), 2)
        # Accept derivative unless severe highlight blowout (>15% extra clipping) or >40% sharpness collapse
        accepted = not (d_clip > 15.0 or (before["sharpness_lap_var"] > 30 and after["sharpness_lap_var"] < before["sharpness_lap_var"] * 0.55))
        return {
            "accepted": accepted,
            "before": before,
            "after": after,
            "deltas": {
                "luminance_delta": d_lum,
                "contrast_delta": d_rms,
                "sharpness_delta": d_sharp,
                "overexposed_delta_pct": d_clip,
            },
            "verdict_note": (
                f"Contrast {d_rms:+.3f}, sharpness {d_sharp:+.1f}; clipping change {d_clip:+.1f}%."
                if accepted
                else f"Withheld enhancement side-effect warning: clipping {d_clip:+.1f}%, sharpness {d_sharp:+.1f}."
            ),
        }


class ProcessingExecutor:
    """Executes automatic preprocessing through existing bounded M5/M6 pipeline adapters."""

    def execute(
        self,
        session_id: str,
        evidence_id: str,
        *,
        start_frame: int,
        end_frame: Optional[int],
        plan: Dict[str, Any],
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[Any] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        from forensic_workbench.adapters.m5_m9_adapter import run_auto_preprocess_evidence

        return run_auto_preprocess_evidence(
            session_id,
            evidence_id,
            start_frame=start_frame,
            end_frame=end_frame,
            allow_lead=bool(plan.get("allow_lead", False)),
            watermark_lead=True,
            apply_detail_cleanup=bool(plan.get("apply_detail_cleanup", False)),
            enable_stabilization=False,
            precomputed_plan=plan,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
        )
