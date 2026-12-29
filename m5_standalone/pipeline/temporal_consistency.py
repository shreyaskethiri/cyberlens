"""Section 6.8 & Spec 2.7: Cross-frame temporal consistency, EMA stabilization & flicker guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from m5_standalone.core.color import (
    apply_luminance_ratio,
    compute_luminance,
    from_normalized_float,
    to_normalized_float,
)
from m5_standalone.core.types import FrameFormatInfo
from m5_standalone.operations.temporal_denoise import detect_scene_cut_between


@dataclass
class TemporalConsistencyController:
    """Tracks cross-frame illumination/white-balance anchors and suppresses enhancement flicker."""

    ema_alpha: float = 0.25
    scene_cut_threshold: float = 0.22
    max_frame_luma_jump: float = 0.045
    enabled: bool = True

    _scene_id: int = 0
    _prev_raw_frame: Optional[np.ndarray] = None
    _ema_raw_luma: Optional[float] = None
    _ema_enh_luma: Optional[float] = None
    _prev_enh_luma: Optional[float] = None
    _ema_channel_gains: Optional[np.ndarray] = None
    _scene_cuts: List[int] = field(default_factory=list)
    _flicker_deltas_raw: List[float] = field(default_factory=list)
    _flicker_deltas_enh: List[float] = field(default_factory=list)

    def reset(self) -> None:
        self._scene_id = 0
        self._prev_raw_frame = None
        self._ema_raw_luma = None
        self._ema_enh_luma = None
        self._prev_enh_luma = None
        self._ema_channel_gains = None
        self._scene_cuts.clear()
        self._flicker_deltas_raw.clear()
        self._flicker_deltas_enh.clear()

    def begin_frame(self, frame_index: int, raw_frame: np.ndarray, fmt: FrameFormatInfo) -> Tuple[bool, int, Dict[str, Any]]:
        """Detect scene cuts against prior raw frame and update EMA luminance anchor."""
        norm, _ = to_normalized_float(raw_frame, fmt.bit_depth)
        y = compute_luminance(norm, fmt.color_space)
        raw_mean = float(y.mean())

        is_cut = False
        cut_diff = 0.0
        if self._prev_raw_frame is not None and self._prev_raw_frame.shape == raw_frame.shape:
            is_cut, cut_diff = detect_scene_cut_between(
                self._prev_raw_frame, raw_frame, fmt.bit_depth, self.scene_cut_threshold
            )
            if is_cut:
                self._scene_id += 1
                self._scene_cuts.append(int(frame_index))
                self._ema_raw_luma = raw_mean
                self._ema_enh_luma = None
                self._prev_enh_luma = None
                self._ema_channel_gains = None

        prev_raw_luma = self._ema_raw_luma
        if self._ema_raw_luma is None:
            self._ema_raw_luma = raw_mean
        else:
            raw_delta = abs(raw_mean - self._ema_raw_luma)
            if not is_cut:
                self._flicker_deltas_raw.append(raw_delta)
            self._ema_raw_luma = (1.0 - self.ema_alpha) * self._ema_raw_luma + self.ema_alpha * raw_mean

        self._prev_raw_frame = raw_frame
        notes = {
            "scene_id": self._scene_id,
            "is_scene_cut": is_cut,
            "scene_cut_diff": round(cut_diff, 4),
            "ema_raw_luma": round(float(self._ema_raw_luma), 4),
            "prev_raw_luma": None if prev_raw_luma is None else round(float(prev_raw_luma), 4),
        }
        return is_cut, self._scene_id, notes

    def stabilize_output(
        self,
        raw_frame: np.ndarray,
        enhanced_frame: np.ndarray,
        fmt: FrameFormatInfo,
        is_scene_cut: bool = False,
    ) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """Stabilize brightness and chroma gains against sudden frame-to-frame enhancement jumps."""
        norm_enh, _ = to_normalized_float(enhanced_frame, fmt.bit_depth)
        y_enh = compute_luminance(norm_enh, fmt.color_space)
        cur_enh_mean = float(y_enh.mean())

        norm_raw, _ = to_normalized_float(raw_frame, fmt.bit_depth)
        y_raw = compute_luminance(norm_raw, fmt.color_space)
        cur_raw_mean = float(y_raw.mean())

        warnings: List[str] = []
        raw_step = 0.0
        enh_step = 0.0
        gain_applied = 1.0

        if self._prev_enh_luma is not None and not is_scene_cut:
            enh_step = abs(cur_enh_mean - self._prev_enh_luma)
            self._flicker_deltas_enh.append(enh_step)

        if not self.enabled or is_scene_cut or self._ema_enh_luma is None:
            self._ema_enh_luma = cur_enh_mean
            self._prev_enh_luma = cur_enh_mean
            if norm_enh.ndim == 3:
                self._ema_channel_gains = norm_enh.mean(axis=(0, 1))
            return enhanced_frame, warnings, {"gain_applied": 1.0, "stabilized_luma": round(cur_enh_mean, 4)}

        # Update EMA of enhanced frame mean cleanly
        target_mean = (1.0 - self.ema_alpha) * self._ema_enh_luma + self.ema_alpha * cur_enh_mean
        raw_diff = abs(cur_raw_mean - (self._ema_raw_luma or cur_raw_mean))

        # Suppress synthetic enhancement-only brightness jitter when source itself didn't flash
        if abs(cur_enh_mean - self._ema_enh_luma) > max(self.max_frame_luma_jump, raw_diff * 1.8) and cur_enh_mean > 1e-4:
            # Blend target midway toward EMA to eliminate artificial strobe
            stabilized_target = 0.72 * target_mean + 0.28 * cur_enh_mean
            gain_applied = float(np.clip(stabilized_target / cur_enh_mean, 0.75, 1.35))
            y_new = np.clip(y_enh * gain_applied, 0.0, 1.0)
            norm_enh = apply_luminance_ratio(norm_enh, y_enh, y_new, fmt.color_space)
            warnings.append(
                f"TEMPORAL_STABILIZATION_APPLIED: Damped enhancement luma jump ({cur_enh_mean:.3f} -> {float(y_new.mean()):.3f}, gain={gain_applied:.3f})."
            )
            cur_enh_mean = float(y_new.mean())

        # Smooth sudden per-channel white-balance jitter mildly across consecutive frames
        if norm_enh.ndim == 3:
            ch_mean = norm_enh.mean(axis=(0, 1))
            if self._ema_channel_gains is not None:
                safe_cur = np.maximum(ch_mean, 1e-4)
                anchor_ch = (1.0 - self.ema_alpha) * self._ema_channel_gains + self.ema_alpha * ch_mean
                ch_corr = np.clip(anchor_ch / safe_cur, 0.90, 1.12)
                # Keep global luma neutral during mild chroma smoothing
                norm_enh = np.clip(norm_enh * ch_corr[None, None, :], 0.0, 1.0)
            self._ema_channel_gains = norm_enh.mean(axis=(0, 1))

        self._ema_enh_luma = (1.0 - self.ema_alpha) * self._ema_enh_luma + self.ema_alpha * cur_enh_mean
        self._prev_enh_luma = cur_enh_mean

        if self._flicker_deltas_raw and self._flicker_deltas_enh:
            raw_f = float(np.mean(self._flicker_deltas_raw[-12:]))
            enh_f = float(np.mean(self._flicker_deltas_enh[-12:]))
            if enh_f > max(0.035, raw_f * 2.5):
                warnings.append(
                    f"FLICKER_WARNING: Mean frame luma delta increased from raw {raw_f:.4f} to enhanced {enh_f:.4f}."
                )

        out = from_normalized_float(norm_enh, enhanced_frame.dtype, fmt.bit_depth)
        return out, warnings, {
            "gain_applied": round(gain_applied, 4),
            "stabilized_luma": round(cur_enh_mean, 4),
            "raw_luma": round(cur_raw_mean, 4),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "scene_count": self._scene_id + 1,
            "scene_cut_frames": list(self._scene_cuts),
            "mean_raw_luma_delta": round(float(np.mean(self._flicker_deltas_raw)), 5) if self._flicker_deltas_raw else 0.0,
            "mean_enhanced_luma_delta": round(float(np.mean(self._flicker_deltas_enh)), 5) if self._flicker_deltas_enh else 0.0,
        }
