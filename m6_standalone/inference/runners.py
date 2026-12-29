"""Reusable functional AI inference runners wrapping M6InferenceManager."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from m6_standalone.core.color import from_normalized_float, to_normalized_float
from m6_standalone.core.types import FrameFormatInfo
from m6_standalone.inference.manager import get_inference_manager


def run_single_image_ai_model(
    model_id: str,
    frame: np.ndarray,
    fmt: FrameFormatInfo,
    *,
    runtime: str = "auto",
    device: str = "auto",
    tile_size: Optional[int] = None,
    tile_overlap: Optional[int] = None,
    target_scale: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run a verified single-frame M6 AI model (deblur, CAR, or SR) preserving native dtype & bit depth."""
    norm, _ = to_normalized_float(frame, fmt.bit_depth)
    mgr = get_inference_manager()
    out_norm, tel = mgr.infer_image(
        model_id,
        norm,
        runtime=runtime,
        device=device,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )

    native_sc = int(tel.get("native_scale", 1))
    out_sc = int(target_scale) if target_scale is not None else native_sc
    if native_sc > 1 and out_sc != native_sc and out_sc >= 1:
        in_h, in_w = frame.shape[:2]
        tgt_w = max(2, int(round(in_w * out_sc)))
        tgt_h = max(2, int(round(in_h * out_sc)))
        interp = cv2.INTER_AREA if out_sc < native_sc else cv2.INTER_CUBIC
        out_norm = np.clip(cv2.resize(out_norm, (tgt_w, tgt_h), interpolation=interp), 0.0, 1.0)
        tel["output_scale"] = out_sc
        tel["scale_adjustment_note"] = (
            f"Native model {native_sc}x inference followed by deterministic INTER_AREA resize to target {out_sc}x."
        )
    else:
        tel["output_scale"] = native_sc

    out_arr = from_normalized_float(out_norm, frame.dtype, fmt.bit_depth)
    return out_arr, tel


def run_temporal_ai_vsr(
    model_id: str,
    frames: List[np.ndarray],
    center_index: int,
    fmt: FrameFormatInfo,
    *,
    runtime: str = "pytorch",
    device: str = "cpu",
    tile_size: Optional[int] = None,
    tile_overlap: Optional[int] = None,
    target_scale: Optional[int] = None,
    scene_ids: Optional[List[int]] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """Run temporal multi-frame AI VSR (`BasicVSR++`), strictly respecting scene cuts around `center_index`."""
    warnings: List[str] = []
    if not frames:
        raise ValueError("Empty frame list supplied to temporal VSR.")

    c_idx = max(0, min(len(frames) - 1, int(center_index)))
    # Filter contiguous same-scene subsequence so propagation never crosses a scene cut
    if scene_ids is not None and len(scene_ids) == len(frames):
        ref_scene = scene_ids[c_idx]
        lo = c_idx
        while lo > 0 and scene_ids[lo - 1] == ref_scene:
            lo -= 1
        hi = c_idx
        while hi + 1 < len(frames) and scene_ids[hi + 1] == ref_scene:
            hi += 1
        seq_frames = frames[lo : hi + 1]
        rel_c = c_idx - lo
        if len(seq_frames) < len(frames):
            warnings.append(
                f"SCENE_BOUNDARY_RESET: Temporal propagation isolated to same-scene frames ({len(seq_frames)}/{len(frames)})."
            )
    else:
        seq_frames = list(frames)
        rel_c = c_idx

    if len(seq_frames) < 2:
        warnings.append(
            "TEMPORAL_SINGLE_FRAME_FALLBACK: Fewer than 2 same-scene frames supplied; duplicated anchor frame for BasicVSR++."
        )
        seq_frames = [seq_frames[0], seq_frames[0]]
        rel_c = 0

    norms = [to_normalized_float(fr, fmt.bit_depth)[0] for fr in seq_frames]
    mgr = get_inference_manager()
    out_seq, tel = mgr.infer_video_sequence(
        model_id,
        norms,
        runtime=runtime,
        device=device,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )
    out_center = out_seq[rel_c]

    native_sc = int(tel.get("native_scale", 4))
    out_sc = int(target_scale) if target_scale is not None else native_sc
    if out_sc != native_sc and out_sc >= 1:
        in_h, in_w = seq_frames[rel_c].shape[:2]
        tgt_w = max(2, int(round(in_w * out_sc)))
        tgt_h = max(2, int(round(in_h * out_sc)))
        interp = cv2.INTER_AREA if out_sc < native_sc else cv2.INTER_CUBIC
        out_center = np.clip(cv2.resize(out_center, (tgt_w, tgt_h), interpolation=interp), 0.0, 1.0)
        tel["output_scale"] = out_sc
        tel["scale_adjustment_note"] = (
            f"BasicVSR++ native {native_sc}x propagation scaled cleanly to {out_sc}x."
        )
    else:
        tel["output_scale"] = native_sc

    out_arr = from_normalized_float(out_center, frames[c_idx].dtype, fmt.bit_depth)
    tel["temporal_window_used"] = len(seq_frames)
    tel["center_seq_index"] = rel_c
    return out_arr, warnings, tel
