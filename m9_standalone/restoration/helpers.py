"""Shared Image Encoding, Contact Sheet Generation & Temporal Scene-Cut EMA Smoothing Helpers."""

from __future__ import annotations

import base64
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def encode_bgr_to_png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Failed to encode PNG crop")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_labeled_tile(img_bgr: np.ndarray, title: str, badge_color_bgr: Tuple[int, int, int], size: int = 256) -> np.ndarray:
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((size + 32, size, 3), dtype=np.uint8)
    canvas[:] = (24, 27, 31)
    canvas[32 : 32 + size, :] = resized
    cv2.rectangle(canvas, (0, 0), (size, 32), (32, 36, 41), -1)
    cv2.rectangle(canvas, (0, 30), (size, 32), badge_color_bgr, -1)
    cv2.putText(canvas, title[:34], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (232, 234, 237), 1, cv2.LINE_AA)
    return canvas


def build_comparison_contact_sheet(variants: Dict[str, Tuple[np.ndarray, str, str]], tile_size: int = 256) -> np.ndarray:
    """Create a labelled comparison strip across Original, Conservative, Multi-Frame, Neural, GFPGAN, CodeFormer."""
    color_map = {
        "original_observation": (173, 146, 120),       # Slate cyan-blue (#7892AD BGR)
        "conventional_derivative": (129, 151, 115),    # Muted sage (#739781 BGR)
        "multiframe_reconstruction": (175, 165, 130),
        "ai_assisted_lead_derivative": (106, 163, 197),  # Amber gold (#C5A36A BGR)
    }
    tiles = []
    for key, (img, label, oclass) in variants.items():
        if img is None or img.size == 0:
            continue
        tiles.append(render_labeled_tile(img, label, color_map.get(oclass.lower(), (156, 163, 175)), size=tile_size))
    if not tiles:
        return np.zeros((tile_size + 32, tile_size, 3), dtype=np.uint8)
    gap = np.full((tiles[0].shape[0], 4, 3), (17, 19, 21), dtype=np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, gap, t])
    return row


def detect_scene_cut_mad(prev_frame_bgr: Optional[np.ndarray], cur_frame_bgr: np.ndarray, threshold: float = 0.24) -> bool:
    if prev_frame_bgr is None:
        return True
    p = cv2.resize(cv2.cvtColor(prev_frame_bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) / 255.0
    c = cv2.resize(cv2.cvtColor(cur_frame_bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) / 255.0
    return float(np.mean(np.abs(p - c))) >= threshold


def temporal_ema_blend(
    prev_crop_bgr: Optional[np.ndarray],
    cur_crop_bgr: np.ndarray,
    *,
    alpha: float = 0.35,
    is_scene_cut: bool = False,
) -> np.ndarray:
    """Scene-cut-safe EMA temporal stabilization (resets cleanly on scene changes or large displacement)."""
    if prev_crop_bgr is None or is_scene_cut:
        return cur_crop_bgr.copy()
    if prev_crop_bgr.shape != cur_crop_bgr.shape:
        return cur_crop_bgr.copy()
    pf = prev_crop_bgr.astype(np.float32) / 255.0
    cf = cur_crop_bgr.astype(np.float32) / 255.0
    # Guard against occlusion/pose jump (don't ghost incompatible faces!)
    if float(np.mean(np.abs(pf - cf))) > 0.16:
        return cur_crop_bgr.copy()
    blended = np.clip((1.0 - alpha) * cf + alpha * pf, 0.0, 1.0)
    return np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)
