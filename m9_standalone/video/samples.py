"""Sample CCTV Facial Clip Generator for Standalone M9 Demos & UI Testing (Zero External Downloads)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import av
from fractions import Fraction
import cv2
import numpy as np


def _draw_synthetic_face(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    face_r: float = 52.0,
    *,
    yaw_offset: float = 0.0,
    eye_blink: bool = False,
    occlude_mouth: bool = False,
    skin_bgr=(146, 174, 212),
    seed_var: int = 0,
) -> None:
    """Draw a deterministic photographic-like multi-tone synthetic human face (high contrast features for YuNet/SCRFD)."""
    icx, icy = int(round(cx)), int(round(cy))
    rx = max(12, int(round(face_r * 0.78)))
    ry = max(16, int(round(face_r)))

    # Neck & shoulders context (helps full-person/head detectors)
    cv2.rectangle(canvas, (icx - rx // 2, icy + ry - 8), (icx + rx // 2, icy + ry + int(face_r * 0.7)), (skin_bgr[0] - 18, skin_bgr[1] - 18, skin_bgr[2] - 18), -1)
    cv2.ellipse(canvas, (icx, icy + ry + int(face_r * 0.9)), (int(face_r * 1.4), int(face_r * 0.65)), 0, 180, 360, (55, 62, 72), -1)

    # Head base + soft cheek shading
    cv2.ellipse(canvas, (icx, icy), (rx, ry), 0, 0, 360, skin_bgr, -1)
    cv2.ellipse(canvas, (icx, icy - int(face_r * 0.58)), (rx + 2, int(face_r * 0.55)), 0, 180, 360, (36, 32, 30), -1)
    cv2.ellipse(canvas, (icx - rx // 4 + int(yaw_offset * 8), icy + ry // 6), (rx // 2, ry // 2), 0, 0, 360, (skin_bgr[0] + 10, skin_bgr[1] + 10, skin_bgr[2] + 12), -1)

    # Forehead subtle texture lines
    for dy in (-0.36, -0.28):
        y_line = icy + int(face_r * dy)
        cv2.line(canvas, (icx - int(rx * 0.45), y_line), (icx + int(rx * 0.45), y_line), (skin_bgr[0] - 12, skin_bgr[1] - 12, skin_bgr[2] - 12), 1, cv2.LINE_AA)

    # Eyes & brows
    eye_dx = int(round(face_r * 0.34))
    eye_y = icy - int(round(face_r * 0.14))
    ex_r = icx - eye_dx + int(yaw_offset * 12)
    ex_l = icx + eye_dx + int(yaw_offset * 12)
    cv2.line(canvas, (ex_r - int(face_r * 0.16), eye_y - int(face_r * 0.15)), (ex_r + int(face_r * 0.14), eye_y - int(face_r * 0.18)), (28, 26, 26), max(2, int(face_r * 0.06)), cv2.LINE_AA)
    cv2.line(canvas, (ex_l - int(face_r * 0.14), eye_y - int(face_r * 0.18)), (ex_l + int(face_r * 0.16), eye_y - int(face_r * 0.15)), (28, 26, 26), max(2, int(face_r * 0.06)), cv2.LINE_AA)

    if eye_blink:
        cv2.line(canvas, (ex_r - int(face_r * 0.13), eye_y), (ex_r + int(face_r * 0.13), eye_y), (25, 22, 22), max(2, int(face_r * 0.05)))
        cv2.line(canvas, (ex_l - int(face_r * 0.13), eye_y), (ex_l + int(face_r * 0.13), eye_y), (25, 22, 22), max(2, int(face_r * 0.05)))
    else:
        ew = max(4, int(face_r * 0.16))
        eh = max(2, int(face_r * 0.08))
        ir = max(2, int(face_r * 0.065))
        for ex in (ex_r, ex_l):
            cv2.ellipse(canvas, (ex, eye_y), (ew, eh), 0, 0, 360, (238, 238, 240), -1)
            cv2.circle(canvas, (ex, eye_y), ir, (46, 36, 30), -1)
            cv2.circle(canvas, (ex, eye_y), max(1, ir // 2), (14, 12, 12), -1)
            cv2.circle(canvas, (ex + 1, eye_y - 1), max(1, ir // 3), (250, 250, 252), -1)

    # Nose bridge & nostrils
    nx = icx + int(yaw_offset * 16)
    ny = icy + int(round(face_r * 0.18))
    cv2.line(canvas, (nx, eye_y + int(face_r * 0.04)), (nx, ny), (skin_bgr[0] - 28, skin_bgr[1] - 28, skin_bgr[2] - 26), max(2, int(face_r * 0.05)), cv2.LINE_AA)
    cv2.ellipse(canvas, (nx, ny + 2), (max(3, int(face_r * 0.14)), max(2, int(face_r * 0.06))), 0, 0, 180, (skin_bgr[0] - 42, skin_bgr[1] - 44, skin_bgr[2] - 40), max(1, int(face_r * 0.04)))

    # Mouth or scarf occlusion
    my = icy + int(round(face_r * 0.50))
    if occlude_mouth:
        cv2.rectangle(canvas, (icx - rx, ny + int(face_r * 0.08)), (icx + rx, icy + ry + 6), (48, 56, 68), -1)
    else:
        mw = max(6, int(face_r * 0.30))
        cv2.ellipse(canvas, (nx, my), (mw, max(2, int(face_r * 0.08))), 0, 0, 180, (92, 92, 148), max(2, int(face_r * 0.05)))
        cv2.line(canvas, (nx - mw, my), (nx + mw, my), (58, 52, 82), max(1, int(face_r * 0.03)))

    # Fine deterministic skin/whisker/hair detail for frequency metrics
    rng = np.random.default_rng(100 + seed_var)
    noise_patch = rng.normal(0.0, 2.5, canvas.shape).astype(np.float32)
    np.clip(canvas.astype(np.float32) + noise_patch, 0, 255, out=noise_patch)
    canvas[:] = noise_patch.astype(np.uint8)


def _write_h264_clip(path: Path, frames_bgr: List[np.ndarray], fps: float = 12.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        stream.width = w - (w % 2)
        stream.height = h - (h % 2)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "ultrafast"}
        stream.time_base = Fraction(1, 1000)
        for idx, fr in enumerate(frames_bgr):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[: stream.height, : stream.width]), format="bgr24")
            vf.pts = int(round(idx * (1000.0 / fps)))
            vf.time_base = Fraction(1, 1000)
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def ensure_sample_videos(samples_dir: Path) -> List[Dict[str, str]]:
    """Create 4 deterministic realistic test CCTV face clips on disk cleanly (if absent)."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    catalog = [
        ("cctv_face_normal", "Clear Frontal Corridor Subject (12f H.264)", "Balanced indoor camera framing with slight pose drift and blink outlier frame."),
        ("cctv_dark_motion", "Low-Light + Motion Blur Entrance (12f H.264)", "Underexposed corridor + horizontal camera/subject motion blur + sensor noise."),
        ("cctv_ir_monochrome", "Night IR Monochrome Corridor (10f H.264)", "Pure monochrome IR illumination testing zero false chroma hallucination."),
        ("cctv_tiny_unrecoverable", "Distant Unrecoverable Subject (8f H.264)", "Tiny blurred <20px face testing honest INSUFFICIENT_SOURCE_DETAIL disclosure."),
    ]
    out_meta = []
    for sid, title, desc in catalog:
        dest = samples_dir / f"{sid}.mp4"
        if not dest.is_file() or dest.stat().st_size < 1000:
            frames: List[np.ndarray] = []
            if sid == "cctv_face_normal":
                for i in range(12):
                    bg = np.full((360, 640, 3), (48, 52, 56), dtype=np.uint8)
                    cv2.rectangle(bg, (30, 20), (610, 340), (62, 66, 72), 2)
                    _draw_synthetic_face(bg, 320 + i * 2.5, 175 + np.sin(i * 0.5) * 3.0, 56.0, yaw_offset=(0.35 if i == 5 else 0.02 * (i % 3)), eye_blink=(i == 8), seed_var=i)
                    frames.append(bg)
            elif sid == "cctv_dark_motion":
                kern = np.zeros((1, 11), dtype=np.float32)
                kern[0, :] = 1.0 / 11.0
                for i in range(12):
                    bg = np.full((360, 640, 3), (18, 20, 24), dtype=np.uint8)
                    _draw_synthetic_face(bg, 305 + i * 3.0, 178, 52.0, skin_bgr=(120, 145, 185), seed_var=i)
                    dark = np.clip(bg.astype(np.float32) * 0.48, 0, 255).astype(np.uint8)
                    blurred = cv2.filter2D(dark, -1, kern)
                    frames.append(blurred)
            elif sid == "cctv_ir_monochrome":
                for i in range(10):
                    bg = np.full((360, 640, 3), (38, 38, 38), dtype=np.uint8)
                    _draw_synthetic_face(bg, 320 + i * 2.0, 176, 54.0, skin_bgr=(158, 158, 158), seed_var=i)
                    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
                    frames.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
            else:
                for i in range(8):
                    bg = np.full((360, 640, 3), (42, 46, 50), dtype=np.uint8)
                    _draw_synthetic_face(bg, 320 + i, 170, 14.0, seed_var=i)
                    bg = cv2.GaussianBlur(bg, (5, 5), 1.6)
                    frames.append(bg)
            _write_h264_clip(dest, frames, fps=12.0)
        out_meta.append({"sample_id": sid, "title": title, "description": desc, "path": str(dest)})
    return out_meta
