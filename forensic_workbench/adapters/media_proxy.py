"""Read-only media probing, SHA-256 hashing, frame extraction, and labelled viewing proxy creation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from forensic_workbench.backend.config import (
    ARTIFACTS_DIR,
    FRAMES_DIR,
    PROXIES_DIR,
    WORKSPACE_DIR,
    resolve_ffmpeg,
    resolve_ffprobe,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def artifact_url(path: Path) -> str:
    rel = path.resolve().relative_to(WORKSPACE_DIR.resolve())
    return "/api/workbench/files/" + rel.as_posix()


def url_to_workspace_path(url: str) -> Path:
    prefix = "/api/workbench/files/"
    if not url.startswith(prefix):
        raise ValueError("URL must reference a workbench workspace file")
    rel = url[len(prefix):].lstrip("/")
    resolved = (WORKSPACE_DIR / rel).resolve()
    workspace_root = WORKSPACE_DIR.resolve()
    if workspace_root not in resolved.parents or not resolved.is_file():
        raise FileNotFoundError("Workspace artifact not found or outside workspace")
    return resolved


def inspect_media_readonly(file_path: Path) -> Dict[str, Any]:
    """Read-only FFprobe + hashing metadata inspection; never alters source bytes."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {file_path}")

    stat = p.stat()
    file_sha = sha256_file(p)
    ffprobe = resolve_ffprobe()
    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    probe_error = None
    raw_probe: Dict[str, Any] = {}
    is_image = p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        raw_probe = json.loads(res.stdout or "{}")
    except Exception as exc:
        probe_error = str(exc)

    fmt = raw_probe.get("format", {})
    streams = raw_probe.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    fps_val: Optional[float] = None
    if v_stream:
        rate_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or ""
        try:
            if "/" in rate_str:
                num, den = map(float, rate_str.split("/"))
                fps_val = round(num / den, 4) if den else None
            elif rate_str:
                fps_val = round(float(rate_str), 4)
        except Exception:
            fps_val = None

    width_val = int(v_stream["width"]) if v_stream and v_stream.get("width") else None
    height_val = int(v_stream["height"]) if v_stream and v_stream.get("height") else None
    nb_frames_val = int(v_stream["nb_frames"]) if v_stream and str(v_stream.get("nb_frames", "")).isdigit() else None
    dur_val = float(fmt["duration"]) if fmt.get("duration") else None

    if is_image:
        if width_val is None or height_val is None:
            im = cv2.imread(str(p))
            if im is not None:
                height_val, width_val = int(im.shape[0]), int(im.shape[1])
        nb_frames_val = 1
        fps_val = fps_val or 25.0
        dur_val = dur_val or 0.04

    return {
        "filename": p.name,
        "source_path": str(p.resolve()),
        "size_bytes": stat.st_size,
        "sha256": file_sha,
        "import_time_utc": datetime.now(timezone.utc).isoformat(),
        "container": fmt.get("format_name") or p.suffix.lstrip(".") or "unknown",
        "duration_seconds": dur_val,
        "video_codec": (v_stream.get("codec_name") if v_stream else None) or (p.suffix.lstrip(".").lower() if is_image else None),
        "resolution": f"{width_val}x{height_val}" if width_val and height_val else None,
        "width": width_val,
        "height": height_val,
        "fps": fps_val,
        "r_frame_rate": v_stream.get("r_frame_rate") if v_stream else None,
        "avg_frame_rate": v_stream.get("avg_frame_rate") if v_stream else None,
        "nb_frames": nb_frames_val,
        "has_b_frames": int(v_stream.get("has_b_frames", 0) or 0) if v_stream else None,
        "audio_stream_count": len(a_streams),
        "streams": streams,
        "available_timestamps": "container_pts" if v_stream and fmt.get("format_name") not in {"h264", "hevc"} else "raw_or_absent",
        "probe_error": probe_error,
    }


def ensure_viewing_proxy(source_path: Path, source_sha256: str) -> Dict[str, Any]:
    """Generate a browser-compatible MP4 H.264 (yuv420p TV-range) viewing proxy inside workspace/proxies/."""
    proxy_path = PROXIES_DIR / f"{source_sha256[:16]}_viewing_proxy.mp4"
    if proxy_path.is_file() and proxy_path.stat().st_size > 0:
        return {
            "proxy_url": artifact_url(proxy_path),
            "proxy_path": str(proxy_path),
            "label": "VIEWING_PROXY_H264_NOT_ORIGINAL_EVIDENCE",
            "cached": True,
        }

    ffmpeg = resolve_ffmpeg()
    tmp_out = PROXIES_DIR / f".tmp_{uuid.uuid4().hex[:8]}.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-v", "error",
        "-i", str(source_path),
        "-an",
        "-vf", "scale=min(1280\\,trunc(iw/2)*2):-2,format=yuv420p",
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-preset", "ultrafast",
        "-crf", "23",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            tmp_out.replace(proxy_path)
            return {
                "proxy_url": artifact_url(proxy_path),
                "proxy_path": str(proxy_path),
                "label": "VIEWING_PROXY_H264_NOT_ORIGINAL_EVIDENCE",
                "cached": False,
            }
        err = res.stderr.strip() or f"ffmpeg exited {res.returncode}"
    except Exception as exc:
        err = str(exc)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    # PyAV fallback for raw/odd containers where CLI ffmpeg requires format hints
    try:
        import av
        frames: List[np.ndarray] = []
        with av.open(str(source_path), mode="r") as cont:
            if any(s.type == "video" for s in cont.streams):
                for idx, fr in enumerate(cont.decode(video=0)):
                    frames.append(fr.to_ndarray(format="bgr24"))
                    if idx >= 240:
                        break
        if frames:
            mp4_fallback = build_mp4_from_frames(frames, 25.0, f"proxy_{source_sha256[:12]}")
            if mp4_fallback and Path(mp4_fallback["path"]).is_file():
                Path(mp4_fallback["path"]).replace(proxy_path)
                return {
                    "proxy_url": artifact_url(proxy_path),
                    "proxy_path": str(proxy_path),
                    "label": "VIEWING_PROXY_H264_PYAV_FALLBACK",
                    "cached": False,
                }
    except Exception:
        pass

    return {
        "proxy_url": None,
        "proxy_path": None,
        "label": "PROXY_UNAVAILABLE",
        "error": err,
    }


def read_frames_bgr(source_path: Path, start_frame: int = 0, max_frames: Optional[int] = 24) -> Tuple[List[np.ndarray], List[float]]:
    """Decode bounded or full-video frames strictly read-only into memory using OpenCV (plus direct imread for still images)."""
    if source_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        if start_frame > 0:
            raise ValueError(f"Still image has only frame 0; requested frame {start_frame}")
        img = cv2.imread(str(source_path))
        if img is None or img.size == 0:
            raise ValueError(f"Could not decode image: {source_path.name}")
        return [img], [0.0]

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"Could not decode video with OpenCV VideoCapture: {source_path.name}")
    frames: List[np.ndarray] = []
    pts_ms: List[float] = []
    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        limit = None if (max_frames is None or max_frames <= 0) else int(max_frames)
        while limit is None or len(frames) < limit:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
            pts_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frames could be decoded starting at frame {start_frame}")
    return frames, pts_ms


def save_png_artifact(image: np.ndarray, prefix: str, subdir: Path = ARTIFACTS_DIR) -> Dict[str, Any]:
    subdir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    out = subdir / name
    ok = cv2.imwrite(str(out), image)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG artifact {out.name}")
    return {
        "filename": name,
        "path": str(out),
        "url": artifact_url(out),
        "sha256": sha256_file(out),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
    }


def extract_single_frame_png(source_path: Path, source_sha256: str, frame_index: int) -> Dict[str, Any]:
    out = FRAMES_DIR / f"{source_sha256[:16]}_f{frame_index:05d}.png"
    if not out.is_file():
        frames, pts_ms = read_frames_bgr(source_path, start_frame=frame_index, max_frames=1)
        ok = cv2.imwrite(str(out), frames[0])
        if not ok:
            raise RuntimeError("Failed writing extracted frame PNG")
        pts_val = pts_ms[0]
    else:
        pts_val = None
    return {
        "frame_index": frame_index,
        "url": artifact_url(out),
        "path": str(out),
        "sha256": sha256_file(out),
        "pts_ms": pts_val,
    }


def build_mp4_from_frames(frames: List[np.ndarray], fps: float, prefix: str) -> Optional[Dict[str, Any]]:
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    ffmpeg = resolve_ffmpeg()
    raw_avi = ARTIFACTS_DIR / f".tmp_{uuid.uuid4().hex[:8]}.avi"
    out_mp4 = ARTIFACTS_DIR / f"{prefix}_{uuid.uuid4().hex[:10]}.mp4"
    writer = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    if not writer.isOpened():
        return None
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()

    try:
        cmd = [
            ffmpeg, "-y", "-v", "error", "-i", str(raw_avi),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-movflags", "+faststart", str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if res.returncode == 0 and out_mp4.is_file():
            return {
                "filename": out_mp4.name,
                "path": str(out_mp4),
                "url": artifact_url(out_mp4),
                "sha256": sha256_file(out_mp4),
            }
    finally:
        raw_avi.unlink(missing_ok=True)
    return None


def compute_pixel_diff(image_a_url: str, image_b_url: str, amplify: float = 4.0) -> Dict[str, Any]:
    path_a = url_to_workspace_path(image_a_url)
    path_b = url_to_workspace_path(image_b_url)
    img_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
    img_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR)
    if img_a is None or img_b is None:
        raise ValueError("Could not decode workspace images for pixel comparison")
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)

    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16)).astype(np.uint8)
    max_diff = int(np.max(diff))
    mean_diff = float(np.mean(diff))
    nonzero_frac = float(np.mean(np.any(diff > 0, axis=2)))
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    amplified = np.clip(gray_diff.astype(np.float32) * amplify, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)
    saved = save_png_artifact(heatmap, "pixel_diff")
    return {
        **saved,
        "max_abs_diff": max_diff,
        "mean_abs_diff": round(mean_diff, 4),
        "changed_pixel_fraction": round(nonzero_frac, 4),
        "amplify": amplify,
    }


def generate_synthetic_workbench_clip(scenario: str, num_frames: int, fps: float) -> Path:
    """Create a labelled synthetic CCTV test clip strictly inside workspace/synthetic/."""
    syn_dir = WORKSPACE_DIR / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = syn_dir / f"SYNTHETIC_{scenario}_{uuid.uuid4().hex[:8]}.mp4"
    tmp_avi = syn_dir / f".tmp_{uuid.uuid4().hex[:8]}.avi"
    w, h = 320, 240
    rng = np.random.default_rng(20261125)
    base = np.full((h, w, 3), 24, dtype=np.uint8)
    # Textured forensic test pattern (grid, license-plate block, corner fiducials)
    for x in range(0, w, 32):
        cv2.line(base, (x, 0), (x, h - 1), (60, 75, 90), 1)
    for y in range(0, h, 32):
        cv2.line(base, (0, y), (w - 1, y), (60, 75, 90), 1)
    cv2.rectangle(base, (90, 95), (230, 145), (210, 220, 230), 2)
    cv2.putText(base, "PS09-SYNTH", (102, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 2)
    cv2.circle(base, (44, 44), 14, (80, 180, 220), -1)
    cv2.rectangle(base, (250, 175), (295, 215), (170, 120, 90), -1)
    noise = rng.integers(-6, 7, size=base.shape, dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    writer = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h))
    try:
        for i in range(num_frames):
            frame = base.copy()
            if scenario == "shake_grid":
                dx = float(4.5 * np.sin(i * 0.7))
                dy = float(3.2 * np.cos(i * 0.5))
                ang = float(1.1 * np.sin(i * 0.4))
                mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
                mat[0, 2] += dx
                mat[1, 2] += dy
                frame = cv2.warpAffine(frame, mat, (w, h), borderMode=cv2.BORDER_REFLECT)
                cv2.putText(frame, f"F:{i:03d} 14:30:{i//25:02d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            elif scenario == "interlaced_sweep":
                # Distinct odd/even row shift to illustrate combing separation in P7
                frame_even = frame.copy()
                shift_x = int(5 * np.sin(i * 0.8))
                M = np.float32([[1, 0, shift_x], [0, 1, 0]])
                frame_odd = cv2.warpAffine(frame, M, (w, h))
                frame = frame_even.copy()
                frame[1::2] = frame_odd[1::2]
                cv2.putText(frame, f"COMB F:{i:03d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            else:
                cv2.putText(frame, f"STATIC F:{i:03d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            writer.write(frame)
    finally:
        writer.release()

    ffmpeg = resolve_ffmpeg()
    res = subprocess.run(
        [
            ffmpeg, "-y", "-v", "error", "-i", str(tmp_avi),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
        ],
        capture_output=True, text=True, timeout=30,
    )
    tmp_avi.unlink(missing_ok=True)
    if res.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"Failed generating synthetic clip: {res.stderr}")
    return out_mp4
