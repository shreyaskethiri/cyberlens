"""PyAV H.264 / H.265 Video Probing, B-frame Display Ordering, Native Depth Decode & Playback Derivative Writer for M9."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple
import av
import numpy as np

from m9_standalone.core.validation import compute_file_sha256, ensure_bgr_uint8


@dataclass
class VideoMetadata:
    filename: str
    sha256: str
    file_size_bytes: int
    container: str
    codec: str
    pix_fmt: str
    bit_depth: int
    color_space: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool
    is_vfr_candidate: bool
    time_base_num: int
    time_base_den: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _pts_to_us(pts: Optional[int], tb: Fraction) -> Optional[int]:
    if pts is None:
        return None
    return int(round(float(pts * tb) * 1_000_000))


def probe_video(path: Path) -> VideoMetadata:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")
    sha = compute_file_sha256(p)
    sz = p.stat().st_size
    with av.open(str(p), mode="r") as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        if not vstreams:
            raise ValueError(f"No video stream in {p}")
        vs = vstreams[0]
        astreams = [s for s in container.streams if s.type == "audio"]
        tb = vs.time_base or Fraction(1, 1000)
        rate = float(vs.average_rate or vs.base_rate or 25.0)
        pf = str(vs.pix_fmt or "yuv420p")
        bdepth = 16 if ("16" in pf) else (12 if "12" in pf else (10 if "10" in pf else 8))
        cspace = "GRAY" if pf.startswith("gray") else "BGR"
        count = 0
        pts_list = []
        for fr in container.decode(video=0):
            count += 1
            pu = _pts_to_us(fr.pts, tb)
            if pu is not None:
                pts_list.append(pu)
        diffs = np.diff(pts_list) if len(pts_list) >= 3 else np.array([])
        is_vfr = bool(len(diffs) >= 2 and np.std(diffs) > max(1500.0, 0.08 * np.mean(diffs)))
        dur = ((pts_list[-1] - pts_list[0]) / 1e6 + 1.0 / max(1.0, rate)) if len(pts_list) >= 2 else (count / max(1.0, rate))
        return VideoMetadata(
            filename=p.name,
            sha256=sha,
            file_size_bytes=sz,
            container=p.suffix.lstrip(".").lower() or "mp4",
            codec=str(vs.codec_context.name),
            pix_fmt=pf,
            bit_depth=bdepth,
            color_space=cspace,
            width=int(vs.width),
            height=int(vs.height),
            fps=round(rate, 4),
            frame_count=count,
            duration_sec=round(dur, 4),
            has_audio=len(astreams) > 0,
            is_vfr_candidate=is_vfr,
            time_base_num=int(tb.numerator),
            time_base_den=int(tb.denominator),
        )


def _av_to_native(fr: av.VideoFrame, meta: VideoMetadata) -> np.ndarray:
    if meta.bit_depth > 8:
        return fr.to_ndarray(format="gray16le" if meta.color_space == "GRAY" else "bgr48le")
    return fr.to_ndarray(format="gray" if meta.color_space == "GRAY" else "bgr24")


def iter_decoded_frames(path: Path, meta: VideoMetadata, start_frame: int = 0, end_frame: Optional[int] = None) -> Iterator[Tuple[int, Optional[int], np.ndarray]]:
    tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))
    with av.open(str(path), mode="r") as container:
        for idx, fr in enumerate(container.decode(video=0)):
            if idx < start_frame:
                continue
            if end_frame is not None and idx > end_frame:
                break
            yield idx, _pts_to_us(fr.pts, tb), _av_to_native(fr, meta)


def decode_single_frame(path: Path, frame_index: int, meta: Optional[VideoMetadata] = None) -> Tuple[np.ndarray, Optional[int], VideoMetadata]:
    m = meta or probe_video(path)
    idx_c = max(0, min(max(0, m.frame_count - 1), int(frame_index)))
    for i, pu, arr in iter_decoded_frames(path, m, start_frame=idx_c, end_frame=idx_c):
        if i == idx_c:
            return arr, pu, m
    raise IndexError(f"Frame {frame_index} unreadable in {path}")


class AnnotatedVideoWriter:
    def __init__(self, out_path: Path, *, format_kind: str = "h264_mp4", width: int, height: int, fps: float = 25.0) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.format_kind = format_kind
        if format_kind not in {"h264_mp4", "h265_mp4", "ffv1_mkv"}:
            raise ValueError(f"Unsupported export format: {format_kind}")
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps if fps > 0 else 25.0)
        self.frames_written = 0
        self._closed = False

        if format_kind == "h265_mp4":
            self._container = av.open(str(self.out_path), mode="w", format="mp4")
            self._stream = self._container.add_stream("libx265", rate=Fraction(self.fps).limit_denominator(1000))
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "18", "preset": "fast", "x265-params": "log-level=error"}
        elif format_kind == "ffv1_mkv":
            self._container = av.open(str(self.out_path), mode="w", format="matroska")
            self._stream = self._container.add_stream("ffv1", rate=Fraction(self.fps).limit_denominator(1000))
            self._stream.pix_fmt = "bgr0"
        else:
            self._container = av.open(str(self.out_path), mode="w", format="mp4")
            self._stream = self._container.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1000))
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "18", "preset": "fast"}

        self._stream.width = self.width - (self.width % 2) if "26" in format_kind else self.width
        self._stream.height = self.height - (self.height % 2) if "26" in format_kind else self.height
        self._stream.time_base = Fraction(1, 1_000_000)
        self._stream.codec_context.time_base = self._stream.time_base

    def write_frame(self, bgr: np.ndarray, pts_us: Optional[int] = None) -> None:
        tw, th = self._stream.width, self._stream.height
        arr = bgr[:th, :tw]
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="bgr24")
        step_us = max(1, int(round(1_000_000.0 / self.fps)))
        cand_pts = pts_us if (pts_us is not None and pts_us >= 0) else int(self.frames_written * step_us)
        last_pts = getattr(self, "_last_pts_us", -1)
        if cand_pts <= last_pts:
            cand_pts = last_pts + step_us
        self._last_pts_us = cand_pts
        vf.pts = cand_pts
        vf.time_base = Fraction(1, 1_000_000)
        for pkt in self._stream.encode(vf):
            self._container.mux(pkt)
        self.frames_written += 1

    def close(self) -> Dict[str, Any]:
        if not self._closed:
            try:
                if self.frames_written > 0:
                    for pkt in self._stream.encode():
                        self._container.mux(pkt)
            finally:
                try:
                    self._container.close()
                finally:
                    self._closed = True
        with av.open(str(self.out_path)) as output:
            decoded_frames = sum(1 for _ in output.decode(video=0))
        if decoded_frames != self.frames_written:
            raise IOError(f"Encoded video frame count mismatch: expected {self.frames_written}, decoded {decoded_frames}")
        return {
            "path": str(self.out_path),
            "format_kind": self.format_kind,
            "frames_written": self.frames_written,
            "size_bytes": self.out_path.stat().st_size if self.out_path.is_file() else 0,
            "sha256": compute_file_sha256(self.out_path) if self.out_path.is_file() else "",
        }


def ensure_browser_h264_proxy(src_path: Path, proxy_dir: Path, meta: VideoMetadata) -> Tuple[Path, bool]:
    if meta.codec == "h264" and meta.bit_depth == 8 and meta.container in ("mp4", "mov"):
        return src_path, False
    proxy_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = proxy_dir / f"{meta.sha256[:16]}_m9_browser_h264.mp4"
    if proxy_path.is_file() and proxy_path.stat().st_size > 0:
        return proxy_path, True
    wr = AnnotatedVideoWriter(proxy_path, format_kind="h264_mp4", width=meta.width, height=meta.height, fps=meta.fps)
    for _, pu, arr in iter_decoded_frames(src_path, meta):
        bgr8, _ = ensure_bgr_uint8(arr, bit_depth=meta.bit_depth)
        wr.write_frame(bgr8, pts_us=pu)
    wr.close()
    return proxy_path, True
