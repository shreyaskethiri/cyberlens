"""PyAV streaming MP4 (H.264/H.265) & FFV1 MKV decode/encode with PTS, bit-depth & scaled-SR resolution support."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
import av
import numpy as np

from m6_standalone.core.types import FrameFormatInfo
from m6_standalone.provenance.manifest import compute_file_sha256


@dataclass
class VideoMetadata:
    path: str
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
    first_pts_us: Optional[int]
    last_pts_us: Optional[int]

    def to_format_info(self) -> FrameFormatInfo:
        return FrameFormatInfo(
            bit_depth=self.bit_depth,
            color_space=self.color_space,  # type: ignore[arg-type]
            channels=1 if self.color_space == "GRAY" else 3,
            width=self.width,
            height=self.height,
            dtype="uint16" if self.bit_depth > 8 else "uint8",
            pixel_format=self.pix_fmt,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _infer_bit_depth_from_pix_fmt(pix_fmt: Optional[str]) -> Tuple[int, str]:
    pf = (pix_fmt or "yuv420p").lower()
    if "gray" in pf:
        if "16" in pf:
            return 16, "GRAY"
        if "12" in pf:
            return 12, "GRAY"
        if "10" in pf:
            return 10, "GRAY"
        return 8, "GRAY"
    if "16" in pf or "p16" in pf:
        return 16, "BGR"
    if "12" in pf or "p12" in pf:
        return 12, "BGR"
    if "10" in pf or "p10" in pf or "p010" in pf:
        return 10, "BGR"
    return 8, "BGR"


def _pts_to_us(pts: Optional[int], time_base: Fraction) -> Optional[int]:
    if pts is None:
        return None
    return int(round(float(pts * time_base) * 1_000_000.0))


def probe_video(path: Path) -> VideoMetadata:
    """Probe MP4/MKV/AVI stream headers accurately without buffering frames in RAM."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    sha = compute_file_sha256(p)
    sz = p.stat().st_size

    with av.open(str(p), mode="r") as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        if not vstreams:
            raise ValueError(f"No video stream found in container: {p}")
        vs = vstreams[0]
        astreams = [s for s in container.streams if s.type == "audio"]

        codec = vs.codec_context.name or "unknown"
        pix_fmt = vs.codec_context.pix_fmt or "yuv420p"
        bit_depth, color_space = _infer_bit_depth_from_pix_fmt(pix_fmt)
        width = int(vs.codec_context.width)
        height = int(vs.codec_context.height)
        tb = vs.time_base or Fraction(1, 1000000)

        avg_rate = vs.average_rate or vs.guessed_rate
        fps = float(avg_rate) if avg_rate and float(avg_rate) > 0 else 25.0

        count = 0
        dts_deltas: List[int] = []
        last_dts: Optional[int] = None
        first_pts_us: Optional[int] = None
        last_pts_us: Optional[int] = None
        for pkt in container.demux(vs):
            if pkt.dts is None and pkt.pts is None:
                continue
            count += 1
            pts_val = pkt.pts if pkt.pts is not None else pkt.dts
            pts_u = _pts_to_us(pts_val, tb)
            if first_pts_us is None and pts_u is not None:
                first_pts_us = pts_u
            if pts_u is not None:
                last_pts_us = pts_u
            d = pkt.dts if pkt.dts is not None else pkt.pts
            if d is not None:
                if last_dts is not None:
                    dts_deltas.append(d - last_dts)
                last_dts = d

        if count == 0 and vs.frames:
            count = int(vs.frames)

        is_vfr = False
        if len(dts_deltas) > 3:
            nonzero = [abs(x) for x in dts_deltas if x > 0]
            if nonzero and (max(nonzero) - min(nonzero)) > max(1, min(nonzero) * 0.15):
                is_vfr = True

        if vs.duration is not None and vs.time_base is not None:
            duration_sec = float(vs.duration * vs.time_base)
        elif container.duration is not None:
            duration_sec = float(container.duration) / 1_000_000.0
        elif first_pts_us is not None and last_pts_us is not None and last_pts_us > first_pts_us:
            duration_sec = (last_pts_us - first_pts_us) / 1_000_000.0 + (1.0 / max(fps, 1.0))
        else:
            duration_sec = count / max(fps, 1.0)

        return VideoMetadata(
            path=str(p),
            sha256=sha,
            file_size_bytes=sz,
            container=container.format.name,
            codec=codec,
            pix_fmt=pix_fmt,
            bit_depth=bit_depth,
            color_space=color_space,
            width=width,
            height=height,
            fps=round(fps, 4),
            frame_count=count,
            duration_sec=round(duration_sec, 4),
            has_audio=len(astreams) > 0,
            is_vfr_candidate=is_vfr,
            time_base_num=int(tb.numerator),
            time_base_den=int(tb.denominator),
            first_pts_us=first_pts_us,
            last_pts_us=last_pts_us,
        )


def _av_frame_to_numpy(frame: av.VideoFrame, bit_depth: int, color_space: str) -> np.ndarray:
    """Convert decoded PyAV frame cleanly into BGR24 (uint8) or native-scaled uint16 BGR."""
    if color_space == "GRAY" and bit_depth <= 8:
        return frame.to_ndarray(format="gray").copy()
    if bit_depth <= 8:
        return frame.to_ndarray(format="bgr24").copy()
    bgr48 = frame.to_ndarray(format="bgr48le").copy()
    if bit_depth == 10:
        return np.clip(np.right_shift(bgr48, 6), 0, 1023).astype(np.uint16)
    if bit_depth == 12:
        return np.clip(np.right_shift(bgr48, 4), 0, 4095).astype(np.uint16)
    return bgr48.astype(np.uint16)


def _numpy_to_av_frame(arr: np.ndarray, bit_depth: int, target_pix_fmt: str) -> av.VideoFrame:
    """Convert numpy array cleanly to PyAV VideoFrame matching target bit depth & pixel format."""
    arr_bgr = np.stack([arr, arr, arr], axis=-1) if arr.ndim == 2 else arr
    if arr_bgr.dtype == np.uint8:
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr_bgr), format="bgr24")
        return vf.reformat(format=target_pix_fmt)

    if bit_depth == 10:
        u16 = np.clip(arr_bgr, 0, 1023).astype(np.uint16)
        bgr48 = np.left_shift(u16, 6)
    elif bit_depth == 12:
        u16 = np.clip(arr_bgr, 0, 4095).astype(np.uint16)
        bgr48 = np.left_shift(u16, 4)
    else:
        bgr48 = np.clip(arr_bgr, 0, 65535).astype(np.uint16)
    vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr48), format="bgr48le")
    return vf.reformat(format=target_pix_fmt)


def iter_video_frames(
    path: Path,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    meta: Optional[VideoMetadata] = None,
) -> Iterator[Tuple[int, Optional[int], np.ndarray]]:
    """Bounded-memory generator yielding `(frame_index, pts_us, bgr_array)` strictly in display order."""
    m = meta or probe_video(path)
    with av.open(str(path), mode="r") as container:
        vs = [s for s in container.streams if s.type == "video"][0]
        tb = vs.time_base or Fraction(1, 1000000)
        idx = 0
        for frame in container.decode(vs):
            if idx < start_frame:
                idx += 1
                continue
            if end_frame is not None and idx > end_frame:
                break
            pts_us = _pts_to_us(frame.pts, tb)
            arr = _av_frame_to_numpy(frame, m.bit_depth, m.color_space)
            yield idx, pts_us, arr
            idx += 1


def decode_single_frame(path: Path, frame_index: int, meta: Optional[VideoMetadata] = None) -> Tuple[np.ndarray, FrameFormatInfo, Optional[int]]:
    """Decode single target frame cleanly without retaining prior frames in RAM."""
    m = meta or probe_video(path)
    target = max(0, int(frame_index))
    if m.frame_count > 0:
        target = min(target, m.frame_count - 1)
    for _, pts_us, arr in iter_video_frames(path, start_frame=target, end_frame=target, meta=m):
        return arr, m.to_format_info(), pts_us
    raise IndexError(f"Could not decode frame {frame_index} from {path}")


def decode_frame_window(
    path: Path,
    center_index: int,
    radius: int = 4,
    meta: Optional[VideoMetadata] = None,
) -> Tuple[List[int], List[Optional[int]], List[np.ndarray], int, FrameFormatInfo]:
    """Decode bounded frame window `[center - radius, center + radius]` cleanly without buffering whole clip."""
    m = meta or probe_video(path)
    c = max(0, min(max(0, m.frame_count - 1), int(center_index)))
    s = max(0, c - radius)
    e = min(max(0, m.frame_count - 1), c + radius) if m.frame_count > 0 else c + radius
    indices: List[int] = []
    pts_list: List[Optional[int]] = []
    frames: List[np.ndarray] = []
    rel_center = 0
    for idx, pts_us, arr in iter_video_frames(path, start_frame=s, end_frame=e, meta=m):
        if idx == c:
            rel_center = len(frames)
        indices.append(idx)
        pts_list.append(pts_us)
        frames.append(arr)
    if not frames:
        raise IndexError(f"Empty frame window decoded around frame {center_index} in {path}")
    return indices, pts_list, frames, rel_center, m.to_format_info()


def sample_video_frames(
    path: Path,
    *,
    max_samples: int = 12,
    meta: Optional[VideoMetadata] = None,
) -> Tuple[List[int], List[np.ndarray], VideoMetadata]:
    """Decode evenly spaced representative frames across the clip using bounded single-pass streaming."""
    m = meta or probe_video(path)
    total = max(1, m.frame_count)
    n = min(max(1, max_samples), total)
    target_set = set(range(total)) if n == total else set(int(round(x)) for x in np.linspace(0, total - 1, n))

    indices: List[int] = []
    frames: List[np.ndarray] = []
    max_idx = max(target_set)
    for idx, _, arr in iter_video_frames(path, start_frame=0, end_frame=max_idx, meta=m):
        if idx in target_set:
            indices.append(idx)
            frames.append(arr)
    return indices, frames, m


class StreamingVideoWriter:
    """Streaming PyAV encoder supporting H.264 MP4, H.265 MP4 (8/10-bit), and lossless FFV1 MKV at exact M6 output resolution."""

    def __init__(
        self,
        output_path: Path,
        *,
        format_kind: str,
        width: int,
        height: int,
        fps: float,
        bit_depth: int = 8,
        time_base: Fraction = Fraction(1, 1000000),
        crf: Optional[int] = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.format_kind = format_kind.lower()
        self.bit_depth = bit_depth
        self.time_base = time_base

        self.out_width = width - (width % 2) if self.format_kind != "ffv1_mkv" else width
        self.out_height = height - (height % 2) if self.format_kind != "ffv1_mkv" else height
        if self.out_width < 2 or self.out_height < 2:
            raise ValueError(f"Output video dimensions too small: {self.out_width}x{self.out_height}")

        rate = Fraction(fps).limit_denominator(10000) if fps > 0 else Fraction(25, 1)
        container_opts: Dict[str, str] = {"movflags": "faststart"} if self.format_kind in ("h264_mp4", "h265_mp4") else {}
        self.container = av.open(str(self.output_path), mode="w", options=container_opts)

        if self.format_kind == "h264_mp4":
            codec_name = "libx264"
            self.target_pix_fmt = "yuv420p"
            opts = {"crf": str(crf if crf is not None else 16), "preset": "medium"}
        elif self.format_kind == "h265_mp4":
            codec_name = "libx265"
            self.target_pix_fmt = "yuv420p10le" if bit_depth > 8 else "yuv420p"
            opts = {
                "crf": str(crf if crf is not None else 18),
                "preset": "medium",
                "x265-params": "pools=none:frame-threads=1:log-level=error",
            }
        elif self.format_kind == "ffv1_mkv":
            codec_name = "ffv1"
            self.target_pix_fmt = "gbrp16le" if bit_depth > 8 else "bgr0"
            opts = {"level": "3"}
        else:
            raise ValueError(f"Unsupported export format '{format_kind}'. Use h264_mp4, h265_mp4, or ffv1_mkv.")

        self.stream = self.container.add_stream(codec_name, rate=rate, options=opts)
        self.stream.width = self.out_width
        self.stream.height = self.out_height
        self.stream.pix_fmt = self.target_pix_fmt
        self.stream.time_base = time_base
        self.stream.codec_context.time_base = time_base

        self._frame_idx = 0
        self._base_pts_us: Optional[int] = None
        self._default_step_us = int(round(1_000_000.0 / max(float(rate), 1.0)))

    def write_frame(self, arr: np.ndarray, pts_us: Optional[int] = None) -> None:
        if arr.shape[1] != self.out_width or arr.shape[0] != self.out_height:
            arr = arr[: self.out_height, : self.out_width]
        # Downshift gracefully for 8-bit H.264 viewing proxy derivative if input array is uint16
        arr_write = arr
        bd_write = self.bit_depth
        if self.format_kind == "h264_mp4" and arr.dtype == np.uint16:
            shift = max(0, self.bit_depth - 8)
            arr_write = np.clip(np.right_shift(arr, shift), 0, 255).astype(np.uint8)
            bd_write = 8
        vf = _numpy_to_av_frame(arr_write, bd_write, self.target_pix_fmt)
        if pts_us is not None:
            if self._base_pts_us is None:
                self._base_pts_us = pts_us
            rel_us = max(self._frame_idx, pts_us - self._base_pts_us)
        else:
            rel_us = self._frame_idx * self._default_step_us
        vf.pts = int(round((rel_us / 1_000_000.0) / float(self.time_base)))
        vf.time_base = self.time_base
        for pkt in self.stream.encode(vf):
            self.container.mux(pkt)
        self._frame_idx += 1

    def close(self) -> Dict[str, Any]:
        for pkt in self.stream.encode():
            self.container.mux(pkt)
        self.container.close()
        with av.open(str(self.output_path)) as output:
            decoded_frames = sum(1 for _ in output.decode(video=0))
        if decoded_frames != self._frame_idx:
            raise IOError(f"Encoded video frame count mismatch: expected {self._frame_idx}, decoded {decoded_frames}")
        return {
            "path": str(self.output_path),
            "format_kind": self.format_kind,
            "width": self.out_width,
            "height": self.out_height,
            "frames_written": self._frame_idx,
            "size_bytes": self.output_path.stat().st_size,
            "sha256": compute_file_sha256(self.output_path),
        }


def ensure_browser_h264_proxy(
    source_path: Path,
    proxy_path: Path,
    meta: Optional[VideoMetadata] = None,
) -> Dict[str, Any]:
    """Create a browser-playable H.264 MP4 viewing proxy when source uses H.265/10-bit/AVI."""
    m = meta or probe_video(source_path)
    p_out = Path(proxy_path)
    if p_out.is_file() and p_out.stat().st_size > 0:
        return {"proxy_path": str(p_out), "sha256": compute_file_sha256(p_out), "created": False}

    writer = StreamingVideoWriter(
        p_out,
        format_kind="h264_mp4",
        width=m.width,
        height=m.height,
        fps=m.fps,
        bit_depth=8,
        crf=18,
    )
    try:
        for _, pts_us, arr in iter_video_frames(source_path, meta=m):
            arr8 = np.clip(np.right_shift(arr, max(0, m.bit_depth - 8)), 0, 255).astype(np.uint8) if arr.dtype == np.uint16 else arr
            writer.write_frame(arr8, pts_us=pts_us)
    finally:
        info = writer.close()
    return {"proxy_path": str(p_out), "role": "VIEWING_ONLY_DERIVATIVE", **info, "created": True}
