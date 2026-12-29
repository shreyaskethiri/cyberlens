"""Encode disposable HEVC MP4 fixtures outside the pytest Python process.

PyAV/libx265 inside the workbench test process has intermittently exited with
Windows 0xC0000008. The fixture remains a real HEVC MP4 and the test still
exercises the application's native decoder and analysis path.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Sequence

import numpy as np


def encode_hevc_fixed_rate_fixture(
    path: Path,
    frames: Sequence[np.ndarray],
    *,
    fps: int,
    keyint: int | None = None,
) -> None:
    if not frames or fps <= 0:
        raise ValueError("HEVC fixture needs frames and a positive frame rate")
    if path.exists():
        raise FileExistsError(path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to create the synthetic HEVC fixture")
    height, width = frames[0].shape[:2]
    height -= height % 2
    width -= width % 2
    if height < 2 or width < 2:
        raise ValueError("HEVC fixture dimensions are too small")
    path.parent.mkdir(parents=True, exist_ok=True)
    x265_params = "pools=none:frame-threads=1:log-level=error"
    if keyint is not None:
        if keyint < 1:
            raise ValueError("keyint must be positive")
        x265_params += f":keyint={keyint}:min-keyint={keyint}:scenecut=0"
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0", "-an", "-c:v", "libx265", "-preset", "ultrafast", "-crf", "10",
        "-x265-params", x265_params, "-pix_fmt", "yuv420p", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
        try:
            assert proc.stdin is not None
            for frame in frames:
                if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < height or frame.shape[1] < width:
                    raise ValueError("Every HEVC fixture frame must be BGR uint8 with matching dimensions")
                proc.stdin.write(np.ascontiguousarray(frame[:height, :width]).tobytes())
            proc.stdin.close()
            proc.stdin = None
            _, diagnostics = proc.communicate(timeout=120)
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
    if proc.returncode != 0:
        raise RuntimeError(f"Synthetic HEVC fixture encoding failed with exit code {proc.returncode}")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("Synthetic HEVC fixture produced no output")
