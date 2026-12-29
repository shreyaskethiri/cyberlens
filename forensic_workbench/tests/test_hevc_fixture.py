"""The disposable HEVC fixture is genuine video and cannot replace an existing file."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from forensic_workbench.tests.hevc_fixture import encode_hevc_fixed_rate_fixture


def test_synthetic_hevc_fixture_decodes_and_does_not_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "synthetic_hevc.mp4"
    frames = [np.full((64, 96, 3), 30 + i * 20, dtype=np.uint8) for i in range(6)]
    encode_hevc_fixed_rate_fixture(target, frames, fps=12, keyint=3)
    before = target.read_bytes()
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,nb_read_frames", "-of", "json", str(target)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "hevc"
    assert int(stream["nb_read_frames"]) == 6
    with pytest.raises(FileExistsError):
        encode_hevc_fixed_rate_fixture(target, frames, fps=12)
    assert target.read_bytes() == before
