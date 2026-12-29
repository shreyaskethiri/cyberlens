"""Codec and variable-frame-rate regressions for the five MP4 writers."""

from importlib import import_module
from pathlib import Path

import av
import numpy as np
import pytest


MODULES = ("m5", "m6", "m7", "m8", "m9")
PTS_US = (0, 40_000, 60_000, 80_000, 100_000, 140_000)


@pytest.mark.parametrize("module", MODULES)
def test_writer_preserves_vfr_frame_count_and_pts(module: str, tmp_path: Path) -> None:
    io = import_module(f"{module}_standalone.video.io")
    writer_cls = getattr(io, "StreamingVideoWriter" if module in ("m5", "m6") else "AnnotatedVideoWriter")
    path = tmp_path / f"{module}.mp4"
    writer = writer_cls(path, format_kind="h264_mp4", width=32, height=32, fps=40)
    for index, pts_us in enumerate(PTS_US):
        frame = np.full((32, 32, 3), index * 20, dtype=np.uint8)
        writer.write_frame(frame, pts_us=pts_us)
    writer.close()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(video=0))
        actual = [round(float(frame.pts * stream.time_base) * 1_000_000) for frame in frames]
    assert len(frames) == len(PTS_US)
    assert actual == list(PTS_US)


@pytest.mark.parametrize("module", ("m7", "m8", "m9"))
def test_writer_rejects_unknown_format(module: str, tmp_path: Path) -> None:
    io = import_module(f"{module}_standalone.video.io")
    path = tmp_path / "invalid.mp4"
    with pytest.raises(ValueError, match="Unsupported export format"):
        io.AnnotatedVideoWriter(path, format_kind="invalid_mp4", width=32, height=32)
    assert not path.exists()


def test_compressed_monochrome_detection_survives_video_metadata() -> None:
    from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
    from m5_standalone.core.validation import infer_frame_format
    from m5_standalone.inference.runners import _frame_to_ai_rgb01
    from m5_standalone.pipeline.engine import PhotometricPipelineEngine
    from m5_standalone.video.io import probe_video

    source = Path("m9_standalone/runtime_data/samples/cctv_ir_monochrome.mp4")
    with av.open(str(source)) as container:
        frame = next(container.decode(video=0)).to_ndarray(format="bgr24")
    metadata_format = probe_video(source).to_format_info()
    observed = infer_frame_format(frame, color_space="BGR", bit_depth=8)
    assert observed.is_ir_suspected
    assert _frame_to_ai_rgb01(frame, observed)[1]
    recipe = PipelineRecipe(recipe_id="compressed-mono", name="Compressed monochrome", steps=[OperationStepSpec(step_id="gamma", operation="gamma", params={"gamma": 1.2})])
    result = PhotometricPipelineEngine().execute_frame(frame, recipe, fmt=metadata_format)
    assert result.is_ir_input


def test_chromatic_frame_does_not_trigger_monochrome_policy() -> None:
    from m5_standalone.core.validation import infer_frame_format
    from m5_standalone.inference.runners import _frame_to_ai_rgb01

    frame = np.full((48, 48, 3), (60, 80, 100), dtype=np.uint8)
    observed = infer_frame_format(frame, color_space="BGR", bit_depth=8)
    assert not observed.is_monochrome
    assert not observed.is_ir_suspected
    assert not _frame_to_ai_rgb01(frame, observed)[1]
