"""Tests for streaming MP4 (H.264, H.265, VFR, 10-bit), provenance & cancellation."""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
import pytest

from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
from m5_standalone.provenance.manifest import compute_file_sha256
from m5_standalone.video.io import StreamingVideoWriter, iter_video_frames, probe_video
from m5_standalone.video.processor import JobCancelledError, VideoEnhancementRunner


REPO_ROOT = Path(__file__).resolve().parents[2]
H264_SAMPLE = REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "signed_test_h264.mp4"
H265_SAMPLE = REPO_ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_generated_v2" / "h265_bframes_1280x720.mp4"


def _make_synthetic_mp4(path: Path, *, codec: str = "h264_mp4", bit_depth: int = 8, num_frames: int = 12) -> Path:
    dtype = np.uint16 if bit_depth > 8 else np.uint8
    max_v = (1 << bit_depth) - 1
    w = StreamingVideoWriter(path, format_kind=codec, width=96, height=64, fps=10.0, bit_depth=bit_depth)
    for i in range(num_frames):
        arr = np.full((64, 96, 3), int((0.12 + 0.02 * i) * max_v), dtype=dtype)
        arr[12:48, 20:70] = int(0.45 * max_v)
        w.write_frame(arr, pts_us=i * 100_000)
    w.close()
    return path


def test_real_h264_and_h265_end_to_end_stream_processing_and_immutability(tmp_path: Path):
    runner = VideoEnhancementRunner()
    recipe = PipelineRecipe(
        recipe_id="v_test",
        name="Video Safe Test",
        steps=[
            OperationStepSpec(step_id="s1", operation="temporal_scene_aware", enabled=True, params={"window_radius": 1}),
            OperationStepSpec(step_id="s2", operation="gamma", enabled=True, params={"gamma": 1.4}),
        ],
    )

    src_264 = H264_SAMPLE if H264_SAMPLE.is_file() else _make_synthetic_mp4(tmp_path / "src264.mp4")
    sha_before = compute_file_sha256(src_264)
    meta_264 = probe_video(src_264)
    out_dir_1 = tmp_path / "job_264"
    res1 = runner.process_video_job(
        job_id="t_h264",
        source_path=src_264,
        output_dir=out_dir_1,
        recipe=recipe,
        start_frame=0,
        end_frame=min(14, meta_264.frame_count - 1),
        export_formats=["h264_mp4", "ffv1_mkv"],
    )
    assert res1["status"] == "COMPLETED"
    assert res1["manifest"]["authority_mode"] == "STANDALONE_DEVELOPMENT"
    assert res1["manifest"]["m2_signature_present"] is False
    assert res1["manifest"]["source_evidence"]["source_unmodified"] is True
    assert compute_file_sha256(src_264) == sha_before
    assert (out_dir_1 / "enhanced_h264.mp4").is_file()
    assert (out_dir_1 / "enhanced_ffv1.mkv").is_file()
    ledger_lines = (out_dir_1 / "frame_ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(ledger_lines) == res1["frames_processed"]

    if H265_SAMPLE.is_file():
        sha265_before = compute_file_sha256(H265_SAMPLE)
        out_dir_2 = tmp_path / "job_265"
        res2 = runner.process_video_job(
            job_id="t_h265",
            source_path=H265_SAMPLE,
            output_dir=out_dir_2,
            recipe=recipe,
            start_frame=2,
            end_frame=7,
            export_formats=["h264_mp4", "h265_mp4"],
        )
        assert res2["frames_processed"] == 6
        assert compute_file_sha256(H265_SAMPLE) == sha265_before
        out_meta = probe_video(out_dir_2 / "enhanced_h265.mp4")
        assert out_meta.codec == "hevc"
        assert out_meta.frame_count == 6


def test_ten_bit_hevc_encode_decode_preserves_10bit_depth(tmp_path: Path):
    src10 = _make_synthetic_mp4(tmp_path / "src10.mp4", codec="h265_mp4", bit_depth=10, num_frames=6)
    meta10 = probe_video(src10)
    assert meta10.bit_depth == 10
    _, _, fr0 = next(iter_video_frames(src10, start_frame=0, end_frame=0, meta=meta10))
    assert fr0.dtype == np.uint16 and fr0.max() <= 1023

    runner = VideoEnhancementRunner()
    res = runner.process_video_job(
        job_id="t_10bit",
        source_path=src10,
        output_dir=tmp_path / "out10",
        recipe=PipelineRecipe(
            recipe_id="r10",
            name="10bit",
            steps=[OperationStepSpec(step_id="s1", operation="gamma", enabled=True, params={"gamma": 1.3})],
        ),
        export_formats=["h265_mp4"],
    )
    out10_meta = probe_video(Path(res["primary_video_path"]))
    assert out10_meta.bit_depth == 10


def test_job_cancellation_stops_cleanly(tmp_path: Path):
    src = _make_synthetic_mp4(tmp_path / "cancel_src.mp4", num_frames=30)
    runner = VideoEnhancementRunner()
    cancel_ev = threading.Event()
    calls = {"n": 0}

    def _cb(p):
        calls["n"] += 1
        if calls["n"] >= 3:
            cancel_ev.set()

    with pytest.raises(JobCancelledError):
        runner.process_video_job(
            job_id="t_cancel",
            source_path=src,
            output_dir=tmp_path / "cancelled_out",
            recipe=PipelineRecipe(
                recipe_id="rc",
                name="Cancel",
                steps=[OperationStepSpec(step_id="s1", operation="gamma", enabled=True, params={"gamma": 1.2})],
            ),
            progress_cb=_cb,
            cancel_event=cancel_ev,
        )
