"""Regression checks for Workbench M5–M9 format and artifact boundaries."""

import base64
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from forensic_workbench.adapters import m5_m9_adapter as adapter


def _source(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(adapter, "get_evidence", lambda *_: {})
    monkeypatch.setattr(adapter, "_resolve_source", lambda *_: (tmp_path / "source.mp4", "a" * 64))
    monkeypatch.setattr(adapter, "_media_derivative_warnings", lambda *_: [])


def test_registered_source_hash_is_checked_before_m5_m9_processing(tmp_path: Path) -> None:
    import pytest

    source = tmp_path / "synthetic_evidence.mp4"
    source.write_bytes(b"synthetic original bytes")
    registered = adapter.sha256_file(source)
    assert adapter._resolve_source({"source_path": str(source), "sha256": registered}, None) == (source, registered)
    source.write_bytes(b"synthetic modified bytes")
    with pytest.raises(ValueError, match="source hash mismatch"):
        adapter._resolve_source({"source_path": str(source), "sha256": registered}, None)


def test_export_format_validation() -> None:
    assert adapter._checked_export_formats(None) == ["h264_mp4"]
    assert adapter._checked_export_formats(["h265_mp4"]) == ["h265_mp4"]
    for bad in ([], ["invalid_mp4"], ["h264_mp4", "h264_mp4"], "h265_mp4"):
        try:
            adapter._checked_export_formats(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid export_formats: {bad}")


def test_manual_plate_roi_honors_stride(monkeypatch, tmp_path: Path) -> None:
    from m8_standalone.integration import adapter as m8_adapter
    from m8_standalone.video import io as m8_io

    _source(monkeypatch, tmp_path)
    frames = [np.full((32, 32, 3), index, dtype=np.uint8) for index in range(6)]
    monkeypatch.setattr(m8_io, "probe_video", lambda *_args: SimpleNamespace(frame_count=6, sha256="a" * 64, bit_depth=8))
    monkeypatch.setattr(m8_io, "iter_decoded_frames", lambda *_args, **_kwargs: ((i, i * 40000, frame) for i, frame in enumerate(frames)))
    monkeypatch.setattr(adapter, "sha256_file", lambda *_args: "a" * 64)
    sampled = []

    class FakeM8:
        def recognize_plate_crop(self, plate_input, _config):
            sampled.extend(int(frame[0, 0, 0]) for frame in plate_input.burst_frames)
            assert plate_input.frame_indices == [0, 3]
            assert plate_input.frame_pts_us == [0, 120000]
            return SimpleNamespace(observations=[])

    monkeypatch.setattr(m8_adapter, "M8StandaloneAdapter", FakeM8)
    result = adapter.run_m8_alpr_evidence("session", "evidence", start_frame=0, end_frame=5, sample_stride=3, manual_bbox_xyxy=[0, 0, 32, 32])
    assert sampled == [0, 3]
    assert result["frames_analyzed"] == 2
    assert result["frame_indices_analyzed"] == [0, 3]


def test_manual_plate_roi_streams_long_range_with_bounded_crops(monkeypatch, tmp_path: Path) -> None:
    from m8_standalone.integration import adapter as m8_adapter
    from m8_standalone.video import io as m8_io

    _source(monkeypatch, tmp_path)
    monkeypatch.setattr(m8_io, "probe_video", lambda *_args: SimpleNamespace(frame_count=1000, sha256="a" * 64, bit_depth=8))
    seen = []

    def stream(*_args, **_kwargs):
        for index in range(1000):
            seen.append(index)
            yield index, index * 40000, np.full((720, 1280, 3), index % 255, dtype=np.uint8)

    monkeypatch.setattr(m8_io, "iter_decoded_frames", stream)
    monkeypatch.setattr(adapter, "sha256_file", lambda *_args: "a" * 64)

    class FakeM8:
        def recognize_plate_crop(self, plate_input, _config):
            assert len(plate_input.burst_frames) == 24
            assert all(crop.shape == (40, 100, 3) and crop.base is None for crop in plate_input.burst_frames)
            assert plate_input.frame_indices == list(range(0, 1000, 42))
            assert plate_input.frame_pts_us == [i * 40000 for i in plate_input.frame_indices]
            return SimpleNamespace(observations=[])

    monkeypatch.setattr(m8_adapter, "M8StandaloneAdapter", FakeM8)
    result = adapter.run_m8_alpr_evidence("session", "evidence", manual_bbox_xyxy=[100, 200, 200, 240])
    assert result["frames_analyzed"] == 24
    assert len(seen) == 1000


def test_manual_plate_roi_reads_real_synthetic_mp4_with_source_timestamps(monkeypatch, tmp_path: Path) -> None:
    from m8_standalone.integration import adapter as m8_adapter
    from m8_standalone.video.io import AnnotatedVideoWriter

    source = tmp_path / "synthetic_manual_roi.mp4"
    writer = AnnotatedVideoWriter(source, format_kind="h264_mp4", width=64, height=48, fps=25)
    for index in range(8):
        writer.write_frame(np.full((48, 64, 3), index * 20, dtype=np.uint8), pts_us=index * 40000)
    writer.close()
    monkeypatch.setattr(adapter, "get_evidence", lambda *_args: {})
    received = []

    class FakeM8:
        def recognize_plate_crop(self, plate_input, _config):
            received.extend(zip(plate_input.frame_indices, plate_input.frame_pts_us, plate_input.burst_frames))
            return SimpleNamespace(observations=[])

    monkeypatch.setattr(m8_adapter, "M8StandaloneAdapter", FakeM8)
    before = adapter.sha256_file(source)
    result = adapter.run_m8_alpr_evidence(
        "session", "evidence", source_path_override=str(source), start_frame=1,
        end_frame=7, sample_stride=3, manual_bbox_xyxy=[8, 12, 40, 36],
    )
    assert result["frame_indices_analyzed"] == [1, 4, 7]
    assert [pts for _, pts, _ in received] == [40000, 160000, 280000]
    assert all(crop.shape == (24, 32, 3) and crop.base is None for _, _, crop in received)
    assert adapter.sha256_file(source) == before


def test_manual_plate_roi_rejects_registered_source_hash_mismatch(monkeypatch, tmp_path: Path) -> None:
    from m8_standalone.video.io import AnnotatedVideoWriter

    source = tmp_path / "synthetic_hash_mismatch.mp4"
    writer = AnnotatedVideoWriter(source, format_kind="h264_mp4", width=32, height=32, fps=25)
    writer.write_frame(np.zeros((32, 32, 3), dtype=np.uint8), pts_us=0)
    writer.close()
    monkeypatch.setattr(adapter, "get_evidence", lambda *_args: {})
    monkeypatch.setattr(adapter, "_resolve_source", lambda *_args: (source, "a" * 64))
    import pytest
    with pytest.raises(ValueError, match="source hash differs"):
        adapter.run_m8_alpr_evidence("session", "evidence", manual_bbox_xyxy=[0, 0, 16, 16])


def test_automatic_plate_run_rejects_different_processed_source_hash(monkeypatch, tmp_path: Path) -> None:
    import pytest
    from m8_standalone.integration import adapter as m8_adapter

    _source(monkeypatch, tmp_path)
    monkeypatch.setattr(adapter, "ARTIFACTS_DIR", tmp_path)

    class FakeM8:
        def __init__(self):
            self._runner = SimpleNamespace(process_video=lambda **_kwargs: {
                "manifest": {"source_evidence": {"sha256_before": "b" * 64, "sha256_after": "b" * 64}},
                "observations": [], "artifacts": [],
            })

    monkeypatch.setattr(m8_adapter, "M8StandaloneAdapter", FakeM8)
    with pytest.raises(ValueError, match="processed source hash differs"):
        adapter.run_m8_alpr_evidence("session", "evidence")


def test_single_frame_face_saves_hashed_comparison(monkeypatch, tmp_path: Path) -> None:
    from forensic_workbench.adapters import m4_adapter
    from m9_standalone.integration import adapter as m9_adapter

    _source(monkeypatch, tmp_path)
    monkeypatch.setattr(adapter, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(adapter, "artifact_url", lambda path: f"/test/{Path(path).name}")
    frame = np.full((32, 32, 3), 80, dtype=np.uint8)
    monkeypatch.setattr(m4_adapter, "read_frames_bgr", lambda *_args, **_kwargs: ([frame], {}))
    ok, png = cv2.imencode(".png", frame)
    assert ok
    encoded = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")

    class FakeObservation:
        def model_dump(self):
            return {"alternatives": {"conservative": {"image_b64": encoded}, "original_crop": {"image_b64": encoded}}}

    class FakeM9:
        def enhance_face(self, *_args, **_kwargs):
            return SimpleNamespace(observations=[FakeObservation()])

    monkeypatch.setattr(m9_adapter, "M9StandaloneAdapter", FakeM9)
    result = adapter.run_m9_face_evidence("session", "evidence", enable_multiframe=False)
    assert len(result["comparison_images"]) == 1
    assert [item["role"] for item in result["artifacts"]] == ["RESTORED_FACE", "SOURCE_FACE_CROP"]
    for item in result["artifacts"]:
        path = Path(item["path"])
        assert path.is_file()
        assert adapter.sha256_file(path) == item["sha256"]


def test_m9_stream_reports_actual_written_frames(monkeypatch, tmp_path: Path) -> None:
    from m9_standalone.integration import adapter as m9_adapter

    _source(monkeypatch, tmp_path)
    monkeypatch.setattr(adapter, "ARTIFACTS_DIR", tmp_path)

    class FakeM9:
        def restore_stream(self, *_args, **_kwargs):
            return SimpleNamespace(observations=[], artifacts=[{"role": "annotated_video_h264_mp4", "frames_written": 6}], manifest={})

    monkeypatch.setattr(m9_adapter, "M9StandaloneAdapter", FakeM9)
    result = adapter.run_m9_face_evidence("session", "evidence", enable_multiframe=True)
    assert result["frames_processed"] == result["frames_total"] == 6


def test_single_frame_no_face_keeps_viewable_source(monkeypatch, tmp_path: Path) -> None:
    from forensic_workbench.adapters import m4_adapter
    from m9_standalone.integration import adapter as m9_adapter

    _source(monkeypatch, tmp_path)
    monkeypatch.setattr(adapter, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(adapter, "artifact_url", lambda path: f"/test/{Path(path).name}")
    monkeypatch.setattr(m4_adapter, "read_frames_bgr", lambda *_args, **_kwargs: ([np.full((32, 32, 3), 50, dtype=np.uint8)], {}))

    class FakeM9:
        def enhance_face(self, *_args, **_kwargs):
            return SimpleNamespace(observations=[])

    monkeypatch.setattr(m9_adapter, "M9StandaloneAdapter", FakeM9)
    result = adapter.run_m9_face_evidence("session", "evidence", enable_multiframe=False)
    assert result["comparison_images"] == []
    assert len(result["artifacts"]) == 1
    assert result["artifacts"][0]["role"] == "SOURCE_FRAME_NO_FACE_DETECTED"
    assert Path(result["artifacts"][0]["path"]).is_file()
