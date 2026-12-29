"""
Unit & Integration Tests: M1 Ingestion & Normalization.
"""

import pytest
from pathlib import Path
from cctv_forensics.m1_ingest.format_probe import detect_magic_signature, probe_video_stream
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m1_ingest.timeline import TimelineCalibrator
from cctv_forensics.m1_ingest.continuity import ContinuityAnalyzer
from cctv_forensics.m1_ingest.triage import QualityTriage
from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video


def test_decoder_subprocess_handles_closed_after_decode_error(monkeypatch, tmp_path):
    from cctv_forensics.m1_ingest import demuxer

    evidence_path = tmp_path / "damaged.mp4"
    evidence_path.write_bytes(b"synthetic damaged video")

    class FailingStream:
        closed = False

        def read(self, _size):
            raise RuntimeError("synthetic decoder failure")

        def close(self):
            self.closed = True

    class ChildProcess:
        def __init__(self):
            self.stdout = FailingStream()
            self.killed = False
            self.waited = False

        def poll(self):
            return None if not self.waited else -9

        def kill(self):
            self.killed = True

        def wait(self):
            self.waited = True
            return -9

    child = ChildProcess()
    popen_calls = []

    def fake_popen(*args, **kwargs):
        popen_calls.append((args, kwargs))
        return child

    monkeypatch.setattr(demuxer, "extract_packet_info", lambda _path: [])
    monkeypatch.setattr(
        demuxer,
        "probe_video_stream",
        lambda _path: {"width": 1, "height": 1},
        raising=False,
    )
    monkeypatch.setattr(demuxer.subprocess, "Popen", fake_popen)

    with pytest.raises(RuntimeError, match="synthetic decoder failure"):
        demuxer._demux_with_ffmpeg_cv(evidence_path)

    assert popen_calls, "damaged-video decoding must use the managed FFmpeg subprocess"
    assert child.stdout.closed, "FFmpeg stdout must close if frame reading raises"
    assert child.killed and child.waited, "failed FFmpeg decoders must be reaped"
    args, kwargs = popen_calls[0]
    assert "-loglevel" in args[0] and "error" in args[0]
    assert kwargs["stderr"] is demuxer.subprocess.DEVNULL


def test_format_probe_and_signature(test_video_path):
    sig = detect_magic_signature(test_video_path)
    assert "video/mp4" in sig

    probe = probe_video_stream(test_video_path)
    assert probe["width"] == 640
    assert probe["height"] == 480
    assert probe["fps"] == 25.0
    assert probe["total_frames"] >= 20


def test_lossless_working_copy_creation(test_video_path, tmp_path):
    working_copy = create_lossless_working_copy(
        source_path=test_video_path,
        evidence_id="EVID-TEST-001",
        output_dir=tmp_path / "working"
    )
    assert working_copy.exists()
    assert working_copy.suffix == ".mkv"


def test_working_copy_decoded_frame_hashes_match_source(test_video_path, tmp_path):
    from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video

    working_copy = create_lossless_working_copy(
        source_path=test_video_path,
        evidence_id="EVID-FRAME-HASH-001",
        output_dir=tmp_path / "working",
    )
    source_frames = demux_and_decode_video(test_video_path)
    working_frames = demux_and_decode_video(working_copy)
    assert [frame.decoded_hash for frame in working_frames] == [
        frame.decoded_hash for frame in source_frames
    ]


def test_clock_offset_calibration():
    # Ground truth: OSD says 14:00:00, Reference photo says 14:00:05 (OSD was 5s slow)
    ref_iso = "2026-11-18T14:00:05+05:30"
    osd_iso = "2026-11-18T14:00:00+05:30"
    calib = TimelineCalibrator.calculate_clock_offset(
        ref_iso,
        osd_iso,
        osd_resolution_seconds=0.2,
        reference_reading_uncertainty_seconds=0.0,
        shutter_exposure_seconds=0.0,
    )

    assert calib["offset_seconds"] == 5.0
    assert calib["uncertainty_ms"] == 100.0
    assert "T_calibrated = T_osd + offset_seconds" in calib["formula"]


def test_ocr_generated_osd_clock_calibration_contains_true_time(test_video_path):
    """Read generated OSD through OCR and bound the known timestamp uncertainty."""
    import shutil
    import datetime
    import pytesseract
    from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video

    tesseract = shutil.which("tesseract")
    windows_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if not tesseract and windows_tesseract.is_file():
        tesseract = str(windows_tesseract)
    if not tesseract:
        pytest.skip("Tesseract executable is unavailable")
    pytesseract.pytesseract.tesseract_cmd = tesseract

    frames = demux_and_decode_video(test_video_path)
    assert frames, "generated CCTV clip must decode before OCR"
    osd_time = TimelineCalibrator.extract_osd_timestamp_ocr(frames[0].frame_ndarray)
    assert osd_time is not None, "OCR must read the generated burned-in timestamp"

    true_time = datetime.datetime(2026, 11, 18, 14, 0, 0, 200_000, tzinfo=osd_time.tzinfo)
    calibration = TimelineCalibrator.calculate_clock_offset(
        reference_time_iso=true_time.isoformat(),
        osd_time_iso=osd_time.isoformat(),
        osd_resolution_seconds=1.0,
        reference_reading_uncertainty_seconds=0.05,
        shutter_exposure_seconds=0.02,
        uncertainty_source="Generated frame true time; 1 second OSD resolution",
    )
    true_offset = (true_time - osd_time).total_seconds()
    lower, upper = calibration["bounds_seconds"]
    assert lower <= true_offset <= upper
    assert calibration["uncertainty_components"]["osd_quantization_seconds"] == 0.5


def test_continuity_analyzer_synthetic_anomalies():
    # Synthetic frame list with:
    # 1 gap (missing frame 5)
    # 1 duplicate PTS (frame 8 & 9)
    # 1 corrupt packet (frame 12)
    frames_meta = []
    for i in range(15):
        if i == 5:
            continue  # Gap!
        pts = i * 40000
        if i == 9:
            pts = 8 * 40000  # Duplicate PTS!
        pkt_size = 500 if i != 12 else 0  # Corrupt zero-length packet!
        frames_meta.append({
            "frame_index": i,
            "pts": pts,
            "packet_size": pkt_size,
            "packet_hash": f"pkt_hash_{i}"
        })

    report = ContinuityAnalyzer.analyze_continuity(frames_meta, expected_fps=25.0)

    assert report["has_anomalies"] is True
    # Verify Gap reported
    assert len(report["gaps"]) >= 1
    assert any(g.get("from_frame") == 4 and g.get("to_frame") == 6 for g in report["gaps"])
    # Verify Duplicate reported
    assert len(report["duplicates"]) >= 1
    assert any(d["frame_index"] == 9 for d in report["duplicates"])
    # Verify Corrupt packet reported
    assert len(report["corrupt_packets"]) == 1
    assert report["corrupt_packets"][0]["frame_index"] == 12


def test_quality_triage(test_video_path):
    demux_res = demux_and_decode_video(test_video_path)
    assert len(demux_res) > 0

    triage = QualityTriage.evaluate_frame(demux_res[0].frame_ndarray)
    assert "blur_laplacian_var" in triage
    assert "mean_brightness" in triage
    assert "is_low_light" in triage
    assert "is_ir_mode" in triage
    assert isinstance(triage["is_ir_mode"], bool)


def test_two_point_drift_and_clock_jump_segmentation():
    # 1. Two-point drift test
    p1 = {"osd_time": "2026-11-18T00:00:00+05:30", "ref_time": "2026-11-18T00:00:01+05:30"}
    p2 = {"osd_time": "2026-11-18T01:00:00+05:30", "ref_time": "2026-11-18T01:00:04.6+05:30"}
    drift = TimelineCalibrator.calculate_two_point_drift(
        p1, p2, point1_uncertainty_seconds=0.50289, point2_uncertainty_seconds=0.50289
    )

    assert drift["elapsed_osd_seconds"] == 3600.0
    assert abs(drift["drift_seconds"] - 3.6) < 1e-5
    assert abs(drift["drift_ppm"] - 1000.0) < 1e-2
    assert "T_corrected(t) = T_osd + offset_initial + (drift_rate * elapsed)" in drift["formula"]

    # 2. Clock jump segmentation test
    records = [
        {"frame_idx": 0, "timestamp_iso": "2026-11-18T12:00:00+05:30"},
        {"frame_idx": 1, "timestamp_iso": "2026-11-18T12:00:01+05:30"},
        {"frame_idx": 2, "timestamp_iso": "2026-11-18T12:00:02+05:30"},
        {"frame_idx": 3, "timestamp_iso": "2026-11-18T12:15:00+05:30"},  # +15 min jump
        {"frame_idx": 4, "timestamp_iso": "2026-11-18T12:15:01+05:30"},
    ]
    segments = TimelineCalibrator.segment_clock_jumps(records, max_jump_seconds=10.0)
    assert len(segments) == 2
    assert segments[0]["start_frame"] == 0
    assert segments[0]["end_frame"] == 2
    assert segments[1]["start_frame"] == 3
    assert segments[1]["end_frame"] == 4
    assert segments[1]["jump_seconds"] >= 890.0


