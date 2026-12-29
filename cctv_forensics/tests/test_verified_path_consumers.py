"""Ensure path-based external media tools receive verified temp snapshots."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from cctv_forensics.m1_ingest import demuxer, format_probe, normalizer


def _source(tmp_path):
    path = tmp_path / "evidence.bin"
    path.write_bytes(b"synthetic evidence bytes for path handoff")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_ffprobe_receives_a_verified_snapshot(tmp_path, monkeypatch):
    source, expected = _source(tmp_path)
    observed = {}

    def run(command, **_kwargs):
        path = Path(command[-1])
        observed["path"] = path
        observed["bytes"] = path.read_bytes()
        return SimpleNamespace(stdout=json.dumps({"streams": [{
            "codec_type": "video", "codec_name": "synthetic", "width": 2, "height": 2,
            "r_frame_rate": "25/1", "duration": "1", "nb_frames": "25",
        }], "format": {}}))

    monkeypatch.setattr(format_probe.subprocess, "run", run)
    format_probe.probe_video_stream(source, expected_sha256=expected)

    assert observed["path"] != source
    assert observed["bytes"] == source.read_bytes()
    assert not observed["path"].exists()


def test_libmagic_receives_a_verified_snapshot(tmp_path, monkeypatch):
    source, expected = _source(tmp_path)
    observed = {}

    def from_file(path, mime=True):
        snapshot = Path(path)
        observed["path"] = snapshot
        observed["bytes"] = snapshot.read_bytes()
        return "application/x-synthetic"

    monkeypatch.setattr(format_probe, "MAGIC_AVAILABLE", True)
    monkeypatch.setattr(format_probe, "magic", SimpleNamespace(from_file=from_file), raising=False)

    assert format_probe.detect_magic_signature(source, expected_sha256=expected) == "application/x-synthetic"
    assert observed["path"] != source
    assert observed["bytes"] == source.read_bytes()
    assert not observed["path"].exists()


def test_ffmpeg_normalizer_receives_a_verified_snapshot(tmp_path, monkeypatch):
    source, expected = _source(tmp_path)
    observed = {}

    def run(command, **_kwargs):
        path = Path(command[command.index("-i") + 1])
        observed["path"] = path
        observed["bytes"] = path.read_bytes()
        Path(command[-1]).write_bytes(b"synthetic verified derivative")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(normalizer.subprocess, "run", run)
    monkeypatch.setattr(
        normalizer, "_ffprobe_json",
        lambda _path, audio_packets=False: (
            {"packets": []} if audio_packets else
            {"streams": [{"index": 0, "codec_type": "video", "codec_name": "ffv1", "nb_read_frames": "1"}], "format": {}}
        ),
    )
    monkeypatch.setattr(normalizer, "_audio_inventory", lambda *_args, **_kwargs: [])
    output = normalizer.create_lossless_working_copy(
        source, "synthetic-evidence", output_dir=tmp_path / "working", expected_sha256=expected
    )

    assert output.name == "synthetic-evidence_working_ffv1.mkv"
    assert observed["path"] != source
    assert observed["bytes"] == source.read_bytes()
    assert not observed["path"].exists()


def test_demux_decoder_receives_a_verified_snapshot(tmp_path, monkeypatch):
    source, expected = _source(tmp_path)
    observed = {}

    def demux(path, digest):
        path = Path(path)
        observed["path"] = path
        observed["digest"] = digest
        observed["bytes"] = path.read_bytes()
        return []

    monkeypatch.setattr(demuxer, "_demux_verified_path", demux)
    assert demuxer.demux_and_decode_video(source, expected_sha256=expected) == []

    assert observed["path"] != source
    assert observed["digest"] == expected
    assert observed["bytes"] == source.read_bytes()
    assert not observed["path"].exists()


def test_packet_ffprobe_receives_a_verified_snapshot(tmp_path, monkeypatch):
    source, expected = _source(tmp_path)
    observed = {}

    def run(command, **_kwargs):
        path = Path(command[-1])
        observed["path"] = path
        observed["bytes"] = path.read_bytes()
        return SimpleNamespace(stdout=json.dumps({"packets": []}))

    monkeypatch.setattr(demuxer.subprocess, "run", run)
    assert demuxer.extract_packet_info(source, expected_sha256=expected) == []
    assert observed["path"] != source
    assert observed["bytes"] == source.read_bytes()
    assert not observed["path"].exists()
