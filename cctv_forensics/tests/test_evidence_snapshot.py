from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import stat

import pytest

from cctv_forensics.m2_integrity.evidence_snapshot import create_verified_snapshot, verify_snapshot
from cctv_forensics.shared.crypto import hash_file_dual_streaming


def test_snapshot_hashes_size_reopen_and_preserves_source(tmp_path):
    source = tmp_path / "source.bin"
    data = bytes(range(256)) * 3000
    source.write_bytes(data)
    original = source.read_bytes()
    sha256, sha3 = hash_file_dual_streaming(source)
    snapshot = create_verified_snapshot(source, tmp_path / "snapshots", expected_sha256=sha256,
                                        expected_sha3_256=sha3, expected_size=len(data))
    assert snapshot.size_bytes == len(data)
    assert snapshot.sha256 == sha256 and snapshot.sha3_256 == sha3
    assert verify_snapshot(snapshot)
    assert snapshot.path.read_bytes() == original
    assert source.read_bytes() == original
    assert stat.S_IMODE(snapshot.path.stat().st_mode) & stat.S_IWUSR == 0


def test_source_change_during_snapshot_is_rejected(tmp_path, monkeypatch):
    import cctv_forensics.m2_integrity.evidence_snapshot as mod
    source = tmp_path / "source.bin"
    source.write_bytes(b"A" * 8192)
    expected_sha256, _ = hash_file_dual_streaming(source)
    real_fstat = mod.os.fstat
    calls = 0
    def racing_fstat(fd):
        nonlocal calls
        result = real_fstat(fd)
        calls += 1
        if calls == 1:
            with source.open("r+b") as f:
                f.seek(0); f.write(b"B")
        return result
    monkeypatch.setattr(mod.os, "fstat", racing_fstat)
    with pytest.raises(IOError, match="changed while snapshot|does not match registered intake hash"):
        create_verified_snapshot(source, tmp_path / "snapshots", expected_sha256=expected_sha256)
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_symbolic_link_source_is_rejected(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"synthetic")
    link = tmp_path / "source-link.bin"
    try:
        link.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable for this test account")
    with pytest.raises(ValueError, match="symbolic link"):
        create_verified_snapshot(link, tmp_path / "snapshots")
    assert not list((tmp_path / "snapshots").glob("*"))


def test_snapshot_modification_and_replacement_are_detected(tmp_path):
    source = tmp_path / "source.bin"; source.write_bytes(b"original")
    snap = create_verified_snapshot(source, tmp_path / "snapshots")
    snap.path.chmod(stat.S_IWRITE | stat.S_IREAD); snap.path.write_bytes(b"tampered")
    assert not verify_snapshot(snap)
    snap.path.unlink()
    replacement = snap.path.parent / "replacement"; replacement.write_bytes(b"original")
    replacement.replace(snap.path)
    assert not verify_snapshot(snap)  # inode replacement is rejected even with same bytes


@pytest.mark.parametrize("field", ["size_bytes", "sha256", "sha3_256"])
def test_snapshot_record_metadata_tampering_is_detected(tmp_path, field):
    source = tmp_path / "source.bin"
    source.write_bytes(b"metadata must be bound to verified bytes")
    snap = create_verified_snapshot(source, tmp_path / "snapshots")
    wrong = replace(snap, **{field: (snap.size_bytes + 1 if field == "size_bytes" else "0" * 64)})
    assert not verify_snapshot(wrong)


@pytest.mark.parametrize("bad", ["sha256", "sha3", "size"])
def test_snapshot_rejects_mismatched_registered_metadata(tmp_path, bad):
    source = tmp_path / "source.bin"; source.write_bytes(b"valid bytes")
    kwargs = {"expected_sha256": "0" * 64}
    if bad == "sha3": kwargs = {"expected_sha3_256": "0" * 64}
    if bad == "size": kwargs = {"expected_size": 999}
    with pytest.raises(IOError):
        create_verified_snapshot(source, tmp_path / "snapshots", **kwargs)
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_interrupted_snapshot_creation_leaves_no_partial_file(tmp_path, monkeypatch):
    import cctv_forensics.m2_integrity.evidence_snapshot as mod
    source = tmp_path / "source.bin"; source.write_bytes(b"x" * 4096)
    monkeypatch.setattr(mod.os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("simulated fsync interruption")))
    with pytest.raises(OSError, match="simulated fsync interruption"):
        create_verified_snapshot(source, tmp_path / "snapshots")
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_concurrent_snapshot_creation_is_unique_and_verified(tmp_path):
    source = tmp_path / "source.bin"; source.write_bytes(b"concurrent synthetic bytes" * 100)
    with ThreadPoolExecutor(max_workers=4) as pool:
        snaps = list(pool.map(lambda _: create_verified_snapshot(source, tmp_path / "snapshots"), range(8)))
    assert len({s.snapshot_id for s in snaps}) == len(snaps)
    assert all(verify_snapshot(s) for s in snaps)
    assert all(s.path.read_bytes() == source.read_bytes() for s in snaps)


def test_intake_downstream_consumers_receive_registered_worm_snapshot():
    source = Path(__file__).parents[1] / "m1_ingest" / "intake.py"
    text = source.read_text(encoding="utf-8")
    assert "store_evidence(\n                snapshot.path" in text
    assert "detect_magic_signature(snapshot.path" in text
    assert "probe_video_stream(snapshot.path" in text
    assert "create_lossless_working_copy(\n            analysis_path" in text
    assert "demux_and_decode_video(" in text


def test_video_decoder_receives_verified_snapshot_not_registered_source(tmp_path, monkeypatch):
    from cctv_forensics.m2_integrity import evidence_reader

    source = tmp_path / "registered-original.mp4"
    source.write_bytes(b"synthetic decoder input")
    expected, _ = hash_file_dual_streaming(source)
    observed = {}

    class FakeCapture:
        def __init__(self, path):
            observed["path"] = Path(path)
            observed["bytes"] = Path(path).read_bytes()
        def isOpened(self): return True
        def release(self): observed["released"] = True

    monkeypatch.setattr(evidence_reader.cv2, "VideoCapture", FakeCapture)
    capture = evidence_reader.EvidenceReader().open_video(source, expected)
    try:
        assert observed["path"] != source
        assert observed["bytes"] == source.read_bytes()
        assert observed["path"].exists()
    finally:
        capture.release()
    assert observed["released"] is True
    assert not observed["path"].exists()
