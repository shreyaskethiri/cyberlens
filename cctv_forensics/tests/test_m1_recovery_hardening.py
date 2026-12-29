"""M1 recovery validation & adversarial hardening tests (Tasks 1-5)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from cctv_forensics.api.routes.verification import verify_evidence_endpoint
from cctv_forensics.database.models import Case, EvidenceManifest, EvidenceObject, FrameHash, StreamMetadata
from cctv_forensics.m1_ingest import demuxer as demuxer_module
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.demuxer import (
    decode_with_tier,
    demux_and_decode_video,
    extract_packet_info,
)
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.format_probe import probe_video_stream
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m1_ingest.vendor_sandbox import VendorSandboxConverter
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.m2_integrity.trust import enroll_signer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _downloads_accessible(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def _run_isolated_intake(
    source: Path,
    evidence_id: str,
    tmp_path: Path,
    monkeypatch,
    temp_db_session,
    test_signer,
    *,
    video_stream_index: int | None = None,
):
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    working_dir = tmp_path / "derived" / "working"
    monkeypatch.setattr(
        intake_module,
        "create_lossless_working_copy",
        lambda path, eid, expected_sha256=None, **kwargs: create_lossless_working_copy(
            path, eid, output_dir=working_dir, expected_sha256=expected_sha256, **kwargs
        ),
    )

    case_id = f"CASE-{evidence_id}"
    if temp_db_session.query(Case).filter_by(id=case_id).first() is None:
        temp_db_session.add(Case(id=case_id, title=case_id, description="M1 recovery", investigator_name="M1 test"))
        temp_db_session.commit()
    enroll_signer(temp_db_session, test_signer.public_key_pem, "M1 test")

    kwargs = {}
    if video_stream_index is not None:
        kwargs["video_stream_index"] = video_stream_index

    return intake_module.IntakeService(
        temp_db_session,
        worm_storage=LocalSimulatedWORM(tmp_path / "stored"),
    ).process_evidence_intake(
        case_id=case_id,
        evidence_id=evidence_id,
        source_path=source,
        investigator_name="M1 test",
        signer=test_signer,
        **kwargs,
    )


def _assert_m2_verified(evidence_id: str, db_session) -> None:
    verify_result = verify_evidence_endpoint(evidence_id, db_session)
    integrity_failures = [
        item for item in verify_result.get("all_failures", [])
        if item.get("failure_type") in {
            "FILE_HASH_MISMATCH",
            "PACKET_MISMATCH",
            "CHAIN_MISMATCH",
            "MANIFEST_SIGNATURE_INVALID",
            "SIGNER_NOT_TRUSTED",
        }
    ]
    assert not integrity_failures, f"M2 integrity failed: {verify_result}"


# ---------------------------------------------------------------------------
# Task 1: Raw H.264 downloads validation
# ---------------------------------------------------------------------------

RAW_H264_DOWNLOAD_CASES = [
    pytest.param(
        r"sample_media",
        300,
        {"I": 2, "B": 222, "P": 76},
        id="bbb_raw_h264",
    ),
    pytest.param(
        r"sample_media",
        300,
        {"I": 2, "B": 222, "P": 76},
        id="jellyfish_raw_h264",
    ),
    pytest.param(
        r"sample_media",
        597,
        {"I": 3, "B": 444, "P": 150},
        id="tsu_raw_h264",
    ),
]


@pytest.mark.parametrize("file_path,expected_frames,expected_pict_dist", RAW_H264_DOWNLOAD_CASES)
def test_downloads_raw_h264_end_to_end(
    file_path, expected_frames, expected_pict_dist, tmp_path, monkeypatch, temp_db_session, test_signer
):
    """Task 1: validate raw Annex-B H.264 with B-frames through M1/M2 and FFV1 parity."""
    source = Path(file_path)
    if not _downloads_accessible(source):
        pytest.skip(f"Owner Downloads file not accessible in current execution context: {source}")

    sha_before = _sha256_file(source)
    assessment = classify_evidence_format(source, expected_sha256=sha_before)
    assert assessment["status"] == "SUPPORTED_CANDIDATE"
    assert assessment["format_id"] == "RAW_H264"
    assert assessment["recognition_method"] == "annex_b_h264_nal_structure"

    # Verify I/P/B distribution independently via ffprobe
    frm_probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_frames", "-show_entries", "frame=pict_type", "-of", "json", str(source),
            ],
            text=True,
        )
    )["frames"]
    dist: dict[str, int] = {}
    for fr in frm_probe:
        t = fr.get("pict_type", "?")
        dist[t] = dist.get(t, 0) + 1
    assert dist == expected_pict_dist

    # Verify display-order demux binds exact source bytes per frame
    demuxed = demux_and_decode_video(source, expected_sha256=sha_before, retain_frame_pixels=False)
    assert len(demuxed) == expected_frames
    assert {f.pts_kind for f in demuxed} == {"synthetic_frame_ordinal"}
    assert [f.pts for f in demuxed] == list(range(expected_frames))
    assert len({f.packet_offset for f in demuxed}) == expected_frames
    src_bytes = source.read_bytes()
    for f in demuxed:
        assert f.packet_offset is not None and f.packet_size > 0
        expected_pkt = hashlib.sha256(src_bytes[f.packet_offset : f.packet_offset + f.packet_size]).hexdigest()
        assert f.packet_hash == expected_pkt

    eid = f"DL-RAWH264-{source.stem}"[:48]
    res = _run_isolated_intake(source, eid, tmp_path / eid, monkeypatch, temp_db_session, test_signer)
    assert res["total_frames"] == expected_frames
    assert res["file_sha256"] == sha_before
    assert _sha256_file(source) == sha_before

    stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=eid).one()
    frame_rows = (
        temp_db_session.query(FrameHash)
        .filter_by(evidence_id=eid)
        .order_by(FrameHash.frame_index.asc())
        .all()
    )
    assert len(frame_rows) == expected_frames
    raw = json.loads(stream.raw_metadata_json)
    fa = raw["cctv_forensics_format_assessment"]
    assert fa["status"] == "SUPPORTED"
    assert fa["format_id"] == "RAW_H264"
    assert fa["observed_codec"] == "h264"
    assert fa["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
    assert fa["presentation_timing"]["classification"] == "derived/assumed"
    assert fa["presentation_timing"]["source"] == "assumed"
    assert fa["presentation_timing"]["recorded_timestamp"] is False
    assert fa["recording_time"]["status"] == "UNKNOWN"

    _assert_m2_verified(eid, temp_db_session)

    working_frames = demux_and_decode_video(Path(res["working_copy_path"]), retain_frame_pixels=False)
    assert len(working_frames) == expected_frames
    assert [wf.decoded_hash for wf in working_frames] == [fr.decoded_hash for fr in frame_rows]
    assert [wf.native_decoded_hash for wf in working_frames] == [df.native_decoded_hash for df in demuxed]


# ---------------------------------------------------------------------------
# Task 2: Native 10-bit HEVC validation (offline + real Downloads sample)
# ---------------------------------------------------------------------------


def _assert_10bit_preservation(source: Path, eid: str, expected_frames: int, expect_hdr10_sei: bool, tmp_path, monkeypatch, temp_db_session, test_signer) -> None:
    sha_before = _sha256_file(source)
    src_frames = demux_and_decode_video(source, expected_sha256=sha_before, retain_frame_pixels=False)
    assert len(src_frames) == expected_frames
    assert {f.native_pix_fmt for f in src_frames} == {"yuv420p10le"}
    assert {f.bit_depth for f in src_frames} == {10}
    assert all(f.native_decoded_hash is not None for f in src_frames)

    res = _run_isolated_intake(source, eid, tmp_path / eid, monkeypatch, temp_db_session, test_signer)
    assert res["total_frames"] == expected_frames
    assert _sha256_file(source) == sha_before

    stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=eid).one()
    frame_rows = (
        temp_db_session.query(FrameHash)
        .filter_by(evidence_id=eid)
        .order_by(FrameHash.frame_index.asc())
        .all()
    )
    raw = json.loads(stream.raw_metadata_json)
    fa = raw["cctv_forensics_format_assessment"]
    np_pres = fa["native_pixel_preservation"]
    assert np_pres["decoded_native_formats"] == ["yuv420p10le"]
    assert np_pres["decoded_native_bit_depths"] == [10]
    assert np_pres["native_plane_hashes_computed"] is True

    wv = np_pres["working_copy_video_preservation"]
    assert wv["native_pix_fmt_preserved"] is True
    assert wv["bit_depth_preserved"] is True
    assert wv["color_metadata_preserved"] is True
    assert wv["source"]["pix_fmt"] == "yuv420p10le"
    assert wv["derived"]["pix_fmt"] == "yuv420p10le"
    assert wv["derived"]["bits_per_raw_sample"] == "10"
    assert wv["derived"]["color_range"] == "tv"
    assert wv["derived"]["color_space"] == "bt2020nc"
    assert wv["derived"]["color_primaries"] == "bt2020"
    assert wv["derived"]["color_transfer"] == "smpte2084"
    if expect_hdr10_sei:
        assert wv["hdr_metadata_preserved"] is True
        assert "Mastering display metadata" in wv["derived"]["side_data_types"]
        assert "Content light level metadata" in wv["derived"]["side_data_types"]

    _assert_m2_verified(eid, temp_db_session)

    # Native 10-bit plane parity (not just BGR24!)
    working_frames = demux_and_decode_video(Path(res["working_copy_path"]), retain_frame_pixels=False)
    assert len(working_frames) == expected_frames
    assert {wf.native_pix_fmt for wf in working_frames} == {"yuv420p10le"}
    assert {wf.bit_depth for wf in working_frames} == {10}
    assert [wf.native_decoded_hash for wf in working_frames] == [sf.native_decoded_hash for sf in src_frames]
    assert [wf.decoded_hash for wf in working_frames] == [fr.decoded_hash for fr in frame_rows]


def test_offline_native_10bit_hevc_preservation(tmp_path, monkeypatch, temp_db_session, test_signer):
    """Task 2 (offline): verify 10-bit yuv420p10le native plane hashes and BT.2020/PQ color tags through FFV1."""
    sample_10bit = tmp_path / "synthetic_10bit_bt2020.hevc"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=0.32",
            "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
            "-color_range", "tv", "-color_primaries", "bt2020",
            "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
            "-x265-params", "log-level=error:bframes=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,500):max-cll=1000,400",
            str(sample_10bit),
        ],
        check=True,
        capture_output=True,
    )
    _assert_10bit_preservation(
        sample_10bit,
        "OFFLINE-10BIT-HDR10",
        8,
        True,
        tmp_path,
        monkeypatch,
        temp_db_session,
        test_signer,
    )


def test_downloads_bear_10bit_hdr10_hevc_preservation(tmp_path, monkeypatch, temp_db_session, test_signer):
    """Task 2 (owner sample): native 10-bit plane hash parity, colorimetry, and HDR10 metadata on bear HDR10."""
    hdr = Path(r"sample_media")
    if not _downloads_accessible(hdr):
        pytest.skip(f"Owner Downloads file not accessible in current execution context: {hdr}")
    _assert_10bit_preservation(
        hdr,
        "DL-BEAR-10BIT-HDR10",
        82,
        True,
        tmp_path,
        monkeypatch,
        temp_db_session,
        test_signer,
    )


# ---------------------------------------------------------------------------
# Task 3: Adversarial hardening tests (always run offline)
# ---------------------------------------------------------------------------


def test_adversarial_edit_list_rejects_coincidental_or_corrupt_discard_counts(tmp_path, monkeypatch):
    """Task 3: discard count == (nb_frames - nb_read_frames) is NOT enough if discard packet decoded or stream mismatches."""
    sample = tmp_path / "adversarial_edit.mp4"
    sample.write_bytes(b"\x00" * 64)

    class _Proc:
        def __init__(self, payload: dict):
            self.stdout = json.dumps(payload)
            self.returncode = 0

    # Case 1: Discard packet ('KD_' at pos=100,size=15) actually appears in decoded frames while real packet pos=1020 dropped!
    def fake_decoded_discard(cmd, **_kwargs):
        s = " ".join(cmd)
        if "-count_frames" in s:
            return _Proc({
                "streams": [{
                    "index": 0, "codec_type": "video", "codec_name": "hevc",
                    "width": 640, "height": 480, "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
                    "nb_frames": "4", "nb_read_frames": "3",
                }],
                "format": {"duration": "0.16", "bit_rate": "50000", "tags": {}},
            })
        if "-show_packets" in s:
            return _Proc({"packets": [
                {"stream_index": 0, "flags": "KD_", "pos": "100", "size": "15"},
                {"stream_index": 0, "flags": "K__", "pos": "1000", "size": "20"},
                {"stream_index": 0, "flags": "___", "pos": "1020", "size": "20"},
                {"stream_index": 0, "flags": "___", "pos": "1040", "size": "20"},
            ]})
        return _Proc({"frames": [
            {"stream_index": 0, "pkt_pos": "100", "pkt_size": "15"},
            {"stream_index": 0, "pkt_pos": "1000", "pkt_size": "20"},
            {"stream_index": 0, "pkt_pos": "1040", "pkt_size": "20"},
        ]})

    monkeypatch.setattr(subprocess, "run", fake_decoded_discard)
    p1 = probe_video_stream(sample)
    assert p1["total_frames"] == 4
    assert p1["frame_count_source"] == "nb_frames"

    # Case 2: Wrong stream_index returned by packet probe or missing pkt_pos
    def fake_wrong_stream(cmd, **_kwargs):
        s = " ".join(cmd)
        if "-count_frames" in s:
            return _Proc({
                "streams": [{
                    "index": 1, "codec_type": "video", "codec_name": "h264",
                    "width": 352, "height": 288, "r_frame_rate": "12/1", "avg_frame_rate": "12/1",
                    "nb_frames": "4", "nb_read_frames": "3",
                }],
                "format": {"duration": "0.33", "bit_rate": "50000", "tags": {}},
            })
        if "-show_packets" in s:
            return _Proc({"packets": [
                {"stream_index": 0, "flags": "KD_", "pos": "100", "size": "15"},
                {"stream_index": 1, "flags": "K__", "pos": "1000", "size": "20"},
                {"stream_index": 1, "flags": "___", "pos": "1020", "size": "20"},
                {"stream_index": 1, "flags": "___", "pos": "1040", "size": "20"},
            ]})
        return _Proc({"frames": []})

    monkeypatch.setattr(subprocess, "run", fake_wrong_stream)
    p2 = probe_video_stream(sample)
    assert p2["total_frames"] == 4
    assert p2["frame_count_source"] == "nb_frames"

    # Case 3: Missing pos/size on packet must refuse reconciliation
    def fake_missing_pos(cmd, **_kwargs):
        s = " ".join(cmd)
        if "-count_frames" in s:
            return _Proc({
                "streams": [{
                    "index": 0, "codec_type": "video", "codec_name": "h264",
                    "width": 640, "height": 480, "r_frame_rate": "25/1", "avg_frame_rate": "25/1",
                    "nb_frames": "3", "nb_read_frames": "2",
                }],
                "format": {"duration": "0.12", "bit_rate": "50000", "tags": {}},
            })
        if "-show_packets" in s:
            return _Proc({"packets": [
                {"stream_index": 0, "flags": "KD_", "size": "15"},
                {"stream_index": 0, "flags": "K__", "pos": "100", "size": "20"},
                {"stream_index": 0, "flags": "___", "pos": "120", "size": "20"},
            ]})
        return _Proc({"frames": [
            {"stream_index": 0, "pkt_pos": "100", "pkt_size": "20"},
            {"stream_index": 0, "pkt_pos": "120", "pkt_size": "20"},
        ]})

    monkeypatch.setattr(subprocess, "run", fake_missing_pos)
    p3 = probe_video_stream(sample)
    assert p3["total_frames"] == 3
    assert p3["frame_count_source"] == "nb_frames"


def test_adversarial_incorrect_declared_frame_counts_fail_closed(tmp_path, monkeypatch, temp_db_session):
    """Task 3: both inflated and under-declared container frame counts must fail closed before WORM storage."""
    src_mp4 = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / "mp4_edit_list.mp4"
    src_sha = _sha256_file(src_mp4)
    real_probe = probe_video_stream(src_mp4)

    class _NoStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("Incorrect frame count reached WORM storage")

    for wrong_count in (real_probe["total_frames"] + 5, max(1, real_probe["total_frames"] - 5)):
        def fake_probe(path, expected_sha256=None, **_kwargs):
            data = probe_video_stream(path, expected_sha256=expected_sha256)
            data["total_frames"] = wrong_count
            return data

        monkeypatch.setattr(intake_module, "probe_video_stream", fake_probe)
        storage = _NoStore()
        service = intake_module.IntakeService(temp_db_session, worm_storage=storage)
        with pytest.raises(ValueError, match="Decoded frame count differs from the probed stream frame count"):
            service.process_evidence_intake(
                case_id="ADV-FRAMECOUNT",
                evidence_id=f"ADV-FC-{wrong_count}",
                source_path=src_mp4,
                investigator_name="Adv test",
            )
        assert storage.called is False
    assert _sha256_file(src_mp4) == src_sha


def test_adversarial_packet_binding_conflicts_fail_closed(tmp_path, monkeypatch):
    """Task 3: missing pos/size, duplicate packet offsets, and multi-frame-to-one-packet collisions fail closed."""
    avi_src = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / "resolution_1280x720.mp4"
    sample = tmp_path / "bframes_test.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(avi_src), "-frames:v", "6", "-c:v", "libx264", "-bf", "2", "-an", str(sample)],
        check=True,
        capture_output=True,
    )
    sha = _sha256_file(sample)
    orig_packets = extract_packet_info(sample)
    orig_mappings = demuxer_module._extract_decoded_frame_packet_mappings(sample)
    assert len(orig_packets) == 6 and orig_mappings is not None and len(orig_mappings) == 6

    # 1. Multiple decoded frames mapped to the exact same source packet
    dup_mappings = [orig_mappings[0], orig_mappings[0], *orig_mappings[2:]]
    monkeypatch.setattr(demuxer_module, "_extract_decoded_frame_packet_mappings", lambda *_a, **_k: dup_mappings)
    monkeypatch.setattr(
        demuxer_module,
        "extract_packet_info",
        lambda *_a, **_k: [{**p, "pts": None} for p in orig_packets],
    )
    with pytest.raises(ValueError, match="unambiguous|conflicting|duplicate"):
        demuxer_module._demux_with_pyav(sample, expected_sha256=sha)
    with pytest.raises(ValueError, match="unambiguous|conflicting|duplicate"):
        demuxer_module._demux_with_ffmpeg_cv(sample, expected_sha256=sha)

    # 2. Duplicate packet offsets in extract_packet_info
    monkeypatch.setattr(demuxer_module, "_extract_decoded_frame_packet_mappings", lambda *_a, **_k: orig_mappings)
    dup_pkts = [{**orig_packets[0], "pts": None}, {**orig_packets[0], "pts": None}, *[{**p, "pts": None} for p in orig_packets[2:]]]
    monkeypatch.setattr(demuxer_module, "extract_packet_info", lambda *_a, **_k: dup_pkts)
    with pytest.raises(ValueError, match="unambiguous|conflicting|duplicate"):
        demuxer_module._demux_with_pyav(sample, expected_sha256=sha)
    with pytest.raises(ValueError, match="unambiguous|conflicting|duplicate"):
        demuxer_module._demux_with_ffmpeg_cv(sample, expected_sha256=sha)

    # 3. Missing pos / non-positive size / conflicting size
    bad_size_pkts = [{**orig_packets[0], "pts": None, "size": "0"}, *[{**p, "pts": None} for p in orig_packets[1:]]]
    monkeypatch.setattr(demuxer_module, "extract_packet_info", lambda *_a, **_k: bad_size_pkts)
    with pytest.raises(ValueError):
        demuxer_module._demux_with_pyav(sample, expected_sha256=sha)
    with pytest.raises(ValueError):
        demuxer_module._demux_with_ffmpeg_cv(sample, expected_sha256=sha)


def test_adversarial_raw_h264_hevc_classification_ambiguity_fails_closed(tmp_path):
    """Task 3: Annex-B stream claiming both H.264 SPS/PPS and HEVC VPS/SPS/PPS must reject as ambiguous."""
    hybrid = (
        b"\x00\x00\x00\x01\x40\x01\x0c\x01"  # HEVC VPS (32)
        b"\x00\x00\x00\x01\x42\x01\x01\x60"  # HEVC SPS (33)
        b"\x00\x00\x00\x01\x44\x01\xc1\x73"  # HEVC PPS (34)
        b"\x00\x00\x00\x01\x67\x64\x00\x28"  # H.264 SPS (7)
        b"\x00\x00\x00\x01\x68\xee\x3c\x80"  # H.264 PPS (8)
        b"\x00\x00\x00\x01\x26\x01\xaf\x00"  # IDR slice
    )
    p = tmp_path / "ambiguous_hybrid.bin"
    p.write_bytes(hybrid)
    assessment = classify_evidence_format(p, expected_sha256=_sha256_file(p))
    assert assessment["status"] == "MALFORMED_OR_CORRUPT"
    assert assessment["format_id"] == "ANNEX_B_AMBIGUOUS"


# ---------------------------------------------------------------------------
# Task 4: Multi-video-stream MP4 deterministic explicit stream selection
# ---------------------------------------------------------------------------


def test_multistream_mp4_stream_specific_counts_and_explicit_selection(tmp_path, monkeypatch, temp_db_session, test_signer):
    """Task 4: default multi-video fails closed; explicit video_stream_index selects deterministically without silent discard."""
    fixture = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / "main_sub_streams.mp4"
    sha_before = _sha256_file(fixture)

    # 1. Stream-specific packet counting & probing
    p0 = probe_video_stream(fixture, expected_sha256=sha_before, video_stream_index=0)
    p1 = probe_video_stream(fixture, expected_sha256=sha_before, video_stream_index=1)
    assert (p0["width"], p0["height"], p0["total_frames"]) == (1280, 720, 30)
    assert (p1["width"], p1["height"], p1["total_frames"]) == (352, 288, 15)
    assert p0["video_stream_count"] == 2 and p1["video_stream_count"] == 2
    assert len(extract_packet_info(fixture, video_stream_index=0)) == 30
    assert len(extract_packet_info(fixture, video_stream_index=1)) == 15

    # Invalid stream index rejects before storage
    with pytest.raises(ValueError, match="Requested video stream index 99"):
        intake_module.IntakeService(temp_db_session, LocalSimulatedWORM(tmp_path / "nostore")).process_evidence_intake(
            case_id="CASE-BAD-IDX",
            evidence_id="MS-BAD-IDX",
            source_path=fixture,
            investigator_name="M1 test",
            video_stream_index=99,
        )

    # 2. Explicit selection of main (0) and sub (1) stream both preserve identity, provenance, omitted inventory, M2 & FFV1 parity
    for stream_idx, exp_w, exp_h, exp_frames in [(0, 1280, 720, 30), (1, 352, 288, 15)]:
        eid = f"MS-STREAM-{stream_idx}"
        res = _run_isolated_intake(
            fixture, eid, tmp_path / eid, monkeypatch, temp_db_session, test_signer,
            video_stream_index=stream_idx,
        )
        assert res["total_frames"] == exp_frames
        assert _sha256_file(fixture) == sha_before

        stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=eid).one()
        assert (stream.width, stream.height, stream.total_frames) == (exp_w, exp_h, exp_frames)
        raw = json.loads(stream.raw_metadata_json)
        fa = raw["cctv_forensics_format_assessment"]
        ms = fa["multi_stream_selection"]
        assert ms["policy"] == "EXPLICIT_STREAM_INDEX_ONLY"
        assert ms["video_stream_count"] == 2
        assert ms["selected_video_stream"]["index"] == stream_idx
        assert len(ms["omitted_video_streams"]) == 1
        assert ms["omitted_video_streams"][0]["index"] == (1 - stream_idx)
        assert res["working_copy_metadata"]["selected_video_stream_index"] == stream_idx
        assert any(
            u.get("codec_type") == "video" and u.get("index") == (1 - stream_idx)
            for u in res["working_copy_metadata"]["unmapped_source_streams"]
        )

        _assert_m2_verified(eid, temp_db_session)

        expected_demux = demux_and_decode_video(fixture, expected_sha256=sha_before, video_stream_index=stream_idx, retain_frame_pixels=False)
        working_demux = demux_and_decode_video(Path(res["working_copy_path"]), retain_frame_pixels=False)
        assert [wf.decoded_hash for wf in working_demux] == [ef.decoded_hash for ef in expected_demux]


# ---------------------------------------------------------------------------
# Task 5: Decode tiers audit guardrails
# ---------------------------------------------------------------------------


def test_remaining_decode_tiers_fail_closed_without_fabrication(tmp_path):
    """Task 5: Tier B (reconstructed timestamps), Tier C (vendor sandbox), and Tier D stay fail-closed."""
    for tier in ("B", "C", "D"):
        with pytest.raises(NotImplementedError):
            decode_with_tier(tier, "unopened-evidence.mp4")
    with pytest.raises(NotImplementedError, match="Tier C"):
        VendorSandboxConverter.convert_in_sandbox("vendor.dav", tmp_path / "out")
