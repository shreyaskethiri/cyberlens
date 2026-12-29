"""M1 ingestion & normalization completion tests: offline synthetic coverage + Downloads validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from cctv_forensics.api.routes.verification import verify_evidence_endpoint
from cctv_forensics.database.models import Case, EvidenceManifest, EvidenceObject, FrameHash, StreamMetadata
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video, extract_packet_info
from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.format_probe import probe_video_stream
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.m2_integrity.trust import enroll_signer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_isolated_intake(
    source: Path,
    evidence_id: str,
    tmp_path: Path,
    monkeypatch,
    temp_db_session,
    test_signer,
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
        temp_db_session.add(Case(id=case_id, title=case_id, description="M1 validation", investigator_name="M1 test"))
        temp_db_session.commit()

    return intake_module.IntakeService(
        temp_db_session,
        worm_storage=LocalSimulatedWORM(tmp_path / "stored"),
    ).process_evidence_intake(
        case_id=case_id,
        evidence_id=evidence_id,
        source_path=source,
        investigator_name="M1 test",
        signer=test_signer,
    )


def _downloads_accessible(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def test_offline_avi_h264_bframes_and_mpeg4_distinction(tmp_path, monkeypatch, temp_db_session, test_signer):
    """Verify B-frame H.264 AVI display-order packet binding and MPEG-4 codec distinction offline."""
    src_mp4 = (
        Path(__file__).parent / "fixtures" / "track_a_generated_v2" / "resolution_1280x720.mp4"
    )
    h264_avi = tmp_path / "sample_bframes_h264.avi"
    mpeg4_avi = tmp_path / "sample_mpeg4.avi"

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src_mp4), "-frames:v", "12",
            "-c:v", "libx264", "-bf", "2", "-an", str(h264_avi),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src_mp4), "-frames:v", "12",
            "-c:v", "mpeg4", "-an", str(mpeg4_avi),
        ],
        check=True,
        capture_output=True,
    )

    # 1. H.264 AVI with B-frames and no container PTS binds exact raw bytes per decoded frame.
    h264_sha = sha256_file(h264_avi)
    decoded_h264 = demux_and_decode_video(h264_avi, expected_sha256=h264_sha)
    assert len(decoded_h264) == 12
    assert {f.pts_kind for f in decoded_h264} == {"synthetic_frame_ordinal"}
    assert [f.pts for f in decoded_h264] == list(range(12))
    raw_bytes = h264_avi.read_bytes()
    for f in decoded_h264:
        assert f.packet_offset is not None and f.packet_size > 0
        expected_pkt_hash = hashlib.sha256(
            raw_bytes[f.packet_offset : f.packet_offset + f.packet_size]
        ).hexdigest()
        assert f.packet_hash == expected_pkt_hash
    # Confirm packet offsets were NOT simply sequential DTS order if B-frames reordered
    assert len({f.packet_offset for f in decoded_h264}) == 12

    res_h264 = _run_isolated_intake(
        h264_avi, "OFFLINE-H264-AVI", tmp_path / "h264_avi_run", monkeypatch, temp_db_session, test_signer
    )
    assert res_h264["total_frames"] == 12
    working_h264 = demux_and_decode_video(Path(res_h264["working_copy_path"]))
    assert [f.decoded_hash for f in working_h264] == [f.decoded_hash for f in decoded_h264]
    stream_h264 = temp_db_session.query(StreamMetadata).filter_by(evidence_id="OFFLINE-H264-AVI").one()
    raw_h264 = json.loads(stream_h264.raw_metadata_json)
    assert raw_h264["cctv_forensics_format_assessment"]["observed_codec"] == "h264"
    assert raw_h264["cctv_forensics_format_assessment"]["format_id"] == "AVI"
    assert raw_h264["cctv_forensics_format_assessment"]["presentation_timing"]["kind"] == "synthetic_frame_ordinal"

    # 2. MPEG-4 AVI stays classified as mpeg4 — NEVER h264 or hevc.
    res_mpeg4 = _run_isolated_intake(
        mpeg4_avi, "OFFLINE-MPEG4-AVI", tmp_path / "mpeg4_avi_run", monkeypatch, temp_db_session, test_signer
    )
    assert res_mpeg4["total_frames"] == 12
    stream_mpeg4 = temp_db_session.query(StreamMetadata).filter_by(evidence_id="OFFLINE-MPEG4-AVI").one()
    raw_mpeg4 = json.loads(stream_mpeg4.raw_metadata_json)
    assert raw_mpeg4["cctv_forensics_format_assessment"]["observed_codec"] == "mpeg4"
    assert raw_mpeg4["cctv_forensics_format_assessment"]["observed_codec"] not in {"h264", "hevc"}


def test_offline_edit_list_probe_reconciliation_and_tamper_rejection(tmp_path, monkeypatch):
    """Verify edit-list discard packets reconcile exact nb_read_frames while true frame drops stay strict."""
    sample = tmp_path / "edit.mp4"
    sample.write_bytes(b"\x00" * 64)

    class _Proc:
        def __init__(self, stdout: str):
            self.stdout = stdout
            self.returncode = 0

    packet_rows = [
        {"stream_index": 0, "flags": "KD_" if i == 0 else "_D_", "pos": str(100 + i * 20), "size": "15"}
        for i in range(4)
    ] + [
        {"stream_index": 0, "flags": "K__", "pos": str(1000 + i * 20), "size": "18"}
        for i in range(6)
    ]
    frame_rows = [
        {"stream_index": 0, "pkt_pos": str(1000 + i * 20), "pkt_size": "18"}
        for i in range(6)
    ]

    def fake_run(cmd, **_kwargs):
        cmd_str = " ".join(cmd)
        if "-count_frames" in cmd_str:
            return _Proc(json.dumps({
                "streams": [{
                    "index": 0, "codec_type": "video", "codec_name": "hevc",
                    "width": 1920, "height": 1080, "r_frame_rate": "30/1",
                    "avg_frame_rate": "30/1", "nb_frames": "10", "nb_read_frames": "6",
                }],
                "format": {"duration": "0.33", "bit_rate": "100000", "tags": {}},
            }))
        if "-show_packets" in cmd_str:
            return _Proc(json.dumps({"packets": packet_rows}))
        return _Proc(json.dumps({"frames": frame_rows}))

    monkeypatch.setattr(subprocess, "run", fake_run)
    probe = probe_video_stream(sample)
    assert probe["total_frames"] == 6
    assert probe["declared_nb_frames"] == 10
    assert probe["edit_list_discard_packet_count"] == 4
    assert probe["frame_count_source"] == "nb_read_frames_edit_list_adjusted"

    # Now simulate corrupt drop: nb_frames=10, nb_read_frames=4, only 4 discard packets -> MUST stay 10!
    def fake_run_corrupt(cmd, **_kwargs):
        cmd_str = " ".join(cmd)
        if "-count_frames" in cmd_str:
            return _Proc(json.dumps({
                "streams": [{
                    "index": 0, "codec_type": "video", "codec_name": "hevc",
                    "width": 1920, "height": 1080, "r_frame_rate": "30/1",
                    "avg_frame_rate": "30/1", "nb_frames": "10", "nb_read_frames": "4",
                }],
                "format": {"duration": "0.33", "bit_rate": "100000", "tags": {}},
            }))
        if "-show_packets" in cmd_str:
            return _Proc(json.dumps({"packets": packet_rows}))
        return _Proc(json.dumps({"frames": frame_rows[:4]}))

    monkeypatch.setattr(subprocess, "run", fake_run_corrupt)
    corrupt_probe = probe_video_stream(sample)
    assert corrupt_probe["total_frames"] == 10
    assert corrupt_probe["frame_count_source"] == "nb_frames"


def test_offline_headerless_hevc_nal_fails_closed(tmp_path):
    """Verify a raw Annex-B stream without parameter sets cannot be promoted."""
    payload = b"\x00\x00\x00\x01\x02\x01\xd0\x11\x22\x33"
    p = tmp_path / "headerless.hevc"
    p.write_bytes(payload)
    assessment = classify_evidence_format(p, expected_sha256=sha256_file(p))
    assert assessment["status"] == "MALFORMED_OR_CORRUPT"


H265_MP4_FILES = [
    r"sample_media",
    r"sample_media",
    r"sample_media",
]

AVI_H264_FILES = [
    r"sample_media",
    r"sample_media",
    r"sample_media",
]

AVI_MPEG4_FILES = [
    r"sample_media",
    r"sample_media",
    r"sample_media",
]

RAW_HEVC_FILES = [
    r"sample_media",
    r"sample_media",
    r"sample_media",
]


@pytest.mark.parametrize(
    "file_path,expected_format_id,expected_codec",
    [
        *[(p, "ISO_BMFF", "hevc") for p in H265_MP4_FILES],
        *[(p, "AVI", "h264") for p in AVI_H264_FILES],
        *[(p, "AVI", "mpeg4") for p in AVI_MPEG4_FILES],
        *[(p, "RAW_HEVC", "hevc") for p in RAW_HEVC_FILES],
    ],
)
def test_downloads_footage_m1_end_to_end_completion(
    file_path, expected_format_id, expected_codec, tmp_path, monkeypatch, temp_db_session, test_signer
):
    """End-to-end M1 validation on owner's verified Downloads footage when accessible outside sandbox."""
    source = Path(file_path)
    if not _downloads_accessible(source):
        pytest.skip(f"Owner Downloads file not accessible in current execution context: {source}")

    sha_before = sha256_file(source)
    eid = f"DL-{expected_format_id}-{source.stem}".replace(".", "_")[:48]
    run_dir = tmp_path / eid

    enroll_signer(temp_db_session, test_signer.public_key_pem, "M1 test")
    res = _run_isolated_intake(source, eid, run_dir, monkeypatch, temp_db_session, test_signer)

    assert sha256_file(source) == sha_before
    assert res["file_sha256"] == sha_before
    assert res["total_frames"] > 0
    assert Path(res["storage_path"]).is_file()
    assert sha256_file(res["storage_path"]) == sha_before
    assert Path(res["working_copy_path"]).is_file()
    assert res["working_copy_metadata"]["status"] == "COMPLETE_VERIFIED"
    assert res["working_copy_metadata"]["video_frames_processed"] == res["total_frames"]

    evidence = temp_db_session.query(EvidenceObject).filter_by(id=eid).one()
    stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=eid).one()
    manifest = temp_db_session.query(EvidenceManifest).filter_by(evidence_id=eid).one()
    frame_rows = (
        temp_db_session.query(FrameHash)
        .filter_by(evidence_id=eid)
        .order_by(FrameHash.frame_index.asc())
        .all()
    )
    assert len(frame_rows) == res["total_frames"]
    assert stream.codec_name == expected_codec

    raw = json.loads(stream.raw_metadata_json)
    assessment = raw["cctv_forensics_format_assessment"]
    assert assessment["status"] == "SUPPORTED"
    assert assessment["format_id"] == expected_format_id
    assert assessment["observed_codec"] == expected_codec
    if expected_codec == "mpeg4":
        assert assessment["observed_codec"] not in {"h264", "hevc"}

    if expected_format_id == "RAW_HEVC":
        assert assessment["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
        assert assessment["presentation_timing"]["classification"] == "derived/assumed"
        assert assessment["presentation_timing"]["source"] == "assumed"
        assert assessment["recording_time"]["status"] == "UNKNOWN"
    elif expected_format_id == "AVI":
        source_pkts = extract_packet_info(source)
        has_container_pts = any(pkt.get("pts") not in (None, "N/A") for pkt in source_pkts)
        if has_container_pts:
            assert assessment["presentation_timing"]["kind"] == "container_pts"
            assert assessment["presentation_timing"]["classification"] == "observed"
        else:
            assert assessment["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
            assert assessment["presentation_timing"]["classification"] == "derived/assumed"
            assert assessment["presentation_timing"]["source"] == "assumed"
    else:
        assert assessment["presentation_timing"]["kind"] == "container_pts"
        assert assessment["presentation_timing"]["classification"] == "observed"

    # M2 verification across file digest, packet ranges, hash chain, Merkle root, and manifest signature
    verify_result = verify_evidence_endpoint(eid, temp_db_session)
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
    assert not integrity_failures, f"M2 cryptographic integrity failed for {source.name}: {verify_result}"

    # C2 decoded frame-by-frame pixel hash parity against lossless FFV1 MKV
    working_frames = demux_and_decode_video(Path(res["working_copy_path"]), retain_frame_pixels=False)
    assert len(working_frames) == len(frame_rows)
    assert [wf.decoded_hash for wf in working_frames] == [fr.decoded_hash for fr in frame_rows]


def test_downloads_corrupt_single_nal_hevc_fails_closed(tmp_path):
    """Confirm the headerless single-NAL 10-bit HEVC test artifact in Downloads still fails closed."""
    bad = Path(r"sample_media")
    if not _downloads_accessible(bad):
        pytest.skip("Owner Downloads file not accessible in current execution context")
    sha_before = sha256_file(bad)
    assessment = classify_evidence_format(bad, expected_sha256=sha_before)
    assert assessment["status"] == "MALFORMED_OR_CORRUPT"
    assert sha256_file(bad) == sha_before
