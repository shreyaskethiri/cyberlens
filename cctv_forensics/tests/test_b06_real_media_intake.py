"""Real-media B-06 acceptance through the M1 service using temp derivatives."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cctv_forensics.database.models import Case, EvidenceObject, EvidenceManifest, FrameHash, StreamMetadata
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m1_ingest import normalizer as normalizer_module
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_ROOT = PROJECT_ROOT / "vendor_samples" / "b06_public_research"
BASELINE = json.loads(
    (PROJECT_ROOT / "reports" / "B06_VERIFIED_DATASET_BASELINE.json").read_text(encoding="utf-8")
)
BASELINE_BY_PATH = {record["relative_path"]: record for record in BASELINE["files"]}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


SUPPORTED_REAL_SAMPLES = [
    pytest.param(
        "dataset_a_dhav/19.25.00-19.25.50[R].dav", "DHAV", "h264", 1,
        id="dav-dhav-h264-audio",
    ),
    pytest.param(
        "dataset_e_axis/signed_test_h264.mp4", "ISO_BMFF", "h264", 1,
        id="mp4-h264",
    ),
    pytest.param(
        "dataset_e_axis/signed_vendor_axis.h264", "RAW_H264", "h264", 1,
        id="axis-raw-h264",
    ),
    pytest.param(
        "dataset_d_forespeed/T1P1-Swann-CH01-20210814-190838-190942-103000000000.avi",
        "AVI", "hevc", 1, id="avi-hevc-audio",
    ),
]


@pytest.mark.parametrize("relative_path,format_id,codec,video_count", SUPPORTED_REAL_SAMPLES)
def test_real_sample_completes_actual_m1_intake_in_isolated_temp_storage(
    relative_path, format_id, codec, video_count, tmp_path, monkeypatch, temp_db_session, test_signer
):
    source = SAMPLE_ROOT / relative_path
    baseline_relative = (Path("vendor_samples") / "b06_public_research" / relative_path).as_posix()
    baseline = BASELINE_BY_PATH[baseline_relative]
    source_hash_before = sha256_file(source)
    assert source_hash_before == baseline["sha256"]

    # Exercise the complete original AVI through intake. The service snapshots
    # it first; the baseline source remains read-only throughout the test.
    intake_name = "misleading-extension.avi" if format_id == "ISO_BMFF" else Path(relative_path).name
    work_source = tmp_path / intake_name
    if format_id == "AVI":
        work_source = source
    else:
        shutil.copyfile(source, work_source)
    intake_input_hash = sha256_file(work_source)
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    working_dir = tmp_path / "derived" / "working"

    def isolated_working_copy(path, evidence_id, expected_sha256=None, **kwargs):
        return create_lossless_working_copy(
            path, evidence_id, output_dir=working_dir, expected_sha256=expected_sha256,
            **kwargs,
        )

    monkeypatch.setattr(intake_module, "create_lossless_working_copy", isolated_working_copy)

    case_id = f"B06-REAL-{format_id}"
    temp_db_session.add(Case(
        id=case_id,
        title=f"B-06 real {format_id} integration",
        description="Disposable local prototype test; no production service used.",
        investigator_name="B-06 test",
    ))
    temp_db_session.commit()

    demux = intake_module.demux_and_decode_video
    demux_observation = {}

    def observe_metadata_only(path, expected_sha256=None, retain_frame_pixels=True):
        demux_observation["retain_frame_pixels"] = retain_frame_pixels
        frames = demux(
            path, expected_sha256=expected_sha256,
            retain_frame_pixels=retain_frame_pixels,
        )
        demux_observation["frame_count"] = len(frames)
        demux_observation["all_pixels_released"] = all(
            frame.frame_ndarray is None for frame in frames
        )
        demux_observation["pts_kinds"] = sorted({frame.pts_kind for frame in frames})
        return frames

    monkeypatch.setattr(intake_module, "demux_and_decode_video", observe_metadata_only)

    result = IntakeService(
        temp_db_session,
        worm_storage=LocalSimulatedWORM(tmp_path / "stored-evidence"),
    ).process_evidence_intake(
        case_id=case_id,
        evidence_id=f"B06-{format_id}-REAL",
        source_path=work_source,
        investigator_name="B-06 test",
        signer=test_signer,
    )

    assert result["file_sha256"] == intake_input_hash
    assert result["total_frames"] > 0
    assert result["total_frames"] == demux_observation["frame_count"]
    expected_pts_kinds = (
        ["synthetic_frame_ordinal"]
        if format_id in {"RAW_H264", "RAW_HEVC", "AVI"}
        else ["container"]
    )
    assert demux_observation == {
        "retain_frame_pixels": False,
        "frame_count": result["total_frames"],
        "all_pixels_released": True,
        "pts_kinds": expected_pts_kinds,
    }
    assert Path(result["storage_path"]).is_file()
    assert sha256_file(result["storage_path"]) == intake_input_hash
    assert Path(result["working_copy_path"]).is_file()
    assert sha256_file(work_source) == intake_input_hash
    assert sha256_file(source) == source_hash_before
    working_copy_metadata = result["working_copy_metadata"]
    assert working_copy_metadata["status"] == "COMPLETE_VERIFIED"
    assert working_copy_metadata["video_frames_processed"] == result["total_frames"]
    assert working_copy_metadata["derived_size_bytes"] == Path(result["working_copy_path"]).stat().st_size
    assert working_copy_metadata["sha256"] == sha256_file(result["working_copy_path"])

    evidence = temp_db_session.query(EvidenceObject).filter_by(id=result["evidence_id"]).one()
    stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=result["evidence_id"]).one()
    manifest = temp_db_session.query(EvidenceManifest).filter_by(evidence_id=result["evidence_id"]).one()
    frame_rows = temp_db_session.query(FrameHash).filter_by(evidence_id=result["evidence_id"]).count()
    raw = json.loads(stream.raw_metadata_json)
    assessment = raw["cctv_forensics_format_assessment"]

    assert evidence.sha256_hash == intake_input_hash
    assert stream.codec_name == codec
    assert sum(item.get("codec_type") == "video" for item in raw["streams"]) == video_count
    assert frame_rows == result["total_frames"]
    assert manifest.total_frames == result["total_frames"]
    signed_snapshot_metadata = json.loads(manifest.snapshot_metadata_json)
    assert signed_snapshot_metadata["derived_working_copy"]["sha256"] == working_copy_metadata["sha256"]
    assert assessment["status"] == "SUPPORTED"
    assert assessment["format_id"] == format_id
    if format_id in {"RAW_H264", "RAW_HEVC"}:
        assert assessment["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
        assert assessment["presentation_timing"]["classification"] == "derived/assumed"
        assert assessment["presentation_timing"]["source"] == "assumed"
        assert assessment["presentation_timing"]["recorded_timestamp"] is False
        assert assessment["presentation_timing"]["embedded_timestamp_observation"]["status"] == "NOT_EXTRACTED"
        assert assessment["presentation_timing"]["time_base"] is None
        assert assessment["presentation_timing"]["start_pts"] is None
        assert "ffprobe_observations" in assessment["presentation_timing"]
        assert demux_observation["pts_kinds"] == ["synthetic_frame_ordinal"]
        assert assessment["recording_time"]["status"] == "UNKNOWN"
        assert assessment["source_nal_metadata"]["derived_copy_carries_original_sei_or_signature_nals"] is False
        assert assessment["source_nal_metadata"]["signature_verification"] == "not performed"
        packet_ranges = json.loads(manifest.packet_ranges_json)
        assert packet_ranges
        assert all(item["timestamp_provenance"]["classification"] == "derived/assumed" for item in packet_ranges)
        assert all(item["timestamp_provenance"]["source"] == "assumed" for item in packet_ranges)
        assert not any(item["timestamp_provenance"]["recorded_timestamp"] for item in packet_ranges)
    elif format_id == "AVI":
        assert assessment["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
        assert assessment["presentation_timing"]["classification"] == "derived/assumed"
        assert assessment["presentation_timing"]["source"] == "assumed"
        assert assessment["presentation_timing"]["recorded_timestamp"] is False
        assert assessment["presentation_timing"]["meaning"].startswith("Synthetic decoded-frame ordinal")
        assert "ffprobe_observations" in assessment["presentation_timing"]
    else:
        assert assessment["presentation_timing"]["meaning"].startswith("Container presentation timestamps")

    if format_id == "DHAV":
        assert assessment["device_recording_timestamp"]["status"] == "NOT_EXTRACTED"
        assert assessment["camera_channel_metadata"]["status"] == "OBSERVED_FIELDS_ONLY"
        assert any(item.get("codec_type") == "audio" and item.get("codec_name") == "pcm_alaw" for item in assessment["observed_streams"])
        assert len(assessment["observed_streams"]) == 2
        assert stream.fps == pytest.approx(15.0)
        assert raw["streams"][1]["r_frame_rate"] == "100/1"
        assert raw["streams"][1]["avg_frame_rate"] == "15/1"
        assert working_copy_metadata["audio_preservation"]["status"] == "VERIFIED_LOSSLESS_PACKET_COPY"
        assert len(working_copy_metadata["audio_preservation"]["source_streams"]) == 1
        assert working_copy_metadata["audio_preservation"]["source_streams"][0]["codec_name"] == "pcm_alaw"
        assert working_copy_metadata["audio_preservation"]["source_streams"][0]["packet_payload_sha256_sequence_digest"] == working_copy_metadata["audio_preservation"]["derived_streams"][0]["packet_payload_sha256_sequence_digest"]
    elif format_id == "AVI":
        assert any(item.get("codec_type") == "audio" for item in assessment["observed_streams"])
        assert working_copy_metadata["video_frames_expected"] == 966
        assert working_copy_metadata["video_frames_processed"] == 966
        assert working_copy_metadata["audio_preservation"]["status"] == "VERIFIED_LOSSLESS_PACKET_COPY"


UNSUPPORTED_REAL_SAMPLES = [
    pytest.param("dataset_b_bosch/video.dxa", NotImplementedError, "DXA_SAMPLE", id="dxa"),
    pytest.param("dataset_c_dynacolor/dynacolor-camera-sample", NotImplementedError, "DYNACOLOR_SAMPLE", id="dynacolor"),
    pytest.param("dataset_f_vgz/sample01.vgz", NotImplementedError, "VGZ_CANDIDATE", id="vgz"),
    pytest.param("dataset_f_vgz/12242108.VVF", NotImplementedError, "VVF_SAMPLE", id="vvf"),
    pytest.param(
        "dataset_f_vgz/DVR20090211090325.AJP",
        NotImplementedError,
        "AJP_SAMPLE_CANDIDATE",
        id="ajp-sample-candidate-unverified-format",
    ),
]


@pytest.mark.parametrize("relative_path,error_type,format_id", UNSUPPORTED_REAL_SAMPLES)
def test_real_unsupported_sample_fails_actual_m1_before_registration(
    relative_path, error_type, format_id, tmp_path, monkeypatch
):
    source = SAMPLE_ROOT / relative_path
    baseline_relative = (Path("vendor_samples") / "b06_public_research" / relative_path).as_posix()
    expected_hash = BASELINE_BY_PATH[baseline_relative]["sha256"]
    original_hash = sha256_file(source)
    assert original_hash == expected_hash
    # Use a standard-looking suffix to prove the real M1 rejection is based on
    # snapshot bytes rather than the vendor sample's original filename.
    work_source = tmp_path / f"misleading-{format_id}.mp4"
    shutil.copyfile(source, work_source)
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")

    class NoPermanentStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("unsupported source reached permanent storage")

    storage = NoPermanentStore()
    with pytest.raises(error_type, match=format_id) as rejection:
        IntakeService(db=None, worm_storage=storage).process_evidence_intake(
            case_id="B06-REAL-NEGATIVE",
            evidence_id=f"B06-NEGATIVE-{format_id}",
            source_path=work_source,
            investigator_name="B-06 test",
        )

    assert f"source_sha256={original_hash}" in str(rejection.value)
    assert "source_size_bytes=" in str(rejection.value)
    assert "no decoder or derivative was created" in str(rejection.value)

    assert not storage.called
    assert sha256_file(work_source) == original_hash
    assert sha256_file(source) == original_hash
    assert not (tmp_path / "staging" / "verified_snapshots").exists() or not any(
        (tmp_path / "staging" / "verified_snapshots").iterdir()
    )
    assert not (tmp_path / "derived").exists()


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"DHAV",
        b"DHAV\x00" * 3,
        b"\x00\x00\x00\x00ftyp",
        # Synthetic RIFF with odd-sized JUNK data and its pad byte between
        # chunks, but no valid AVI header lists. Detection must not imply decode.
        (lambda body: b"RIFF" + len(body).to_bytes(4, "little") + body)(
            b"AVI " + b"JUNK" + (3).to_bytes(4, "little") + b"abc\x00"
            + b"LIST" + (4).to_bytes(4, "little") + b"INFO"
        ),
    ],
)
def test_synthetic_malformed_header_copies_fail_closed_without_storage(payload, tmp_path, monkeypatch):
    sample = tmp_path / "truncated.bin"
    sample.write_bytes(payload)
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")

    class NoPermanentStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("malformed media reached permanent storage")

    storage = NoPermanentStore()
    with pytest.raises(ValueError, match="MALFORMED_OR_CORRUPT"):
        IntakeService(db=None, worm_storage=storage).process_evidence_intake(
            case_id="B06-CORRUPT-COPY",
            evidence_id="B06-CORRUPT-COPY",
            source_path=sample,
            investigator_name="B-06 test",
        )
    assert not storage.called
    assert sha256_file(sample) == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("mutation", ["truncated", "mid_file_byte_flip"])
def test_mutated_real_mp4_copy_does_not_register_against_pristine_intake_hash(
    mutation, tmp_path, monkeypatch
):
    source = SAMPLE_ROOT / "dataset_e_axis" / "signed_test_h264.mp4"
    source_record = BASELINE_BY_PATH[
        "vendor_samples/b06_public_research/dataset_e_axis/signed_test_h264.mp4"
    ]
    original_hash = sha256_file(source)
    assert original_hash == source_record["sha256"]
    pristine = source.read_bytes()
    if mutation == "truncated":
        changed = pristine[:8]
    else:
        changed_bytes = bytearray(pristine)
        changed_bytes[len(changed_bytes) // 2] ^= 0x01
        changed = bytes(changed_bytes)

    candidate = tmp_path / "mutated-evidence.avi"
    candidate.write_bytes(changed)
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")

    class NoPermanentStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("changed evidence reached permanent storage")

    storage = NoPermanentStore()
    sha3 = hashlib.sha3_256(pristine).hexdigest()
    with pytest.raises(OSError, match="registered intake"):
        IntakeService(db=None, worm_storage=storage).process_evidence_intake(
            case_id="B06-REAL-MUTATION",
            evidence_id=f"B06-REAL-MUTATION-{mutation}",
            source_path=candidate,
            investigator_name="B-06 test",
            precomputed_hashes=(original_hash, sha3, len(pristine)),
        )

    assert not storage.called
    assert sha256_file(source) == original_hash
    assert sha256_file(candidate) == hashlib.sha256(changed).hexdigest()
    snapshots = tmp_path / "staging" / "verified_snapshots"
    assert not snapshots.exists() or not any(snapshots.iterdir())


def test_synthetic_normalizer_preserves_multiple_audio_streams_and_refuses_overwrite(test_video_path, tmp_path):
    source = tmp_path / "two_audio.mkv"
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(test_video_path),
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=8000:duration=1",
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-c:v", "ffv1",
        "-c:a", "pcm_alaw", "-shortest", str(source),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    output, report = create_lossless_working_copy(
        source, "two-audio", output_dir=tmp_path / "working", return_metadata=True
    )
    assert report["status"] == "COMPLETE_VERIFIED"
    assert report["audio_preservation"]["status"] == "VERIFIED_LOSSLESS_PACKET_COPY"
    assert len(report["audio_preservation"]["source_streams"]) == 2
    assert [item["codec_name"] for item in report["audio_preservation"]["source_streams"]] == ["pcm_alaw"] * 2
    assert [item["packet_payload_sha256_sequence_digest"] for item in report["audio_preservation"]["source_streams"]] == [
        item["packet_payload_sha256_sequence_digest"]
        for item in report["audio_preservation"]["derived_streams"]
    ]
    before = sha256_file(output)
    with pytest.raises(FileExistsError):
        create_lossless_working_copy(source, "two-audio", output_dir=tmp_path / "working")
    assert sha256_file(output) == before


def test_synthetic_normalizer_reports_video_only_without_fabricating_audio(test_video_path, tmp_path):
    _output, report = create_lossless_working_copy(
        test_video_path, "video-only", output_dir=tmp_path / "working", return_metadata=True
    )
    assert report["audio_preservation"]["status"] == "NO_AUDIO_PRESENT"
    assert report["audio_preservation"]["source_streams"] == []
    assert report["video_frames_processed"] == 20


def test_synthetic_normalizer_rejects_unverifiable_corrupt_audio_before_publishing(test_video_path, tmp_path, monkeypatch):
    monkeypatch.setattr(
        normalizer_module, "_audio_inventory",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("corrupt audio stream cannot be verified")),
    )
    output_dir = tmp_path / "working"
    with pytest.raises(ValueError, match="corrupt audio stream"):
        create_lossless_working_copy(test_video_path, "corrupt-audio", output_dir=output_dir)
    assert not list(output_dir.glob("corrupt-audio_working_ffv1.mkv"))
    assert not list(output_dir.glob("*.working.mkv"))


def test_synthetic_audio_inventory_rejects_declared_stream_with_no_packets(tmp_path, monkeypatch):
    monkeypatch.setattr(
        normalizer_module.subprocess, "run",
        lambda *_args, **_kwargs: type("Result", (), {"stdout": '{"packets": []}'})(),
    )
    with pytest.raises(ValueError, match="no verifiable packets"):
        normalizer_module._audio_inventory(
            tmp_path / "synthetic-empty-audio.mkv",
            [{"index": 1, "codec_type": "audio", "codec_name": "pcm_alaw"}],
        )


def test_synthetic_normalizer_timeout_cleans_partial_output(test_video_path, tmp_path, monkeypatch):
    original_run = normalizer_module.subprocess.run

    def timeout_run(command, *args, **kwargs):
        if command and command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"partial derivative")
            raise subprocess.TimeoutExpired(command, timeout=0.01)
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(normalizer_module.subprocess, "run", timeout_run)
    output_dir = tmp_path / "working"
    with pytest.raises(subprocess.TimeoutExpired):
        create_lossless_working_copy(test_video_path, "cancelled", output_dir=output_dir)
    assert not list(output_dir.glob("cancelled_working_ffv1.mkv"))
    assert not list(output_dir.glob("*.working.mkv"))

