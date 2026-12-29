"""B-06 content-based format triage and M1 fail-closed regression tests."""

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from cctv_forensics.m1_ingest.format_classification import classify_evidence_format
from cctv_forensics.m1_ingest.demuxer import (
    compare_timestamp_sources,
    demux_and_decode_video,
    extract_packet_info,
    timestamp_provenance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = PROJECT_ROOT / "reports" / "B06_VERIFIED_DATASET_BASELINE.json"
SAMPLE_ROOT = PROJECT_ROOT / "vendor_samples" / "b06_public_research"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("relative_path", "expected_status", "expected_format"),
    [
        ("dataset_a_dhav/19.25.00-19.25.50[R].dav", "SUPPORTED_CANDIDATE", "DHAV"),
        ("dataset_b_bosch/video.dxa", "RECOGNIZED_NOT_SUPPORTED", "DXA_SAMPLE"),
        ("dataset_c_dynacolor/dynacolor-camera-sample", "RECOGNIZED_NOT_SUPPORTED", "DYNACOLOR_SAMPLE"),
        ("dataset_d_forespeed/T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4", "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        ("dataset_d_forespeed/T1P1-Swann-CH01-20210814-190838-190942-103000000000.mp4", "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        ("dataset_d_forespeed/T1P1-Swann-CH01-20210814-190838-190942-103000000000_sub.mp4", "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        ("dataset_e_axis/signed_test_h264.mp4", "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        ("dataset_e_axis/signed_test_h264_modified_frame_137.mp4", "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        ("dataset_d_forespeed/T1P1-Swann-CH01-20210814-190838-190942-103000000000.avi", "SUPPORTED_CANDIDATE", "AVI"),
        ("dataset_e_axis/signed_vendor_axis.h264", "SUPPORTED_CANDIDATE", "RAW_H264"),
        ("dataset_f_vgz/sample01.vgz", "RECOGNIZED_NOT_SUPPORTED", "VGZ_CANDIDATE"),
        ("dataset_f_vgz/clip20080521103746.vgz", "RECOGNIZED_NOT_SUPPORTED", "VGZ_CANDIDATE"),
        ("dataset_f_vgz/12242108.VVF", "RECOGNIZED_NOT_SUPPORTED", "VVF_SAMPLE"),
        ("dataset_f_vgz/DVR20090211090325.AJP", "RECOGNIZED_NOT_SUPPORTED", "AJP_SAMPLE_CANDIDATE"),
    ],
)
def test_b06_real_fixture_content_classification(relative_path, expected_status, expected_format):
    fixture = SAMPLE_ROOT / relative_path
    assert fixture.is_file()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["files"]
    project_relative = str(Path("vendor_samples") / "b06_public_research" / relative_path).replace("\\", "/")
    baseline_record = next(record for record in baseline if record["relative_path"] == project_relative)
    actual_sha256 = _sha256(fixture)
    assert actual_sha256 == baseline_record["sha256"]
    assessment = classify_evidence_format(fixture, expected_sha256=actual_sha256)
    assert assessment["status"] == expected_status
    assert assessment["format_id"] == expected_format
    assert assessment["decoder_status"] == "NOT_ATTEMPTED"


@pytest.mark.parametrize(
    ("payload", "expected_status", "expected_format"),
    [
        (b"\x00\x00\x00\x18ftypisom" + b"\x00" * 16, "SUPPORTED_CANDIDATE", "ISO_BMFF"),
        (b"RIFF\x04\x00\x00\x00AVI " + b"\x00" * 8, "SUPPORTED_CANDIDATE", "AVI"),
        (b"\x00\x00\x00\x01\x09\x10\x00", "MALFORMED_OR_CORRUPT", "ANNEX_B"),
        (b"\x20XGV" + b"\x00" * 12, "RECOGNIZED_NOT_SUPPORTED", "VGZ_CANDIDATE"),
        (b"not a media file", "UNKNOWN_FORMAT", "UNKNOWN"),
    ],
)
def test_b06_synthetic_content_detection_ignores_extension(tmp_path, payload, expected_status, expected_format):
    path = tmp_path / "misleading.bin"
    path.write_bytes(payload)
    result = classify_evidence_format(path, expected_sha256=_sha256(path))
    assert result["status"] == expected_status
    assert result["format_id"] == expected_format


@pytest.mark.parametrize(
    ("payload", "expected_format"),
    [
        (b"", "EMPTY"),
        (b"DHAV", "DHAV"),
        (b"\x00\x00\x00\x18ftyp", "ISO_BMFF"),
        (b"RIFF\x00\x00", "AVI"),
    ],
)
def test_b06_synthetic_empty_and_truncated_headers_fail_closed(tmp_path, payload, expected_format):
    path = tmp_path / "broken.input"
    path.write_bytes(payload)
    result = classify_evidence_format(path, expected_sha256=_sha256(path))
    assert result["status"] == "MALFORMED_OR_CORRUPT"
    assert result["format_id"] == expected_format


@pytest.mark.parametrize(
    ("relative_path", "exception_type"),
    [
        ("dataset_b_bosch/video.dxa", NotImplementedError),
        ("dataset_c_dynacolor/dynacolor-camera-sample", NotImplementedError),
        ("dataset_f_vgz/sample01.vgz", NotImplementedError),
        ("dataset_f_vgz/12242108.VVF", NotImplementedError),
        ("dataset_f_vgz/DVR20090211090325.AJP", NotImplementedError),
    ],
)
def test_m1_fails_closed_for_unsupported_or_unknown_real_samples_before_storage(
    relative_path, exception_type
):
    from cctv_forensics.m1_ingest.intake import IntakeService

    source = SAMPLE_ROOT / relative_path
    before = _sha256(source)

    class NoStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("unsupported evidence reached permanent storage")

    storage = NoStore()
    service = IntakeService(db=None, worm_storage=storage)
    with pytest.raises(exception_type, match="Evidence was not registered"):
        service.process_evidence_intake(
            case_id="B06-SYNTHETIC",
            evidence_id=f"B06-{source.suffix[1:].upper()}",
            source_path=source,
            investigator_name="B-06 offline test",
        )
    assert not storage.called
    assert _sha256(source) == before


@pytest.mark.parametrize(
    ("relative_path", "renamed_suffix", "expected_format"),
    [
        ("dataset_b_bosch/video.dxa", ".mp4", "DXA_SAMPLE"),
        ("dataset_c_dynacolor/dynacolor-camera-sample", ".avi", "DYNACOLOR_SAMPLE"),
        ("dataset_f_vgz/sample01.vgz", ".mp4", "VGZ_CANDIDATE"),
        ("dataset_f_vgz/12242108.VVF", ".mkv", "VVF_SAMPLE"),
        ("dataset_f_vgz/DVR20090211090325.AJP", ".mp4", "AJP_SAMPLE_CANDIDATE"),
    ],
)
def test_real_unsupported_sample_identity_ignores_renamed_extension(
    tmp_path, relative_path, renamed_suffix, expected_format
):
    source = SAMPLE_ROOT / relative_path
    renamed = tmp_path / f"misleading{renamed_suffix}"
    renamed.write_bytes(source.read_bytes())
    result = classify_evidence_format(renamed)
    assert result["status"] == "RECOGNIZED_NOT_SUPPORTED"
    assert result["format_id"] == expected_format
    assert result["source_sha256"] == _sha256(source)
    expected_scope = "signature_candidate" if expected_format == "VGZ_CANDIDATE" else "exact_sample_only"
    assert result["identity_scope"] == expected_scope


def test_modified_known_vendor_candidate_is_not_granted_sample_identity(tmp_path):
    source = SAMPLE_ROOT / "dataset_b_bosch" / "video.dxa"
    modified = bytearray(source.read_bytes())
    modified[0] ^= 0xFF
    candidate = tmp_path / "changed.dxa"
    candidate.write_bytes(modified)
    result = classify_evidence_format(candidate, expected_sha256=_sha256(candidate))
    assert result["status"] == "UNKNOWN_FORMAT"
    assert result["format_id"] == "UNKNOWN"


def test_raw_h264_axis_fixture_is_classified_by_content_with_wrong_suffix(tmp_path):
    source = SAMPLE_ROOT / "dataset_e_axis" / "signed_vendor_axis.h264"
    renamed = tmp_path / "axis-sample.not-video"
    renamed.write_bytes(source.read_bytes())
    result = classify_evidence_format(renamed, expected_sha256=_sha256(renamed))
    assert result["status"] == "SUPPORTED_CANDIDATE"
    assert result["format_id"] == "RAW_H264"
    assert result["recognition_method"] == "annex_b_h264_nal_structure"


def test_synthetic_raw_h265_parameter_sets_are_not_misclassified_as_h264(tmp_path):
    # Bounded synthetic Annex-B headers for VPS/SPS/PPS and a HEVC VCL NAL.
    payload = b"".join(
        b"\x00\x00\x00\x01" + bytes([(nal_type << 1), 1, 0x80, 0x00])
        for nal_type in (32, 33, 34, 19)
    )
    path = tmp_path / "misleading.h264"
    path.write_bytes(payload)
    assessment = classify_evidence_format(path, expected_sha256=_sha256(path))
    assert assessment["status"] == "SUPPORTED_CANDIDATE"
    assert assessment["format_id"] == "RAW_HEVC"
    assert assessment["recognition_method"] == "annex_b_hevc_nal_structure"


def test_synthetic_false_h264_start_code_and_truncated_nals_do_not_become_candidates(tmp_path):
    for index, payload in enumerate((b"\x00\x00\x01\x67", b"\x00\x00\x00\x01\x09\x10")):
        path = tmp_path / f"false-{index}.bin"
        path.write_bytes(payload)
        assessment = classify_evidence_format(path, expected_sha256=_sha256(path))
        assert assessment["status"] == "MALFORMED_OR_CORRUPT"
        assert assessment["format_id"] == "ANNEX_B"


def test_synthetic_api_reports_known_unsupported_media_as_415(tmp_path, monkeypatch):
    import asyncio
    from io import BytesIO

    from fastapi import HTTPException
    from starlette.datastructures import UploadFile

    from cctv_forensics.api.auth import AuthenticatedUser
    from cctv_forensics.api.routes import intake as intake_route
    from cctv_forensics.database.models import Case, EvidenceObject

    class FakeQuery:
        def __init__(self, model):
            self.model = model

        def filter(self, *_args, **_kwargs):
            return self

        def first(self):
            return None if self.model is EvidenceObject else object()

    class FakeDb:
        def query(self, model):
            return FakeQuery(model)

        def add(self, _value):
            pass

        def commit(self):
            pass

    class FakeSigner:
        public_key_pem = "test-only-public-key-placeholder"

    class RejectingIntake:
        def __init__(self, *_args, **_kwargs):
            pass

        def process_evidence_intake(self, **_kwargs):
            raise NotImplementedError(
                "RECOGNIZED_NOT_SUPPORTED: DXA_SAMPLE: no approved decoder. Evidence was not registered."
            )

    monkeypatch.setattr(intake_route.settings, "STAGING_DIR", tmp_path)
    monkeypatch.setattr(intake_route, "IntakeService", RejectingIntake)
    monkeypatch.setattr(intake_route, "enroll_signer", lambda *_args, **_kwargs: None)
    user = AuthenticatedUser(user_id="B06-TEST", name="B-06 test", roles=["Acquirer"])
    monkeypatch.setattr(user, "get_forensic_signer", lambda: FakeSigner())

    async def invoke():
        return await intake_route.intake_evidence_endpoint(
            case_id="B06-API-TEST",
            evidence_id="B06-API-UNSUPPORTED",
            retention_days=None,
            investigator_name=None,
            file=UploadFile(filename="renamed.mp4", file=BytesIO(b"DXA synthetic bytes")),
            current_user=user,
            db=FakeDb(),
            worm_storage=object(),
        )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(invoke())
    assert exc.value.status_code == 415
    assert "RECOGNIZED_NOT_SUPPORTED" in exc.value.detail
    assert "Evidence was not registered" in exc.value.detail
    assert list(tmp_path.iterdir()) == []


def test_synthetic_raw_h264_missing_timestamps_are_derived_assumed_ordinals():
    fixture = PROJECT_ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_generated_final" / "raw_annexb_h264_704x576.h264"
    assert fixture.is_file(), "synthetic raw H.264 fixture is missing"
    frames = demux_and_decode_video(fixture)
    assert frames
    assert [frame.pts for frame in frames] == list(range(len(frames)))
    assert {frame.pts_kind for frame in frames} == {"synthetic_frame_ordinal"}
    assert timestamp_provenance(frames[0].pts_kind) == {
        "classification": "derived/assumed",
        "source": "assumed",
        "value_kind": "frame_ordinal",
        "recorded_timestamp": False,
    }


def test_synthetic_raw_hevc_pts_are_derived_assumed_ordinals():
    fixture = PROJECT_ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_generated_final" / "raw_annexb_h265_704x576.hevc"
    assert fixture.is_file(), "synthetic raw HEVC fixture is missing"
    frames = demux_and_decode_video(fixture)
    assert frames
    assert {frame.pts_kind for frame in frames} == {"synthetic_frame_ordinal"}
    assert all(timestamp_provenance(frame.pts_kind)["source"] == "assumed" for frame in frames)
    assert all(timestamp_provenance(frame.pts_kind)["recorded_timestamp"] is False for frame in frames)


def test_synthetic_container_frames_missing_pts_use_ordinals_not_fake_timebase(
    test_video_path, monkeypatch
):
    from cctv_forensics.m1_ingest import demuxer

    packets = extract_packet_info(test_video_path)
    assert packets
    missing = [dict(packet, pts=None, dts=None) for packet in packets]
    monkeypatch.setattr(demuxer, "extract_packet_info", lambda *_args, **_kwargs: missing)
    frames = demuxer._demux_with_ffmpeg_cv(Path(test_video_path))
    assert frames
    assert [frame.pts for frame in frames] == list(range(len(frames)))
    assert {frame.pts_kind for frame in frames} == {"synthetic_frame_ordinal"}
    assert timestamp_provenance(frames[0].pts_kind)["source"] == "assumed"


def test_synthetic_vfr_container_pts_are_observed_and_not_recorded():
    fixture = PROJECT_ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_generated_final" / "variable_frame_rate.mp4"
    assert fixture.is_file(), "synthetic VFR fixture is missing"
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_entries", "packet=pts_time", "-of", "json", str(fixture)],
        check=True, capture_output=True, text=True,
    )
    packet_times = [float(item["pts_time"]) for item in json.loads(result.stdout)["packets"]]
    deltas = {round(right - left, 6) for left, right in zip(packet_times, packet_times[1:])}
    assert len(deltas) > 1, "synthetic VFR fixture no longer has variable packet spacing"
    frames = demux_and_decode_video(fixture)
    assert frames
    assert {frame.pts_kind for frame in frames} == {"container"}
    assert all(timestamp_provenance(frame.pts_kind)["recorded_timestamp"] is False for frame in frames)
    assert timestamp_provenance("container")["source"] == "container_pts"


def test_synthetic_container_and_embedded_timestamp_disagreement_is_unresolved():
    comparison = compare_timestamp_sources(container_pts=2500, embedded_timestamp=3000)
    assert comparison == {
        "status": "CONFLICT_UNRESOLVED",
        "container_pts": 2500,
        "embedded_timestamp": 3000,
        "selected_timestamp": None,
        "recorded_timestamp": False,
    }

