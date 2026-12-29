import pytest
import hashlib
from pathlib import Path

from cctv_forensics.m1_ingest import demuxer
from cctv_forensics.m1_ingest.vendor_sandbox import VendorSandboxConverter


def test_vendor_converter_does_not_claim_an_unimplemented_sandbox(tmp_path, test_video_path):
    output_dir = tmp_path / "vendor_output"
    with pytest.raises(NotImplementedError, match="Tier C"):
        VendorSandboxConverter.convert_in_sandbox(test_video_path, output_dir)
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("tier", "expected_message"),
    [
        ("B", "raw elementary-stream demux with reconstructed timestamps"),
        ("C", "vendor conversion in a no-network container"),
        ("D", "degraded screen-capture ingest"),
    ],
)
def test_unimplemented_decode_tiers_raise_instead_of_falling_back(tier, expected_message):
    with pytest.raises(NotImplementedError, match=expected_message):
        demuxer.decode_with_tier(tier, "unopened-evidence.mp4")


def test_tier_a_dispatches_to_direct_decoder(monkeypatch):
    sentinel = [object()]
    monkeypatch.setattr(demuxer, "demux_and_decode_video", lambda *args, **kwargs: sentinel)
    assert demuxer.decode_with_tier("A", "evidence.mp4") is sentinel


def test_unknown_decode_tier_is_rejected():
    with pytest.raises(ValueError, match="Unknown decode tier"):
        demuxer.decode_with_tier("E", "evidence.mp4")


@pytest.mark.parametrize(
    "fixture_name,expected_reason",
    [
        ("main_sub_streams.mp4", "Multiple video streams"),
    ],
)
def test_m1_intake_fails_closed_before_storage_for_unimplemented_shapes(
    fixture_name, expected_reason
):
    from cctv_forensics.m1_ingest.intake import IntakeService

    fixture = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / fixture_name
    before = hashlib.sha256(fixture.read_bytes()).hexdigest()

    class NoStore:
        called = False

        def store_evidence(self, *_args, **_kwargs):
            self.called = True
            raise AssertionError("Unsupported fixture reached permanent evidence storage")

    storage = NoStore()
    service = IntakeService(db=None, worm_storage=storage)
    with pytest.raises(NotImplementedError, match=expected_reason):
        service.process_evidence_intake(
            case_id="SYNTHETIC-CASE",
            evidence_id=f"SYNTHETIC-{fixture_name}",
            source_path=fixture,
            investigator_name="Synthetic test",
        )
    assert storage.called is False
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    "fixture_name,expected_format_id",
    [
        ("raw_annexb_h264_704x576.h264", "RAW_H264"),
        ("raw_annexb_h265_704x576.hevc", "RAW_HEVC"),
    ],
)
def test_m1_intake_accepts_raw_annexb_with_derived_ordinal_timing(
    fixture_name, expected_format_id, tmp_path, monkeypatch, temp_db_session, test_signer
):
    import json
    from cctv_forensics.m1_ingest import intake as intake_module
    from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
    from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
    from cctv_forensics.database.models import Case, EvidenceManifest, StreamMetadata

    fixture = Path(__file__).parent / "fixtures" / "track_a_generated_v2" / fixture_name
    before = hashlib.sha256(fixture.read_bytes()).hexdigest()

    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    working_dir = tmp_path / "derived" / "working"
    monkeypatch.setattr(
        intake_module,
        "create_lossless_working_copy",
        lambda path, evidence_id, expected_sha256=None, **kwargs: create_lossless_working_copy(
            path, evidence_id, output_dir=working_dir, expected_sha256=expected_sha256, **kwargs
        ),
    )

    case_id = f"SYNTH-{expected_format_id}"
    temp_db_session.add(Case(id=case_id, title=case_id, description="raw annex-b completion", investigator_name="test"))
    temp_db_session.commit()

    result = intake_module.IntakeService(
        temp_db_session,
        worm_storage=LocalSimulatedWORM(tmp_path / "stored"),
    ).process_evidence_intake(
        case_id=case_id,
        evidence_id=f"SYNTHETIC-{fixture_name}",
        source_path=fixture,
        investigator_name="Synthetic test",
        signer=test_signer,
    )

    assert result["total_frames"] > 0
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == before
    stream = temp_db_session.query(StreamMetadata).filter_by(evidence_id=result["evidence_id"]).one()
    manifest = temp_db_session.query(EvidenceManifest).filter_by(evidence_id=result["evidence_id"]).one()
    raw = json.loads(stream.raw_metadata_json)
    assessment = raw["cctv_forensics_format_assessment"]
    assert assessment["status"] == "SUPPORTED"
    assert assessment["format_id"] == expected_format_id
    assert assessment["presentation_timing"]["kind"] == "synthetic_frame_ordinal"
    assert assessment["presentation_timing"]["classification"] == "derived/assumed"
    assert assessment["recording_time"]["status"] == "UNKNOWN"
    packet_ranges = json.loads(manifest.packet_ranges_json)
    assert len(packet_ranges) == result["total_frames"]
    assert all(p["timestamp_provenance"]["source"] == "assumed" for p in packet_ranges)
