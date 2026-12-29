"""Offline M1 intake matrix for synthetic, isolated Track A fixtures."""

import hashlib
import json
from pathlib import Path

import pytest

from cctv_forensics.database.models import Case, StreamMetadata
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics.m1_ingest.intake import IntakeService


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "track_a_generated_v2"
INVENTORY = json.loads((FIXTURE_DIR / "fixture_inventory.json").read_text(encoding="utf-8"))
SUPPORTED_CASES = [
    item for item in INVENTORY["fixtures"]
    if item["intake_expectation"]["outcome"] == "SUPPORTED_WITH_METADATA_VERIFICATION"
]


@pytest.mark.parametrize("fixture", SUPPORTED_CASES, ids=lambda item: item["scenario"].replace(" ", "_"))
def test_track_a_standard_fixture_is_intaken_and_bound_to_source(
    fixture, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer
):
    source = FIXTURE_DIR / fixture["path"]
    source_bytes = source.read_bytes()
    source_digest = hashlib.sha256(source_bytes).hexdigest()
    assert source_digest == fixture["properties"]["sha256"]

    case_id = "SYNTH-TRACK-A"
    temp_db_session.add(Case(
        id=case_id,
        title="Synthetic Track A fixture",
        description="Generated test media only",
        investigator_name="Synthetic test",
    ))
    temp_db_session.commit()
    working_dir = tmp_path / "working"

    def create_test_working_copy(path, evidence_id, expected_sha256=None, **kwargs):
        return create_lossless_working_copy(
            path,
            evidence_id,
            output_dir=working_dir,
            expected_sha256=expected_sha256,
            **kwargs,
        )

    monkeypatch.setattr(intake_module, "create_lossless_working_copy", create_test_working_copy)
    result = IntakeService(temp_db_session, temp_worm_storage).process_evidence_intake(
        case_id=case_id,
        evidence_id=f"TA-{Path(fixture['path']).stem[:50]}",
        source_path=source,
        investigator_name="Synthetic test",
        signer=test_signer,
    )

    assert result["file_sha256"] == source_digest
    assert result["total_frames"] == int(fixture["properties"]["frame_count"])
    assert Path(result["working_copy_path"]).is_file()
    assert Path(result["storage_path"]).is_file()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_digest

    stored_stream = temp_db_session.query(StreamMetadata).filter_by(
        evidence_id=result["evidence_id"]
    ).one()
    assert stored_stream.codec_name == fixture["properties"]["video_codec"]
    assert (stored_stream.width, stored_stream.height) == (
        fixture["properties"]["width"], fixture["properties"]["height"]
    )
    stored_probe = json.loads(stored_stream.raw_metadata_json)
    assert sum(stream.get("codec_type") == "video" for stream in stored_probe["streams"]) == 1

    manifest = result["signed_manifest"]
    assert manifest["file_sha256"] == source_digest
    assert manifest["total_frames"] == result["total_frames"]
    if fixture["scenario"] == "audio present":
        assert sum(s.get("codec_type") == "audio" for s in stored_probe["streams"]) == 1

