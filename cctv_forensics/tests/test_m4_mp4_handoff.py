"""Offline Windows M1/M2-to-M4 MP4 checks; sources remain read-only."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from cctv_forensics.database.models import Case
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from cctv_forensics import m4_mp4 as m4_module
from cctv_forensics.m4_mp4 import bundle_from_database, bundle_from_intake, process_intake_mp4, process_verified_mp4


PROJECT = Path(__file__).resolve().parents[2]
SOURCES = (
    (PROJECT / "cctv_forensics/tests/fixtures/track_a_generated_v2/h264_bframes_704x576.mp4", "h264", "synthetic"),
    (PROJECT / "cctv_forensics/tests/fixtures/track_a_generated_v2/h265_bframes_1280x720.mp4", "hevc", "synthetic"),
    (PROJECT / "vendor_samples/b06_public_research/dataset_e_axis/signed_test_h264.mp4", "h264", "research"),
    (Path(r"sample_media"), "hevc", "owner_sample"),
)


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _intake_bundle(source, tmp_path, monkeypatch, db, worm, signer):
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(
        intake_module, "create_lossless_working_copy",
        lambda path, evidence_id, expected_sha256=None, **kwargs:
            create_lossless_working_copy(
                path, evidence_id, output_dir=tmp_path / "working",
                expected_sha256=expected_sha256, **kwargs,
            ),
    )
    db.add(Case(id="M4-MP4-TEST", title="Offline MP4 M4 test", description="Synthetic or authorized sample", investigator_name="test"))
    db.commit()
    intake = intake_module.IntakeService(db, worm).process_evidence_intake(
        case_id="M4-MP4-TEST", evidence_id="M4-MP4-TEST-VIDEO",
        source_path=source, investigator_name="test", signer=signer,
    )
    bundle = bundle_from_intake(intake, db)
    stored_bundle, stored_path = bundle_from_database(db, intake["evidence_id"])
    assert stored_bundle == bundle
    assert stored_path == intake["storage_path"]
    assert bundle["audit_logs"]
    trusted = hashlib.sha256(signer.public_key_pem.strip().encode("utf-8")).hexdigest()
    return intake, bundle, trusted


@pytest.mark.parametrize("source,codec,origin", SOURCES, ids=["synthetic-h264", "synthetic-h265", "research-h264", "owner-h265"])
def test_windows_mp4_completes_isolated_m1_m2_to_m4(
    source, codec, origin, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    if not source.is_file():
        pytest.skip(f"{origin} sample is unavailable")
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    assert intake["file_sha256"] == before
    from cctv_forensics.verifier.standalone_verifier import verify_bundle
    verification = verify_bundle(bundle, raw_video_path=intake["storage_path"], trusted_fingerprint=trusted)
    assert verification["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert verification["audit_status"] == "VERIFIED"
    assert "packet metadata differs" not in verification.get("reason", "")
    limit = None if origin == "synthetic" else 4
    start_frame = 7 if origin == "research" else 0
    result = process_intake_mp4(
        intake, temp_db_session, trusted_fingerprint=trusted,
        allow_non_independent_timestamp=True, start_frame=start_frame, frame_limit=limit,
    )
    assert result.codec == codec
    assert result.total_source_frames == intake["total_frames"]
    assert result.processed_frames == (intake["total_frames"] if limit is None else limit)
    assert result.start_frame == start_frame
    assert result.partial_sequence == (limit is not None)
    assert result.verification_verdict == "TIMESTAMP_NOT_INDEPENDENT"
    assert result.timestamp_trust_status == "SIMULATED"
    assert result.pts_source == "observed_container_pts_not_device_time"
    assert len(result.sequence.frames) == len(result.sequence.records) == result.processed_frames
    assert result.sequence.records[0]["action"] == "WARPED_ONCE"
    assert all(row["action"] in {"WARPED_ONCE", "NO_WARP_EXCLUDE_FUSION"} for row in result.sequence.records)
    if origin == "research":
        with pytest.raises(ValueError, match="strictly increasing container PTS"):
            process_verified_mp4(
                bundle, intake["storage_path"], trusted_fingerprint=trusted,
                allow_non_independent_timestamp=True, frame_limit=4,
            )
    assert _file_sha256(source) == before


def test_windows_mp4_handoff_fails_closed_for_untrusted_tampered_and_simulated(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = SOURCES[0][0]
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    stored = Path(intake["storage_path"])
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(bundle, stored, trusted_fingerprint=trusted, frame_limit=4)
    monkeypatch.setattr(m4_module, "av", None)
    fallback = process_verified_mp4(
        bundle, stored, trusted_fingerprint=trusted,
        allow_non_independent_timestamp=True, frame_limit=2,
    )
    assert fallback.processed_frames == 2
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(bundle, stored, trusted_fingerprint="f" * 64,
                             allow_non_independent_timestamp=True, frame_limit=4)
    altered = copy.deepcopy(bundle)
    altered["frames"][0]["decoded_hash"] = "0" * 64
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(altered, stored, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    audit_tamper = copy.deepcopy(bundle)
    audit_tamper["audit_logs"][0]["entry_hash"] = "0" * 64
    from cctv_forensics.verifier.standalone_verifier import verify_bundle
    audit_verdict = verify_bundle(audit_tamper, raw_video_path=str(stored), trusted_fingerprint=trusted)
    assert audit_verdict["verdict"] == "FAIL"
    assert any(item["failure_type"] == "AUDIT_CHAIN_BROKEN" for item in audit_verdict["all_failures"])
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(audit_tamper, stored, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    packet_and_audit_tamper = copy.deepcopy(audit_tamper)
    packet_and_audit_tamper["frames"][0]["packet_offset"] += 1
    combined = verify_bundle(packet_and_audit_tamper, raw_video_path=str(stored), trusted_fingerprint=trusted)
    assert combined["verdict"] == "FAIL"
    assert combined["failure_type"] == "PACKET_MISMATCH"
    assert {item["failure_type"] for item in combined["all_failures"]} >= {
        "PACKET_MISMATCH", "AUDIT_CHAIN_BROKEN",
    }
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(packet_and_audit_tamper, stored, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    malformed = copy.deepcopy(bundle)
    malformed["manifest"]["verified_snapshot"]["format_assessment"] = []
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(malformed, stored, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    oversized = copy.deepcopy(bundle)
    oversized["manifest"]["verified_snapshot"]["derived_working_copy"] = {"padding": "x" * (1024 * 1024)}
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(oversized, stored, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    changed = tmp_path / "changed.mp4"
    changed.write_bytes(stored.read_bytes() + b"X")
    with pytest.raises(ValueError, match="did not authorize"):
        process_verified_mp4(bundle, changed, trusted_fingerprint=trusted,
                             allow_non_independent_timestamp=True, frame_limit=4)
    assert _file_sha256(source) == intake["file_sha256"]


def test_windows_mp4_cli_writes_only_new_derived_output(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = SOURCES[0][0]
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    bundle_file = tmp_path / "bundle.json"
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")
    output = tmp_path / "derived"
    command = [
        sys.executable, "-m", "cctv_forensics.m4_mp4",
        "--bundle", str(bundle_file), "--video", intake["storage_path"],
        "--trusted-fingerprint", trusted, "--output-dir", str(output),
        "--frame-limit", "2", "--allow-non-independent-timestamp",
    ]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert run.returncode == 10, run.stderr
    record = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert record["verification_verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert record["timestamp_trust_status"] == "SIMULATED"
    assert record["partial_sequence"] is True
    assert len(record["files"]) == 4
    for item in record["files"]:
        assert _file_sha256(output / item["name"]) == item["sha256"]
    assert _file_sha256(source) == before
    again = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert again.returncode == 64 and "FileExistsError" in again.stderr
    assert json.loads((output / "result.json").read_text(encoding="utf-8")) == record
    untrusted_command = command.copy()
    untrusted_command[untrusted_command.index(trusted)] = "f" * 64
    untrusted_command[untrusted_command.index(str(output))] = str(tmp_path / "untrusted_output")
    untrusted = subprocess.run(untrusted_command, capture_output=True, text=True, timeout=120)
    assert untrusted.returncode == 20
    assert not (tmp_path / "untrusted_output").exists()
    usage = subprocess.run([sys.executable, "-m", "cctv_forensics.m4_mp4"],
                           capture_output=True, text=True, timeout=10)
    assert usage.returncode == 64


def test_windows_real_h265_derived_short_clip_completes_full_m4(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    original = SOURCES[3][0]
    if not original.is_file():
        pytest.skip("Owner H.265 MP4 is unavailable")
    before = _file_sha256(original)
    short = tmp_path / "derived_hevc_test_clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(original), "-frames:v", "30",
         "-an", "-c:v", "copy", str(short)],
        check=True, capture_output=True, timeout=60,
    )
    intake, bundle, trusted = _intake_bundle(
        short, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    result = process_verified_mp4(
        bundle, intake["storage_path"], trusted_fingerprint=trusted,
        allow_non_independent_timestamp=True,
    )
    assert result.codec == "hevc"
    assert result.total_source_frames == result.processed_frames >= 20
    assert result.partial_sequence is False
    assert len(result.sequence.frames) == result.processed_frames
    assert _file_sha256(original) == before
