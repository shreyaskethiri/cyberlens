"""Ground-truth generator contract and selected FFmpeg behavior checks."""
import hashlib
import json
import tempfile
from pathlib import Path

import pytest
import cv2
from datetime import datetime, timedelta, timezone

from cctv_forensics.m2_integrity.packet_verifier import verify_packet_ranges
from cctv_forensics.m1_ingest.timeline import IST, TimelineCalibrator
from cctv_forensics.database.models import Case, EvidenceObject
from cctv_forensics.m1_ingest.intake import IntakeService
from cctv_forensics.scripts.generate_track_a_ground_truth import FIXTURE_ROOT, generate


SPEC = json.loads((FIXTURE_ROOT / "spec.json").read_text(encoding="utf-8"))
GOLDEN_ROOT = FIXTURE_ROOT / "expected"


def _run_scenarios(*scenario_ids):
    temp = tempfile.TemporaryDirectory(prefix="pytest_gt_", dir=FIXTURE_ROOT)
    output = Path(temp.name) / "generated"
    try:
        inventory_path = generate(output, selected_scenarios=list(scenario_ids))
    except BaseException:
        temp.cleanup()
        raise
    for scenario_id in scenario_ids:
        generated = json.loads((output / f"{scenario_id}.expected.json").read_text(encoding="utf-8"))
        golden_dir = GOLDEN_ROOT / scenario_id
        golden = json.loads((golden_dir / "expected.json").read_text(encoding="utf-8"))
        golden_hashes = json.loads((golden_dir / golden["source_frame_hashes_file"]).read_text(encoding="utf-8"))
        assert generated["source_frame_sha256"] == golden_hashes
        assert len(generated["decoded_frame_sha256"]) == generated["ffprobe"]["frame_count"]
        build_keys = ("python", "numpy", "opencv", "ffmpeg", "libx264", "threads")
        if all(generated["build"].get(key) == golden["build"].get(key) for key in build_keys):
            assert generated["decoded_frame_sha256"] == golden["decoded_frame_sha256"]
        for key in ("seed", "frame_count", "width", "height", "osd_format", "osd_timezone", "osd_roi",
                    "expected_pts_by_frame", "expected_clock_correction", "acceptance_thresholds",
                    "expected_continuity_events"):
            assert generated[key] == golden[key], f"{scenario_id} differs from golden {key}"
    return temp, inventory_path


def test_ground_truth_spec_has_owner_approved_required_and_optional_scenes():
    scenarios = {row["id"]: row for row in SPEC["scenarios"]}
    for required in ("clean_static", "clean_static_1280x720", "noise", "low_light",
                     "osd_format_ddmmyyyy", "osd_unreadable", "osd_degraded", "gap",
                     "duplicate", "corrupt_packet", "clock_drift_and_jump", "variable_frame_rate"):
        assert scenarios[required]["required"] is True
    for optional in ("known_shake", "moving_foreground", "low_contrast"):
        assert scenarios[optional]["required"] is False
    assert SPEC["default"]["osd_sign_convention"] == "OSD = true + device_clock_offset"
    assert SPEC["clock_acceptance"]["reported_uncertainty_seconds_range"] == [0.5, 2.0]
    assert SPEC["event_schema"] == ["type", "start_frame", "end_frame", "start_pts", "end_pts"]


def test_committed_ground_truth_goldens_cover_every_required_scenario():
    required = {row["id"] for row in SPEC["scenarios"] if row.get("required")}
    golden = {path.name for path in GOLDEN_ROOT.iterdir() if path.is_dir()}
    assert golden == required
    for scenario_id in required:
        expected = json.loads((GOLDEN_ROOT / scenario_id / "expected.json").read_text(encoding="utf-8"))
        hashes = json.loads((GOLDEN_ROOT / scenario_id / "source_frame_hashes.json").read_text(encoding="utf-8"))
        assert len(hashes) == expected["frame_count"]
        assert len(expected["decoded_frame_sha256"]) == expected["frame_count"]
        assert all(len(value) == 64 for value in hashes)


def test_ground_truth_generator_refuses_existing_output_directory():
    with tempfile.TemporaryDirectory(prefix="pytest_guard_", dir=FIXTURE_ROOT) as temp:
        output = Path(temp) / "already_exists"
        output.mkdir()
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            generate(output, selected_scenarios=["gap"])


def test_gap_pts_survives_encoding_and_expected_contract_is_complete():
    temp, inventory_path = _run_scenarios("gap")
    try:
        record = json.loads((inventory_path.parent / "gap.expected.json").read_text(encoding="utf-8"))
        assert record["gap_pts_verification"]["asserted"] is True
        assert record["gap_pts_verification"]["largest_delta_us"] > 1_000_000
        assert record["ffprobe"]["frame_count"] == 225
        for key in ("osd_format", "osd_timezone", "osd_roi", "pts_by_frame",
                    "expected_clock_correction", "acceptance_thresholds",
                    "expected_continuity_events", "source_frame_sha256"):
            assert key in record
        assert record["expected_continuity_events"][0]["type"] == "frame_gap"
        assert record["encoding"]["actual_file_bytes"] < 3 * 1024 * 1024
    finally:
        temp.cleanup()


def test_duplicate_pixels_and_vfr_pts_have_distinct_expected_signals():
    temp, inventory_path = _run_scenarios("duplicate", "variable_frame_rate")
    try:
        duplicate = json.loads((inventory_path.parent / "duplicate.expected.json").read_text(encoding="utf-8"))
        hashes = duplicate["source_frame_sha256"]
        assert hashes[150] == hashes[151] == hashes[152]
        decoded_hashes = duplicate["decoded_frame_sha256"]
        assert decoded_hashes[150] == decoded_hashes[151] == decoded_hashes[152]
        assert duplicate["expected_continuity_events"][0]["type"] == "duplicate_decoded_pixels"
        assert SPEC["scenarios"][8]["detection_method"] == "identical_decoded_pixels"
        assert SPEC["scenarios"][8]["duplicate_pts_expected"] is False
        assert len({duplicate["pts_by_frame"][i] for i in (150, 151, 152)}) == 3
        assert duplicate["pts_by_frame"] == duplicate["expected_pts_by_frame"]
        assert "lossless QP 0" in duplicate["encoding"]["effective_rate_control"]

        vfr = json.loads((inventory_path.parent / "variable_frame_rate.expected.json").read_text(encoding="utf-8"))
        deltas = [b-a for a, b in zip(vfr["pts_by_frame"], vfr["pts_by_frame"][1:])]
        assert set(deltas) == {40_000, 80_000}
        assert deltas[:8] == [40_000, 80_000] * 4
        assert vfr["pts_by_frame"] == vfr["expected_pts_by_frame"]
        assert vfr["encoding"]["actual_file_bytes"] < 3 * 1024 * 1024
    finally:
        temp.cleanup()


def test_corrupt_packet_mutation_is_observed_and_m2_localizes_packet_120():
    temp, inventory_path = _run_scenarios("corrupt_packet")
    try:
        output = inventory_path.parent
        expected = json.loads((output / "corrupt_packet.expected.json").read_text(encoding="utf-8"))
        manifest = json.loads((output / "corrupt_packet.pristine_packet_manifest.json").read_text(encoding="utf-8"))
        observation = expected["corruption_observation"]
        assert observation["packet_index"] == 120
        assert observation["xor_byte_hex"] == "ff"
        pristine = output / "corrupt_packet_pristine.mp4"
        mutated = output / "corrupt_packet_mutated.mp4"
        assert hashlib.sha256(pristine.read_bytes()).hexdigest() == observation["pristine_sha256"]
        assert hashlib.sha256(mutated.read_bytes()).hexdigest() == observation["mutated_sha256"]
        result = verify_packet_ranges(
            mutated,
            manifest["packet_ranges"],
            expected_sha256=manifest["source_hash_sha256"],
        )
        assert result["is_valid"] is False
        assert result["failure_type"] == "FILE_HASH_MISMATCH"
        assert result["first_failing_index"] == 120
        assert result["localization"]["kind"] == "packet"
        assert result["localization"]["index"] == 120
        assert result["localization"]["offset"] == observation["packet_pos"]
        assert result["localization"]["size"] > 0
        assert expected["source_hash_sha256"] == observation["pristine_sha256"]
    finally:
        temp.cleanup()


def test_m1_rejects_corrupt_packet_clip_before_permanent_storage(
    temp_db_session, temp_worm_storage, test_signer
):
    temp, inventory_path = _run_scenarios("corrupt_packet")
    try:
        output = inventory_path.parent
        source = output / "corrupt_packet_mutated.mp4"
        original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        temp_db_session.add(Case(
            id="SYNTH-CORRUPT", title="Synthetic corrupt packet test",
            description="Generated test clip", investigator_name="Synthetic test",
        ))
        temp_db_session.commit()
        service = IntakeService(temp_db_session, temp_worm_storage)
        with pytest.raises(ValueError, match="possible decode loss or corruption.*not registered"):
            service.process_evidence_intake(
                case_id="SYNTH-CORRUPT", evidence_id="SYNTH-CORRUPT-120",
                source_path=source, investigator_name="Synthetic test", signer=test_signer,
            )
        assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
        assert temp_db_session.query(EvidenceObject).filter_by(id="SYNTH-CORRUPT-120").first() is None
    finally:
        temp.cleanup()


def test_clock_and_osd_acceptance_on_seeded_clean_noise_low_light_and_unreadable():
    temp, inventory_path = _run_scenarios("clean_static", "noise", "low_light", "osd_unreadable")
    try:
        base = inventory_path.parent
        for sid, minimum in (("clean_static", 0.99), ("noise", 0.95), ("low_light", 0.95)):
            record = json.loads((base / f"{sid}.expected.json").read_text(encoding="utf-8"))
            capture = cv2.VideoCapture(str(base / f"{sid}.mp4"))
            count = 0
            exact = 0
            differing_parsed = []
            try:
                # Sample at 10-frame intervals, including every second boundary.
                for frame_index in range(0, record["frame_count"], 10):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    assert ok, f"could not decode {sid} frame {frame_index}"
                    observed = TimelineCalibrator.extract_osd_timestamp_ocr(frame)
                    expected = TimelineCalibrator.parse_timestamp_string(record["osd_text_by_frame"][frame_index])
                    count += 1
                    if observed == expected:
                        exact += 1
                    elif observed is not None:
                        differing_parsed.append((frame_index, observed.isoformat(), expected.isoformat()))
            finally:
                capture.release()
            assert exact / count >= minimum, f"{sid} exact OCR ratio {exact}/{count} below {minimum}"
            assert not differing_parsed, f"{sid} returned parsed but incorrect timestamps: {differing_parsed}"

        unreadable = json.loads((base / "osd_unreadable.expected.json").read_text(encoding="utf-8"))
        capture = cv2.VideoCapture(str(base / "osd_unreadable.mp4"))
        try:
            ok, frame = capture.read()
            assert ok
            assert TimelineCalibrator.extract_osd_timestamp_ocr(frame) is None
        finally:
            capture.release()
    finally:
        temp.cleanup()


def test_clock_correction_uncertainty_drift_and_jump_expectations_are_reproducible():
    from cctv_forensics.m1_ingest.timeline import TimelineCalibrator

    true_start = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
    osd_start = (true_start + timedelta(seconds=312)).astimezone(IST)
    result = TimelineCalibrator.calculate_clock_offset(true_start.isoformat(), osd_start.isoformat(), 1.0, 0.1, 0.0)
    assert result["offset_seconds"] == -312
    assert 0.5 <= result["uncertainty_seconds"] <= 2.0
    # Check every integer-second sample used for clock correction; the scene is
    # sampled at exact OSD tick boundaries so the quantization model is explicit.
    for elapsed in range(10):
        expected_true = true_start + timedelta(seconds=elapsed)
        observed_osd = osd_start + timedelta(seconds=elapsed)
        corrected = observed_osd + timedelta(seconds=result["offset_seconds"])
        assert abs((corrected.astimezone(timezone.utc) - expected_true).total_seconds()) <= result["uncertainty_seconds"]

    p1 = {"osd_time": "2026-11-20T15:30:00+05:30", "ref_time": "2026-11-20T10:00:00+00:00"}
    p2 = {"osd_time": "2026-11-20T15:31:30+05:30", "ref_time": "2026-11-20T10:01:31.8+00:00"}
    drift = TimelineCalibrator.calculate_two_point_drift(p1, p2, 0.5, 0.5)
    assert abs(drift["drift_ppm"] - 20_000) <= 2_000

    records = []
    for frame in range(0, 90 * 25, 25):
        elapsed = frame / 25
        t = true_start + timedelta(seconds=elapsed + elapsed * 0.02 + (3600 if elapsed >= 45 else 0))
        records.append({"frame_index":frame,"osd_time_iso":t.astimezone(IST).isoformat()})
    segments = TimelineCalibrator.segment_clock_jumps(records, jump_threshold_seconds=2.0)
    assert len(segments) == 2
    assert abs(segments[1]["start_frame"] / 25 - 45.0) <= 1.0

    ambiguous = TimelineCalibrator.parse_timestamp_string("05-06-2026 15:35:12")
    assert ambiguous == datetime(2026, 6, 5, 15, 35, 12, tzinfo=IST)


def test_remaining_scene_goldens_cover_ddmmyyyy_degraded_and_long_clock_jump():
    temp, inventory_path = _run_scenarios(
        "clean_static_1280x720", "osd_format_ddmmyyyy", "osd_degraded", "clock_drift_and_jump"
    )
    try:
        base = inventory_path.parent
        date_scene = json.loads((base / "osd_format_ddmmyyyy.expected.json").read_text(encoding="utf-8"))
        assert date_scene["injected_defects"]["interpreted_date"] == "2026-06-05"
        assert TimelineCalibrator.parse_timestamp_string(date_scene["osd_text_by_frame"][0]).date().isoformat() == "2026-06-05"
        degraded = json.loads((base / "osd_degraded.expected.json").read_text(encoding="utf-8"))
        assert degraded["injected_defects"]["post_overlay_gaussian_blur_kernel"] == 5
        drift = json.loads((base / "clock_drift_and_jump.expected.json").read_text(encoding="utf-8"))
        assert drift["frame_count"] == 2250
        assert drift["device_clock_drift_ppm"] == 20_000
        assert drift["clock_jump_seconds"] == 3600
        assert drift["expected_continuity_events"][0]["type"] == "clock_jump"
        assert drift["encoding"]["actual_file_bytes"] < 3 * 1024 * 1024
    finally:
        temp.cleanup()
