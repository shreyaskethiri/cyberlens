"""Offline Windows MP4 video-export and provenance checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cctv_forensics import m4_video_pipeline as pipeline
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.tests.test_m4_mp4_handoff import SOURCES, _intake_bundle, _file_sha256


@pytest.mark.parametrize("source,playback_codec", [
    (SOURCES[0][0], "h264"), (SOURCES[1][0], "h265"),
], ids=["synthetic-mp4-h264", "synthetic-mp4-h265"])
def test_synthetic_mp4_complete_playback_and_signed_provenance(
    source, playback_codec, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    original_hash = _file_sha256(source)
    clip = tmp_path / "synthetic_short.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), "-frames:v", "6",
         "-an", "-c:v", "copy", str(clip)],
        check=True, capture_output=True, timeout=60,
    )
    intake, bundle, trusted = _intake_bundle(
        clip, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    target = tmp_path / "enhanced"
    progress = []
    result = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], target,
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        playback_codec=playback_codec, signer=test_signer,
        photometric_params={},
        subject_roi=(20, 20, 64, 48),
        progress_callback=lambda stage, done, total: progress.append((stage, done, total)),
    )
    assert result == target
    report = json.loads((target / "provenance.json").read_text(encoding="utf-8"))
    assert report["frame_count"] == intake["total_frames"] == 6
    assert ("PROCESS_FRAMES", 6, 6) in progress
    assert report["stage_elapsed_seconds"]["frame_processing"] >= 0
    assert report["valid_masks"]["file"] == "valid_masks.bin"
    crop = report["common_valid_crop"]
    assert crop["policy"] == "LARGEST_FULLY_VALID_RECTANGLE_NO_ZOOM"
    assert 0 <= crop["retained_fraction"] <= crop["common_valid_fraction"] <= 1
    if crop["rectangle_xywh"] is not None:
        x, y, w, h = crop["rectangle_xywh"]
        assert 0 <= x < report["width"] and 0 <= y < report["height"]
        assert w > 0 and h > 0
        assert x + w <= report["width"] and y + h <= report["height"]
    assert (target / "valid_masks.bin").stat().st_size == (
        (report["width"] * report["height"] + 7) // 8 * report["frame_count"]
    )
    assert report["playback"]["codec"] == ("h264" if playback_codec == "h264" else "hevc")
    assert report["lossless"]["codec"] == "ffv1"
    assert report["timestamp_verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert report["timestamp_trust_status"] == "SIMULATED"
    assert report["m3_operation"]["name"] == "clahe_gamma"
    ledger = [json.loads(line) for line in (target / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert any(row["m4_pixel_sha256_gray_before_m3"] != row["output_pixel_sha256_gray"]
               for row in ledger)
    assert report["subject_lock"]["status"] == "OPTIONAL_DEVELOPMENT_TRANSLATION_ONLY"
    assert report["subject_lock"]["accepted_count"] >= 1
    assert (target / "subject_locked_ffv1.mkv").is_file()
    assert pipeline.verify_derived_package(
        target, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    provenance_path = target / "provenance.json"
    original_provenance = provenance_path.read_bytes()
    forged_report = json.loads(original_provenance)
    original_fraction = forged_report["common_valid_crop"]["retained_fraction"]
    forged_report["common_valid_crop"]["retained_fraction"] = (
        0.0 if original_fraction != 0.0 else 1.0
    )
    forged_report.pop("provenance_signature_hex")
    forged_report["provenance_signature_hex"] = test_signer.sign_manifest(
        canonical_json_dumps(forged_report).encode("utf-8")
    )
    provenance_path.write_text(json.dumps(forged_report), encoding="utf-8")
    with pytest.raises(ValueError, match="common-valid crop"):
        pipeline.verify_derived_package(target, trusted_public_key_pem=test_signer.public_key_pem)
    provenance_path.write_bytes(original_provenance)
    assert _file_sha256(source) == original_hash
    with pytest.raises(FileExistsError):
        pipeline.run_verified_mp4_enhancement(
            bundle, intake["storage_path"], target,
            trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
            signer=test_signer,
        )
    mask_path = target / "valid_masks.bin"
    mask_original = mask_path.read_bytes()
    mask_path.write_bytes(bytes([mask_original[0] ^ 1]) + mask_original[1:])
    with pytest.raises(ValueError, match="validity-mask artifact"):
        pipeline.verify_derived_package(target, trusted_public_key_pem=test_signer.public_key_pem)
    mask_path.write_bytes(mask_original)
    subject_ledger_path = target / "subject_frames.jsonl"
    subject_ledger_original = subject_ledger_path.read_bytes()
    subject_ledger_path.write_bytes(subject_ledger_original + b"tampered\n")
    with pytest.raises(ValueError, match="Subject-lock ledger hash"):
        pipeline.verify_derived_package(target, trusted_public_key_pem=test_signer.public_key_pem)
    subject_ledger_path.write_bytes(subject_ledger_original)
    subject_video_path = target / "subject_locked_ffv1.mkv"
    subject_video_original = subject_video_path.read_bytes()
    subject_video_path.write_bytes(subject_video_original + b"tampered")
    with pytest.raises(ValueError, match="Subject-lock video hash"):
        pipeline.verify_derived_package(target, trusted_public_key_pem=test_signer.public_key_pem)
    subject_video_path.write_bytes(subject_video_original)
    (target / "frames.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ledger hash"):
        pipeline.verify_derived_package(target, trusted_public_key_pem=test_signer.public_key_pem)


def test_synthetic_common_valid_crop_matches_exhaustive_rectangles():
    rng = np.random.default_rng(20261203)
    for height, width in ((3, 4), (5, 7), (8, 6)):
        for _ in range(30):
            mask = rng.random((height, width)) > .35
            result = pipeline._common_valid_crop(mask)
            expected_area = max(
                (bottom - top) * (right - left)
                for top in range(height)
                for bottom in range(top + 1, height + 1)
                for left in range(width)
                for right in range(left + 1, width + 1)
                if mask[top:bottom, left:right].all()
            ) if mask.any() else 0
            assert result["retained_fraction"] == expected_area / mask.size
            rect = result["rectangle_xywh"]
            if rect is None:
                assert expected_area == 0
            else:
                x, y, w, h = rect
                assert w * h == expected_area
                assert mask[y:y + h, x:x + w].all()
            assert result["common_valid_fraction"] == mask.sum() / mask.size


def test_synthetic_static_motion_mp4_actually_tracks_subject_in_integrated_job(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = tmp_path / "synthetic_static_motion.mp4"
    rng = np.random.default_rng(804)
    base = cv2.GaussianBlur(rng.integers(0, 256, (128, 160), dtype=np.uint8),
                            (5, 5), 1.0)
    pixels = bytearray()
    for index in range(6):
        shifted = cv2.warpAffine(
            base, np.float32([[1, 0, index], [0, 1, 0]]), (160, 128),
            flags=cv2.INTER_NEAREST,
        )
        pixels.extend(cv2.cvtColor(shifted, cv2.COLOR_GRAY2BGR).tobytes())
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "160x128", "-r", "12", "-i", "pipe:0",
        "-frames:v", "6", "-an", "-c:v", "libx264", "-crf", "0",
        "-pix_fmt", "yuv420p", str(source),
    ], input=bytes(pixels), check=True, capture_output=True, timeout=60)
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    target = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], tmp_path / "subject_job",
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        playback_codec="h264", subject_roi=(34, 30, 48, 42), signer=test_signer,
    )
    rows = [json.loads(line) for line in (target / "subject_frames.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    assert any(row["status"] == "LOCKED" for row in rows[1:])
    reference_by_scene = {}
    errors = []
    for row in rows:
        reference_by_scene.setdefault(row["scene_id"], row["index"])
        if row["status"] == "LOCKED":
            measured = row["reference_to_current"]
            truth_dx = row["index"] - reference_by_scene[row["scene_id"]]
            errors.append(float(np.linalg.norm([
                measured[0][2] - truth_dx, measured[1][2],
            ])))
    assert errors and max(errors) < .1
    assert pipeline.verify_derived_package(
        target, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"],
        trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == before


def test_timeline_labels_assumptions_and_keeps_vfr_observations():
    stream = {"time_base": "1/1000", "avg_frame_rate": "25/1"}
    vfr = [SimpleNamespace(pts=p, pts_kind="container") for p in (0, 40, 120)]
    timeline, kind, nominal = pipeline._timeline(vfr, stream)
    assert timeline == [0.0, 0.04, 0.12]
    assert kind == "observed_container_pts_not_device_time"
    assert nominal == pytest.approx(0.06)
    missing = [SimpleNamespace(pts=p, pts_kind=k) for p, k in (
        (0, "container"), (1, "synthetic_frame_ordinal"), (80, "container"),
    )]
    timeline, kind, nominal = pipeline._timeline(missing, stream)
    assert timeline == pytest.approx([0.0, 0.04, 0.08])
    assert kind == "derived_assumed_nominal_frame_rate"
    assert nominal == pytest.approx(0.04)
    repeated = [SimpleNamespace(pts=p, pts_kind="container") for p in (0, 0, 80)]
    assert pipeline._timeline(repeated, stream)[1] == "derived_assumed_nominal_frame_rate"


def test_synthetic_high_resolution_analysis_proxy_has_explicit_pixel_center_map():
    width, height, transform = pipeline._analysis_layout(1920, 1080)
    assert (width, height) == (1280, 720)
    source_point = np.array([0., 0., 1.])
    assert (transform @ source_point)[:2] == pytest.approx((-1 / 6, -1 / 6))
    assert np.linalg.inv(transform) @ transform @ source_point == pytest.approx(source_point)


def test_synthetic_1080p_mp4_uses_analysis_proxy_and_native_output(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = tmp_path / "synthetic_1080p.mp4"
    rng = np.random.default_rng(1080)
    reference = cv2.GaussianBlur(rng.integers(0, 256, (1080, 1920), dtype=np.uint8),
                                 (5, 5), 1.0)
    pixels = b"".join(cv2.cvtColor(cv2.warpAffine(
        reference, np.float32([[1, 0, dx], [0, 1, 0]]), (1920, 1080),
        flags=cv2.INTER_NEAREST,
    ), cv2.COLOR_GRAY2BGR).tobytes() for dx in (0, 2, 4))
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "bgr24", "-video_size", "1920x1080", "-framerate", "6",
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "18", "-pix_fmt", "yuv420p", str(source),
    ], input=pixels, check=True, capture_output=True, timeout=90)
    original_hash = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], tmp_path / "synthetic_1080p_derived",
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        playback_codec="h264", signer=test_signer,
    )
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert report["registration_analysis"]["status"] == "EXPLICIT_ESTIMATION_PROXY_OUTPUT_NATIVE_RESOLUTION"
    assert (report["registration_analysis"]["width"], report["registration_analysis"]["height"]) == (1280, 720)
    assert (report["width"], report["height"]) == (1920, 1080)
    assert report["frame_count"] == 3
    rows = [json.loads(line) for line in (output / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert any(row["action"] == "WARPED_ONCE" and row["current_to_reference"] is not None
               for row in rows[1:]), [row["decision"] for row in rows]
    assert [row["estimated_reference_to_current"][0][2] for row in rows[1:]] == pytest.approx(
        [2.0, 4.0], abs=0.1,
    )
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    from cctv_forensics.m4_alignment import get_alignment
    alignment = get_alignment(
        output, [0, 1, 2], 0, (20, 20, 64, 48),
        trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"],
        trusted_fingerprint=trusted,
    )
    assert len(alignment["records"]) == 3
    assert all(item["eligible_for_fusion"] and item["validity_mask_roi"].shape == (48, 64)
               for item in alignment["records"])
    assert alignment["records"][1]["current_to_reference"][0][2] == pytest.approx(-2, abs=0.1)
    with pytest.raises(ValueError, match="recorded scene reference"):
        get_alignment(
            output, [1], 1, (20, 20, 64, 48),
            trusted_public_key_pem=test_signer.public_key_pem,
            source_bundle=bundle, source_path=intake["storage_path"],
            trusted_fingerprint=trusted,
        )
    with pytest.raises(ValueError, match="ROI is outside"):
        get_alignment(
            output, [0], 0, (1910, 20, 64, 48),
            trusted_public_key_pem=test_signer.public_key_pem,
            source_bundle=bundle, source_path=intake["storage_path"],
            trusted_fingerprint=trusted,
        )
    assert _file_sha256(source) == original_hash


def test_source_depth_check_distinguishes_true_ten_bit_from_decoder_fallback():
    assert pipeline._source_depths({"pix_fmt": "yuvj420p"}, [
        SimpleNamespace(bit_depth=None),
    ]) == ([8], [])
    assert pipeline._source_depths({"pix_fmt": "yuv420p"}, [
        SimpleNamespace(bit_depth=8),
    ]) == ([8], [8])
    with pytest.raises(ValueError, match="explicit downconversion"):
        pipeline._source_depths({"pix_fmt": "yuv420p10le"}, [
            SimpleNamespace(bit_depth=10),
        ])
    assert pipeline._source_depths({"pix_fmt": "yuv420p10le"}, [
        SimpleNamespace(bit_depth=10),
    ], allow_downconversion=True) == ([10], [10])
    with pytest.raises(ValueError, match="cannot be validated"):
        pipeline._source_depths({"pix_fmt": "not-a-pixel-format"}, [])


def test_windows_directory_publication_refuses_collision(tmp_path):
    staging = tmp_path / "synthetic_staging"
    destination = tmp_path / "existing_final"
    staging.mkdir()
    destination.mkdir()
    (staging / "payload").write_text("new", encoding="utf-8")
    (destination / "payload").write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        staging.rename(destination)
    assert (destination / "payload").read_text(encoding="utf-8") == "original"
    assert (staging / "payload").read_text(encoding="utf-8") == "new"


def test_unsigned_derivative_is_refused_before_output_staging(tmp_path):
    destination = tmp_path / "unsigned"
    with pytest.raises(ValueError, match="Derived-artifact signer is required"):
        pipeline.run_verified_mp4_enhancement(
            {}, tmp_path / "absent.mp4", destination,
            trusted_fingerprint="0" * 64, signer=None,
        )
    assert not destination.exists()
    assert list(tmp_path.glob("unsigned.staging-*")) == []


def test_operator_cancel_before_source_access_creates_no_output(tmp_path):
    target = tmp_path / "cancelled"
    with pytest.raises(pipeline.ProcessingCancelled):
        pipeline.run_verified_mp4_enhancement(
            {}, tmp_path / "absent.mp4", target,
            trusted_fingerprint="0" * 64, signer=object(),
            cancel_requested=lambda: True,
        )
    assert not target.exists()
    assert list(tmp_path.glob("cancelled.staging-*")) == []


def test_synthetic_calibration_requires_complete_finite_camera_parameters(tmp_path):
    valid_lens = {"fx": 120.0, "fy": 120.0, "cx": 80.0, "cy": 64.0,
                  "k1": 0.1, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0,
                  "provenance": "synthetic_test_camera"}
    for invalid in ({"fx": 120.0}, {**valid_lens, "fx": 0.0},
                    {**valid_lens, "k1": float("nan")},
                    {**valid_lens, "provenance": ""}):
        with pytest.raises(ValueError, match="Lens"):
            pipeline.run_verified_mp4_enhancement(
                {}, tmp_path / "absent.mp4", tmp_path / "unpublished",
                trusted_fingerprint="0" * 64, signer=object(),
                lens_calibration=invalid,
            )
    with pytest.raises(ValueError, match="Rolling-shutter"):
        pipeline.run_verified_mp4_enhancement(
            {}, tmp_path / "absent.mp4", tmp_path / "unpublished",
            trusted_fingerprint="0" * 64, signer=object(),
            rolling_shutter_calibration={"readout_time_s": 0.01},
        )
    assert not (tmp_path / "unpublished").exists()


def test_synthetic_mp4_applies_explicit_lens_and_rolling_single_remap(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = tmp_path / "synthetic_calibrated.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x128:rate=12:duration=0.5", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True, capture_output=True, timeout=60)
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    lens = {"fx": 120.0, "fy": 120.0, "cx": 80.0, "cy": 64.0,
            "k1": 0.1, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0,
            "provenance": "synthetic_test_camera"}
    rolling = {"readout_time_s": 0.01, "scan_direction": "top_to_bottom",
               "velocity_xy": [10.0, -2.0], "provenance": "synthetic_test_motion"}
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], tmp_path / "derived",
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        signer=test_signer, lens_calibration=lens,
        rolling_shutter_calibration=rolling,
    )
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert report["calibrated_geometry"]["status"] == "APPLIED_TO_ACCEPTED_FRAMES_ONLY"
    assert report["calibrated_geometry"]["sampling"] == "OPENCV_LINEAR_SINGLE_REMAP"
    assert report["calibrated_geometry"]["lens"] == lens
    assert report["calibrated_geometry"]["rolling_shutter"] == rolling
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == before

@pytest.mark.parametrize("order,filter_name,x264_flag,first_parity", [
    ("tt", "interleave_top,setfield=tff", "tff=1", "top"),
    ("bb", "interleave_bottom,setfield=bff", "bff=1", "bottom"),
], ids=["synthetic-tff", "synthetic-bff"])
def test_synthetic_interlaced_mp4_field_pipeline_preserves_source_binding(
    order, filter_name, x264_flag, first_parity,
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = tmp_path / "synthetic_interlaced.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x128:rate=24:duration=0.5",
        "-vf", "tinterlace=" + filter_name, "-an", "-c:v", "libx264",
        "-x264-params", x264_flag, "-pix_fmt", "yuv420p", str(source),
    ], check=True, capture_output=True, timeout=60)
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], tmp_path / "derived",
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        signer=test_signer, interlace_mode="auto",
        interpolated_view_filter="yadif" if order == "tt" else "bwdif",
    )
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (output / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert report["schema"] == "PS09-M1-M4-MP4-WINDOWS-v2"
    assert report["interlace"]["source_field_order"] == order
    assert report["interlace"]["chronology_status"] == "DECLARED_NOT_INDEPENDENTLY_VERIFIED"
    assert report["frame_count"] == 2 * intake["total_frames"]
    assert report["height"] == 64 and report["source_height"] == 128
    assert rows[0]["source_field_parity"] == first_parity
    assert rows[0]["source_frame_index"] == rows[1]["source_frame_index"] == 0
    assert rows[0]["output_pixel_sha256_gray"] == rows[0]["source_field_sha256_gray"]
    view = report["interlace"]["interpolated_view"]
    assert view["classification"] == "VIEW_ONLY_INTERPOLATED_LINES_NOT_ORIGINAL_EVIDENCE"
    assert view["frame_count"] == report["frame_count"]
    assert view["height"] == 128
    assert view["method"] == ("YADIF" if order == "tt" else "BWDIF")
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == before
    view_path = output / view["file"]
    original_view = view_path.read_bytes()
    view_path.write_bytes(original_view + b"changed")
    with pytest.raises(ValueError, match="Interpolated viewing artifact"):
        pipeline.verify_derived_package(output, trusted_public_key_pem=test_signer.public_key_pem)
    view_path.write_bytes(original_view)

    # Even a newly signed derivative must bind each field to its signed parent.
    rows[1]["source_frame_index"] = 1
    ledger_path = output / "frames.jsonl"
    ledger_path.write_text("".join(pipeline.canonical_json_dumps(row) + "\n" for row in rows),
                           encoding="utf-8")
    report["frames_jsonl_sha256"] = _file_sha256(ledger_path)
    report.pop("provenance_signature_hex")
    report["provenance_signature_hex"] = test_signer.sign_manifest(
        pipeline.canonical_json_dumps(report).encode("utf-8")
    )
    (output / "provenance.json").write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="frame-to-source provenance"):
        pipeline.verify_derived_package(
            output, trusted_public_key_pem=test_signer.public_key_pem,
        )


def test_export_cli_usage_and_io_exit_codes(tmp_path):
    usage = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.m4_video_pipeline"],
        capture_output=True, text=True, timeout=30,
    )
    assert usage.returncode == 64
    assert "usage:" in usage.stderr
    missing_bundle = subprocess.run([
        sys.executable, "-m", "cctv_forensics.m4_video_pipeline",
        "--bundle", str(tmp_path / "absent.json"),
        "--video", str(tmp_path / "absent.mp4"),
        "--output-dir", str(tmp_path / "output"),
        "--trusted-fingerprint", "0" * 64,
        "--signing-key", str(tmp_path / "absent.pem"),
    ], capture_output=True, text=True, timeout=30)
    assert missing_bundle.returncode == 64
    assert "M4_EXPORT=IO_ERROR" in missing_bundle.stderr
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{invalid", encoding="utf-8")
    malformed_bundle = subprocess.run([
        sys.executable, "-m", "cctv_forensics.m4_video_pipeline",
        "--bundle", str(malformed),
        "--video", str(tmp_path / "absent.mp4"),
        "--output-dir", str(tmp_path / "output"),
        "--trusted-fingerprint", "0" * 64,
        "--signing-key", str(tmp_path / "absent.pem"),
    ], capture_output=True, text=True, timeout=30)
    assert malformed_bundle.returncode == 20
    assert "M4_EXPORT=FAIL" in malformed_bundle.stderr


def test_synthetic_main10_requires_explicit_derived_downconversion(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    source = tmp_path / "synthetic_main10.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x128:rate=12:duration=0.5",
        "-vf", "format=yuv420p10le", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
        "-x265-params", "log-level=error:frame-threads=1:pools=none",
        str(source),
    ], check=True, capture_output=True, timeout=60)
    original = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    with pytest.raises(ValueError, match="explicit downconversion"):
        pipeline.run_verified_mp4_enhancement(
            bundle, intake["storage_path"], tmp_path / "refused",
            trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
            signer=test_signer,
        )
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], tmp_path / "permitted",
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        allow_high_bit_depth_downconversion=True, playback_codec="h265", signer=test_signer,
    )
    report = json.loads((output / "provenance.json").read_text())
    assert report["source_format_component_bit_depths"] == [10]
    assert report["source_downconverted_for_enhancement"] is True
    assert report["processing_pixel_format"] == "gray8"
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == original


def test_owner_h265_original_complete_streaming(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    if os.getenv("CCTV_M4_FULL_HD") != "1":
        pytest.skip("Set CCTV_M4_FULL_HD=1 for the resource-measured original-file run")
    source = SOURCES[3][0]
    if not source.is_file():
        pytest.skip("Owner H.265 MP4 is unavailable")
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    retained = os.getenv("CCTV_M4_ARTIFACT_DIR")
    target = Path(retained) if retained else tmp_path / "full_h265_enhanced"
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], target,
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        playback_codec="h265", signer=test_signer,
    )
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    print("FULL_HD_RESULT", json.dumps({
        "source_frames": intake["total_frames"],
        "derived_frames": report["frame_count"],
        "elapsed_seconds": report["processing_elapsed_seconds"],
        "peak_working_set_bytes": report["process_peak_working_set_bytes"],
        "playback_bytes": (output / report["playback"]["file"]).stat().st_size,
        "lossless_bytes": (output / report["lossless"]["file"]).stat().st_size,
        "artifact_directory": str(output),
    }, sort_keys=True))
    assert report["frame_count"] == intake["total_frames"]
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == before


def test_research_h264_original_complete_streaming_with_m3(
    tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
):
    if os.getenv("CCTV_M4_FULL_H264") != "1":
        pytest.skip("Set CCTV_M4_FULL_H264=1 for the complete research H.264 run")
    source = SOURCES[2][0]
    if not source.is_file():
        pytest.skip("Research H.264 MP4 is unavailable")
    before = _file_sha256(source)
    intake, bundle, trusted = _intake_bundle(
        source, tmp_path, monkeypatch, temp_db_session, temp_worm_storage, test_signer,
    )
    retained = os.getenv("CCTV_M4_H264_ARTIFACT_DIR")
    target = Path(retained) if retained else tmp_path / "full_h264_enhanced"
    output = pipeline.run_verified_mp4_enhancement(
        bundle, intake["storage_path"], target,
        trusted_fingerprint=trusted, allow_non_independent_timestamp=True,
        playback_codec="h264", photometric_params={}, signer=test_signer,
    )
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    print("FULL_H264_RESULT", json.dumps({
        "source_frames": intake["total_frames"], "derived_frames": report["frame_count"],
        "elapsed_seconds": report["processing_elapsed_seconds"],
        "peak_working_set_bytes": report["process_peak_working_set_bytes"],
        "playback_bytes": (output / report["playback"]["file"]).stat().st_size,
        "lossless_bytes": (output / report["lossless"]["file"]).stat().st_size,
        "artifact_directory": str(output),
    }, sort_keys=True))
    assert report["frame_count"] == intake["total_frames"]
    assert report["m3_operation"]["name"] == "clahe_gamma"
    assert pipeline.verify_derived_package(
        output, trusted_public_key_pem=test_signer.public_key_pem,
        source_bundle=bundle, source_path=intake["storage_path"], trusted_fingerprint=trusted,
    )["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert _file_sha256(source) == before
