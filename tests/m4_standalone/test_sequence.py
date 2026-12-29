"""Synthetic development tests; no real CCTV or held-out acceptance claim."""

import cv2
import json
import numpy as np
import pytest
import subprocess
import sys

from m4_standalone.geometry import Homography
from m4_standalone.p4_data import corner_error
from m4_standalone.renderer import render_reference
from m4_standalone.sequence import process_sequence
from reports.m4_standalone.p5_mask_development_v4 import case as synthetic_mask_case
from m4_standalone.temporal import infer_moving_masks, infer_translation_compensated_masks
from m4_standalone.temporal import analysis_mask, detect_events
from reports.m4_standalone.p6_sequence_scorer import (
    save_development_bundle, score_sequence,
)


def _images():
    rng = np.random.default_rng(5501)
    reference = cv2.GaussianBlur(rng.integers(0, 256, (128, 160), dtype=np.uint8), (3, 3), .6)
    matrices = [np.eye(3), np.array([[1., 0., 4.], [0., 1., 3.], [0., 0., 1.]]),
                np.array([[1., 0., -5.], [0., 1., 4.], [0., 0., 1.]])]
    images = [render_reference(reference, Homography(matrix, "source", "destination"),
                               reference.shape).image for matrix in matrices]
    return images, matrices


def test_synthetic_sequence_direct_reference_registration_and_provenance():
    images, truth = _images()
    before = [image.copy() for image in images]
    result = process_sequence(images, ["a", "b", "c"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    assert result.scene_ids == (0, 0, 0)
    assert [r["reference_index"] for r in result.records] == [0, 0, 0]
    assert [r["action"] for r in result.records] == ["WARPED_ONCE"] * 3
    errors = [corner_error(np.linalg.inv(np.asarray(r["transform_current_to_reference"])),
                           matrix, images[0].shape)
              for r, matrix in zip(result.records[1:], truth[1:])]
    assert max(errors) < .3
    assert result.segment_crops[0]["accepted_count"] == 3
    assert all(np.array_equal(a, b) for a, b in zip(images, before))
    scored = score_sequence(result, images, [np.linalg.inv(matrix) for matrix in truth])
    assert scored["status"] == "SCORED_WITH_TRUTH_NOT_AN_ACCEPTANCE_VERDICT"
    assert scored["accepted"] == 3 and scored["rejected"] == 0
    assert max(row["four_corner_rms_px"] for row in scored["rows"]) < .3
    assert scored["segments"][0]["jitter_reduction"] >= .8


def test_synthetic_sequence_cut_candidate_resets_reference_without_crossing():
    rng = np.random.default_rng(5502)
    a = rng.integers(20, 200, (64, 96), dtype=np.uint8)
    b = a.copy()
    b[8:56, 12:84] = 255 - b[8:56, 12:84]
    result = process_sequence([a, b, b.copy()], ["a", "b", "c"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    assert "scene_cut_candidate" in result.records[1]["event_kinds"]
    assert "scene_cut" not in result.records[1]["event_kinds"]
    assert result.scene_ids[1] != result.scene_ids[0]
    assert result.records[1]["reference_index"] == 1
    assert result.records[2]["action"] == "NO_WARP_EXCLUDE_FUSION"
    assert np.array_equal(result.frames[2].image, b)


def test_synthetic_sequence_missing_pts_and_ids_fail_before_processing():
    images, _ = _images()
    with pytest.raises(ValueError, match="PTS"):
        process_sequence(images[:2], ["a", "b"], [0., None], nominal_interval=.04)
    with pytest.raises(ValueError, match="nonmonotonic"):
        process_sequence(images[:2], ["a", "b"], [.04, 0.], nominal_interval=.04)
    with pytest.raises(ValueError, match="frame IDs"):
        process_sequence(images[:2], ["a", "a"], [0., .04], nominal_interval=.04)


def test_synthetic_sequence_mask_unavailable_rejects_without_fallback():
    images, matrices = _images()
    result = process_sequence(images[:2], ["a", "b"], [0., .04],
                              nominal_interval=.04, infer_foreground=True)
    assert result.records[1]["action"] == "NO_WARP_EXCLUDE_FUSION"
    assert "INSUFFICIENT_FRAMES_FOR_MASK_INFERENCE" in result.records[1]["reliability"]["reason_codes"]
    assert np.array_equal(result.frames[1].image, images[1])
    scored = score_sequence(result, images[:2], [np.linalg.inv(matrix) for matrix in matrices[:2]])
    assert scored["all_non_reference_rejected"]
    assert scored["registered_non_reference"] == 0


def test_synthetic_sequence_oversized_osd_roi_fails_closed():
    images, _ = _images()
    with pytest.raises(ValueError, match="OSD ROI exceeds"):
        process_sequence(images[:2], ["a", "b"], [0., .04], nominal_interval=.04,
                         osd_roi=(0, 0, 80, 60), osd_roi_source="operator")
    with pytest.raises(ValueError, match="provenance"):
        process_sequence(images[:2], ["a", "b"], [0., .04], nominal_interval=.04,
                         osd_roi=(0, 0, 20, 10))


def test_synthetic_development_mask_truth_is_scored_independently():
    for condition in range(4):
        tp = fp = fn = tn = 0
        for seed in range(201, 401):
            images, truth = synthetic_mask_case(seed, condition)
            mask = (infer_translation_compensated_masks(images, threshold=10)[0][1]
                    if condition == 3 else infer_moving_masks(images, threshold=10)[1])
            tp += int((mask & truth).sum())
            fp += int((mask & ~truth).sum())
            fn += int((~mask & truth).sum())
            tn += int((~mask & ~truth).sum())
        assert tp / (tp + fp) >= .95
        assert tp / (tp + fn) >= .90
        assert tn / (tn + fp) >= .80


def test_synthetic_independent_scorer_rejects_changed_saved_bytes():
    images, truth = _images()
    result = process_sequence(images, ["a", "b", "c"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    changed = [image.copy() for image in images]
    changed[1][0, 0] ^= 0xFF
    with pytest.raises(ValueError, match="hash mismatch"):
        score_sequence(result, changed, [np.linalg.inv(matrix) for matrix in truth])


def test_synthetic_sequence_large_foreground_stays_candidate_and_segments():
    rng = np.random.default_rng(5503)
    reference = rng.integers(20, 200, (64, 96), dtype=np.uint8)
    occluded = reference.copy()
    occluded[7:57, 10:86] = 255 - occluded[7:57, 10:86]
    result = process_sequence([reference, occluded, occluded.copy()], ["a", "b", "c"],
                              [0., .04, .08], nominal_interval=.04)
    assert "scene_cut_candidate" in result.records[1]["event_kinds"]
    assert "scene_cut" not in result.records[1]["event_kinds"]
    assert result.records[1]["reference_changed"]
    assert result.records[2]["action"] == "NO_WARP_EXCLUDE_FUSION"
    assert np.array_equal(result.frames[2].image, occluded)


def test_synthetic_sequence_inferred_mask_and_supplied_osd_roi():
    rng = np.random.default_rng(5504)
    background = cv2.GaussianBlur(rng.integers(20, 230, (128, 160), dtype=np.uint8),
                                  (3, 3), .6)
    foreground = background.copy()
    foreground[40:60, 70:90] = 255 - foreground[40:60, 70:90]
    original = foreground.copy()
    roi = (4, 4, 62, 24)
    glyphs = np.zeros(background.shape, dtype=bool)
    glyphs[7:24, 8:61] = True  # independent declared glyph region inside ROI
    usable = analysis_mask(background.shape, roi)
    assert not usable[glyphs].any()
    assert usable[~glyphs].mean() >= .8
    result = process_sequence([background, foreground, background.copy()],
                              ["a", "b", "c"], [0., .04, .08], nominal_interval=.04,
                              osd_roi=roi, osd_roi_source="synthetic_operator_annotation",
                              infer_foreground=True, foreground_threshold=10)
    assert result.records[1]["mask_source"] == "INFERRED_TRANSLATION_COMPENSATED_MEDIAN"
    assert result.records[1]["osd_roi_source"] == "synthetic_operator_annotation"
    assert result.records[1]["action"] == "WARPED_ONCE"
    assert np.array_equal(foreground, original)
    score = score_sequence(result, [background, foreground, background], [np.eye(3)] * 3)
    assert score["rows"][1]["four_corner_rms_px"] < .3


def test_synthetic_compensated_mask_refuses_untrusted_alignment():
    rng = np.random.default_rng(5505)
    textured = rng.integers(0, 256, (128, 160), dtype=np.uint8)
    far = np.roll(textured, 25, axis=1)
    with pytest.raises(ValueError, match="translation cannot be trusted"):
        infer_translation_compensated_masks([textured, far, textured], threshold=10)
    flat = np.full((128, 160), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="cannot be trusted|pattern is inconsistent"):
        infer_translation_compensated_masks([flat, flat.copy(), flat.copy()], threshold=10)


def test_synthetic_p5_large_foreground_edge_control_is_uncertain():
    for seed in range(201, 401):  # development only, outside frozen final seed range
        rng = np.random.default_rng(np.random.SeedSequence([0x50350006, seed]))
        background = rng.integers(20, 200, (128, 160), dtype=np.uint8)
        shifted = render_reference(
            background, Homography([[1, 0, 2], [0, 1, 1], [0, 0, 1]],
                                   "source", "destination"), background.shape).image
        foreground = shifted.copy()
        foreground[8:105, 12:148] = 255 - foreground[8:105, 12:148]
        cut = rng.integers(20, 200, background.shape, dtype=np.uint8)
        negative = {e.kind for e in detect_events(
            [background, foreground], [0., .04], nominal_interval=.04)}
        positive = {e.kind for e in detect_events(
            [background, cut], [0., .04], nominal_interval=.04)}
        assert "scene_cut" not in negative
        assert "scene_cut_candidate" in negative
        assert "scene_cut" in positive


def test_synthetic_p5_thirteen_pixel_camera_shift_is_continuous():
    rng = np.random.default_rng(5506)
    source = rng.integers(20, 200, (128, 160), dtype=np.uint8)
    plus = render_reference(source, Homography([[1, 0, 7], [0, 1, 5], [0, 0, 1]],
                                               "master", "first"), source.shape).image
    minus = render_reference(source, Homography([[1, 0, -6], [0, 1, 4], [0, 0, 1]],
                                                "master", "second"), source.shape).image
    events = detect_events([plus, minus], [0., .04], nominal_interval=.04)
    assert not any(event.kind in ("scene_cut", "scene_cut_candidate") for event in events)


@pytest.mark.parametrize("height,width", [(576, 704), (720, 1280)])
def test_synthetic_high_resolution_translation_does_not_become_scene_cut(height, width):
    rng = np.random.default_rng(np.random.SeedSequence([0x50350007, height, width]))
    source = cv2.GaussianBlur(rng.integers(0, 256, (height, width), dtype=np.uint8),
                              (3, 3), .6)
    translated = cv2.warpAffine(source, np.float32([[1, 0, 2], [0, 1, 1]]),
                                 (width, height), flags=cv2.INTER_NEAREST)
    cut = cv2.GaussianBlur(rng.integers(0, 256, (height, width), dtype=np.uint8),
                           (3, 3), .6)
    assert not any(event.kind in ("scene_cut", "scene_cut_candidate") for event in
                   detect_events([source, translated], [0., .04], nominal_interval=.04))
    assert any(event.kind == "scene_cut" for event in
               detect_events([source, cut], [0., .04], nominal_interval=.04))


def test_synthetic_saved_bundle_fresh_process_replay_and_tamper(tmp_path):
    images, truth = _images()
    result = process_sequence(images, ["a", "b", "c"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    bundle = tmp_path / "saved bundle with spaces"
    digest = save_development_bundle(bundle, result, images,
                                     [np.linalg.inv(matrix) for matrix in truth])
    command = [sys.executable, "-m", "reports.m4_standalone.p6_sequence_scorer",
               str(bundle), digest]
    replay = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert replay.returncode == 0, replay.stderr
    scored = json.loads(replay.stdout)
    assert scored["accepted"] == 3
    assert max(row["four_corner_rms_px"] for row in scored["rows"]) < .3
    wrong_anchor = subprocess.run(command[:-1] + ["0" * 64], capture_output=True,
                                  text=True, timeout=30)
    assert wrong_anchor.returncode != 0
    assert "external manifest hash mismatch" in wrong_anchor.stderr
    extra = bundle / "unexpected.bin"
    extra.write_bytes(b"synthetic-extra")
    extra_result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert extra_result.returncode != 0
    assert "file set mismatch" in extra_result.stderr
    extra.unlink()  # disposable pytest fixture only
    with pytest.raises(FileExistsError):
        save_development_bundle(bundle, result, images,
                                [np.linalg.inv(matrix) for matrix in truth])
    source_file = bundle / "000001-source.npy"
    original_source = source_file.read_bytes()
    data = bytearray(original_source)
    data[-1] ^= 0xFF
    source_file.write_bytes(data)  # disposable pytest fixture only
    altered = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert altered.returncode != 0
    assert "hash or size mismatch" in altered.stderr
    source_file.write_bytes(original_source)  # disposable fixture restoration
    valid_file = bundle / "000001-valid.npy"
    original_valid = valid_file.read_bytes()
    changed_valid = bytearray(original_valid)
    changed_valid[-1] ^= 0x01
    valid_file.write_bytes(changed_valid)
    assert subprocess.run(command, capture_output=True, timeout=30).returncode != 0
    valid_file.write_bytes(original_valid)
    ledger_file = bundle / "ledger.json"
    original_ledger = ledger_file.read_bytes()
    changed_ledger = json.loads(original_ledger)
    changed_ledger["records"][1]["reference_index"] = 2
    ledger_file.write_text(json.dumps(changed_ledger), encoding="utf-8")
    assert subprocess.run(command, capture_output=True, timeout=30).returncode != 0
    ledger_file.write_bytes(original_ledger)
    valid_file.unlink()  # disposable fixture only
    missing = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert missing.returncode != 0
    assert "file set mismatch" in missing.stderr


def test_synthetic_zero_jitter_and_all_reject_are_not_vacuous_pass():
    source = np.random.default_rng(5507).integers(0, 256, (64, 96), dtype=np.uint8)
    frames = [source, source.copy(), source.copy()]
    result = process_sequence(frames, ["a", "b", "c"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    scored = score_sequence(result, frames, [np.eye(3)] * 3)
    assert scored["registered_non_reference"] == 0
    assert scored["all_non_reference_rejected"]
    assert scored["segments"][0]["jitter_reduction"] is None
    assert scored["status"] != "PASS"
