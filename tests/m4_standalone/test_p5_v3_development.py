"""Synthetic P5 V3 development checks; never held-out or real-media evidence."""

import cv2
import numpy as np
import pytest

from m4_standalone.p4_data import corner_error, generate_case
from m4_standalone.p4_pipeline import actual_estimate
from m4_standalone.temporal import (
    analysis_mask, detect_events, duplicate_evidence, infer_moving_masks,
    scene_ids_from_events,
)
from reports.m4_standalone.p5_v3_cases import CONDITIONS, digest, make_case


def _synthetic_pair(seed):
    rng = np.random.default_rng(np.random.SeedSequence([0x50350003, seed]))
    source = rng.integers(20, 200, (64, 96), dtype=np.uint8)
    foreground = source.copy()
    foreground[8:56, 12:84] = 255 - foreground[8:56, 12:84]
    clear_cut = rng.integers(20, 200, source.shape, dtype=np.uint8)
    return source, foreground, clear_cut


def test_synthetic_p5_v3_local_foreground_is_uncertain_not_confirmed():
    for seed in range(1, 101):  # development seeds only
        source, foreground, clear_cut = _synthetic_pair(seed)
        events = detect_events([source, foreground], [0., .04], nominal_interval=.04)
        assert "scene_cut" not in {event.kind for event in events}
        assert "scene_cut_candidate" in {event.kind for event in events}
        assert scene_ids_from_events(2, events) == (0, 1)
        clear = detect_events([source, clear_cut], [0., .04], nominal_interval=.04)
        assert "scene_cut" in {event.kind for event in clear}


def test_synthetic_p5_v3_blurred_clear_cut_survives_spatial_safety_rule():
    for seed in range(1, 101):
        for variant in (0, 1):
            case = make_case(seed, "cut_clear", variant)
            positive = detect_events(
                [case["source"], case["positive"]], case["pts_positive"],
                nominal_interval=.04)
            negative = detect_events(
                [case["source"], case["negative"]], case["pts_negative"],
                nominal_interval=.04)
            assert "scene_cut" in {event.kind for event in positive}
            assert "scene_cut" not in {event.kind for event in negative}


def test_synthetic_p5_v3_subtle_cut_and_foreground_remain_uncertain():
    for seed in range(1, 101):
        for variant in (0, 1):
            case = make_case(seed, "cut_subtle", variant)
            positive = detect_events(
                [case["source"], case["positive"]], case["pts_positive"],
                nominal_interval=.04)
            negative = detect_events(
                [case["source"], case["negative"]], case["pts_negative"],
                nominal_interval=.04)
            assert "scene_cut_candidate" in {event.kind for event in positive}
            assert "scene_cut_candidate" in {event.kind for event in negative}
            assert "scene_cut" not in {event.kind for event in positive + negative}


def test_synthetic_p5_v3_same_observation_supports_opposite_latent_histories():
    for seed in range(1, 101):
        for variant in (0, 1):
            case = make_case(seed, "cut_subtle", variant)
            visible = [case["source"], case["positive"], case["positive"].copy()]
            cut_history = [image.copy() for image in visible]
            persistent_occluder_history = [image.copy() for image in visible]
            pts = [0., .04, .08]
            assert [digest(x) for x in cut_history] == [
                digest(x) for x in persistent_occluder_history]
            cut_observation = detect_events(cut_history, pts, nominal_interval=.04)
            foreground_observation = detect_events(
                persistent_occluder_history, pts, nominal_interval=.04)
            assert cut_observation == foreground_observation
            assert any(e.kind == "scene_cut_candidate" and e.current == 1
                       for e in cut_observation)
            assert not any(e.kind == "scene_cut" and e.current == 1
                           for e in cut_observation)


def test_synthetic_p5_v3_temporal_semantics_and_fail_closed_pts():
    source, _, _ = _synthetic_pair(1)
    changed = np.clip(source.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    events = detect_events([source, source.copy(), changed], [0., .04, .12],
                           nominal_interval=.04)
    assert {(e.kind, e.previous, e.current) for e in events} == {
        ("duplicate", 0, 1), ("gap", 1, 2)}
    assert duplicate_evidence(source, changed)["capture_identity"] == "UNVERIFIED"
    with pytest.raises(ValueError, match="PTS"):
        detect_events([source, changed], [0., None], nominal_interval=.04)
    with pytest.raises(ValueError, match="nonmonotonic"):
        detect_events([source, changed], [.04, 0.], nominal_interval=.04)


def test_synthetic_p5_v3_inferred_mask_not_construction_mask_enters_registration():
    rng = np.random.default_rng(2201)
    background = cv2.GaussianBlur(
        rng.integers(20, 230, (128, 160), dtype=np.uint8), (3, 3), .7)
    frame = background.copy()
    frame[24:104, 40:120] = 255 - frame[24:104, 40:120]
    construction_truth = np.zeros(background.shape, dtype=bool)
    construction_truth[24:104, 40:120] = True
    original = frame.copy()

    inferred = infer_moving_masks([background, frame, background], threshold=20)[1]
    assert inferred.any() and not (inferred & ~construction_truth).any()
    usable = analysis_mask(background.shape, osd_roi=(0, 0, 32, 12),
                           moving_mask=inferred)
    assert usable.sum() > background.size // 2
    case = {"seed": 1, "source": background, "destination": frame}
    estimate, _ = actual_estimate(case, destination_mask=usable)
    error = corner_error(
        estimate.homography.matrix if estimate.homography else None,
        np.eye(3), background.shape)
    assert error is not None and error < .1
    assert np.array_equal(frame, original)


def test_synthetic_p5_v3_moving_camera_mask_inference_refuses_ambiguity():
    case = generate_case(1, "moving_foreground")
    with pytest.raises(ValueError, match="widespread"):
        infer_moving_masks(
            [case["source"], case["destination"], case["source"]], threshold=20)


def test_synthetic_p5_v3_static_overlay_requires_supplied_roi():
    source, _, _ = _synthetic_pair(2)
    frame = source.copy()
    cv2.putText(frame, "CAM 01", (2, 16), cv2.FONT_HERSHEY_SIMPLEX,
                .55, 255, 2)
    original = frame.copy()
    valid = analysis_mask(frame.shape, osd_roi=(0, 0, 70, 22))
    assert not valid[:22, :70].any()
    assert valid[:, 70:].all()
    assert np.array_equal(frame, original)


def test_synthetic_p5_v3_draft_generator_is_seeded_and_has_distinct_truth():
    for condition in CONDITIONS:
        first = make_case(1, condition, 0)
        repeated = make_case(1, condition, 0)
        different = make_case(2, condition, 0)
        assert digest(first["source"]) == digest(repeated["source"])
        assert digest(first["source"]) != digest(different["source"])
        assert first["positive_truth"] != first["negative_truth"]
        assert first["pts_positive"] == repeated["pts_positive"]
        assert (first["omitted_intermediate"] is not None) == (condition == "pts_gap")
        if condition == "cut_osd":
            assert first["mask_truth"].any()
            assert not first["mask_truth"][22:, :].any()
            assert not first["mask_truth"][:, 80:].any()
    with pytest.raises(ValueError, match="case key"):
        make_case(0, "cut_clear", 0)
    with pytest.raises(ValueError, match="case key"):
        make_case(1, "unknown", 0)
