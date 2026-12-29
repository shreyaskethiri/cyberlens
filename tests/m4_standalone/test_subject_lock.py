"""Synthetic development tests; they do not establish P8 field acceptance."""

import cv2
import numpy as np
import pytest

from m4_standalone.subject_lock import lock_subject_translation


def _scene(seed=17):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (112, 144), dtype=np.uint8)


def test_synthetic_integer_subject_motion_has_named_forward_transforms_and_crops():
    reference = _scene()
    moved = cv2.warpAffine(reference, np.float32([[1, 0, 3], [0, 1, -2]]),
                           (144, 112), flags=cv2.INTER_NEAREST)
    before = reference.copy()
    rows = list(lock_subject_translation(reference, [reference, moved], (34, 30, 48, 42)))
    assert [row.status for row in rows] == ["REFERENCE", "LOCKED"]
    assert rows[1].reference_to_current.source_space == "reference"
    assert rows[1].reference_to_current.destination_space == "current"
    assert rows[1].reference_to_current.map_points((34, 30)) == pytest.approx((37, 28), abs=0.1)
    assert np.array_equal(rows[1].crop, rows[0].crop)
    assert np.array_equal(reference, before)


def test_synthetic_low_texture_and_repeated_patterns_fail_closed():
    flat = np.full((112, 144), 70, dtype=np.uint8)
    rows = list(lock_subject_translation(flat, [flat, flat], (34, 30, 48, 42)))
    assert rows[1].status == "UNRELIABLE"
    assert rows[1].reason == "LOW_TEXTURE_REFERENCE"
    assert rows[1].crop is None
    checker = np.indices((112, 144)).sum(axis=0).astype(np.uint8) % 2 * 255
    repeated = list(lock_subject_translation(checker, [checker, checker], (34, 30, 48, 42)))
    assert repeated[1].status == "UNRELIABLE"
    assert repeated[1].reason == "AMBIGUOUS_PATTERN"


def test_synthetic_invalid_roi_and_first_frame_are_rejected():
    frame = _scene()
    with pytest.raises(ValueError, match="Subject ROI"):
        list(lock_subject_translation(frame, [frame], (140, 30, 48, 42)))
    with pytest.raises(ValueError, match="First subject-lock frame"):
        list(lock_subject_translation(frame, [np.zeros_like(frame)], (34, 30, 48, 42)))


def test_synthetic_textured_subpixel_translation_development_cases():
    errors = []
    for seed in range(20):
        reference = cv2.GaussianBlur(_scene(seed), (5, 5), 1.0)
        current = cv2.warpAffine(
            reference, np.float32([[1, 0, 2.25], [0, 1, -1.5]]),
            (144, 112), flags=cv2.INTER_LINEAR,
        )
        result = list(lock_subject_translation(
            reference, [reference, current], (34, 30, 48, 42),
        ))[1]
        assert result.status == "LOCKED"
        measured = result.reference_to_current.matrix[:2, 2]
        errors.append(float(np.linalg.norm(measured - [2.25, -1.5])))
    assert max(errors) < 0.1


def test_synthetic_occluded_subject_is_not_locked():
    reference = _scene()
    unrelated = _scene(seed=99)
    result = list(lock_subject_translation(
        reference, [reference, unrelated], (34, 30, 48, 42),
    ))[1]
    assert result.status == "UNRELIABLE"
    assert result.crop is None


def test_synthetic_subject_reacquired_after_two_occluded_frames():
    reference = _scene()
    occluded = np.zeros_like(reference)
    moved = cv2.warpAffine(reference, np.float32([[1, 0, 24], [0, 1, 0]]),
                           (144, 112), flags=cv2.INTER_NEAREST)
    results = list(lock_subject_translation(
        reference, [reference, occluded, occluded, moved], (34, 30, 48, 42),
    ))
    assert [row.status for row in results] == [
        "REFERENCE", "UNRELIABLE", "UNRELIABLE", "REACQUIRED",
    ]
    assert results[1].crop is None and results[2].crop is None
    assert results[3].reference_to_current.map_points((34, 30)) == pytest.approx(
        (58, 30), abs=0.1,
    )


def test_synthetic_reacquisition_bounds_and_ambiguous_candidate_fail_closed():
    reference = _scene()
    with pytest.raises(ValueError, match="Reacquisition bounds"):
        list(lock_subject_translation(reference, [reference], (34, 30, 48, 42),
                                      reacquire_radius_px=11))
    unrelated = _scene(seed=99)
    results = list(lock_subject_translation(
        reference, [reference, unrelated, unrelated, unrelated], (34, 30, 48, 42),
    ))
    assert all(row.status == "UNRELIABLE" and row.crop is None for row in results[1:])
