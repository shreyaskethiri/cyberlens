"""Synthetic checks for exact, bounded P6 temporal intermediates."""

import numpy as np

from m4_standalone import temporal
from reports.m4_standalone.p6_continuous_endurance import _continuous_case


def test_synthetic_median_tile_size_does_not_change_inferred_masks(monkeypatch):
    frames, _ = _continuous_case(16, 9305, (128, 160))
    expected_masks, expected_shifts = temporal.infer_translation_compensated_masks(frames)
    monkeypatch.setattr(temporal, "_MEDIAN_TILE_BYTES", 1024)
    actual_masks, actual_shifts = temporal.infer_translation_compensated_masks(frames)
    assert actual_shifts == expected_shifts
    assert all(np.array_equal(a, b) for a, b in zip(actual_masks, expected_masks))


def test_synthetic_static_event_mask_reuse_matches_per_frame_zero_masks(monkeypatch):
    frames, _ = _continuous_case(8, 9305, (128, 160))
    pts = [i * .04 for i in range(len(frames))]
    original = temporal.analysis_mask
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(temporal, "analysis_mask", counted)
    shared_events = temporal.detect_events(frames, pts, nominal_interval=.04)
    assert len(calls) == 1
    calls.clear()
    zero_masks = [np.zeros(frames[0].shape, dtype=bool) for _ in frames]
    per_frame_events = temporal.detect_events(frames, pts, nominal_interval=.04,
                                              moving_masks=zero_masks)
    assert len(calls) == len(frames)
    assert shared_events == per_frame_events


def test_synthetic_compensated_mask_shape_mismatch_still_fails_closed():
    frames, _ = _continuous_case(3, 9305, (128, 160))
    try:
        temporal.infer_translation_compensated_masks([frames[0], frames[1][:, :-1], frames[2]])
    except ValueError as exc:
        assert "requires 3+" in str(exc)
    else:
        raise AssertionError("mismatched image dimensions were accepted")
