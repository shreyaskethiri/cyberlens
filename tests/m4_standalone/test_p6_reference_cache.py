"""Synthetic development checks for P6 reference feature reuse."""

from unittest.mock import patch

import cv2
import numpy as np
import pytest

import m4_standalone.p4_pipeline as pipeline
from m4_standalone.p4_reliability import ReliabilityPolicy, decide, measure
from m4_standalone.sequence import process_sequence


def _frames():
    rng = np.random.default_rng(6191)
    base = cv2.GaussianBlur(rng.integers(0, 256, (128, 160), dtype=np.uint8), (3, 3), .6)
    return [cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]), (160, 128),
                           flags=cv2.INTER_NEAREST) for dx, dy in ((0, 0), (2, 1), (-2, -1))]


def test_synthetic_prepared_reference_matches_uncached_geometry_and_decision():
    frames = _frames()
    mask = np.ones(frames[0].shape, dtype=bool)
    case = {"source": frames[0], "destination": frames[1], "seed": 1}
    baseline, old_matches = pipeline.actual_estimate(case, source_mask=mask, destination_mask=mask)
    prepared = pipeline.prepare_source_features(frames[0], mask)
    cached, new_matches = pipeline.actual_estimate(case, source_mask=mask,
                                                   destination_mask=mask, prepared_source=prepared)
    assert old_matches == new_matches
    assert baseline.status == cached.status
    assert np.array_equal(baseline.inlier_mask, cached.inlier_mask)
    np.testing.assert_array_equal(baseline.homography.matrix, cached.homography.matrix)
    policy = ReliabilityPolicy(.75, .5, .25, .85)
    old = decide(measure(baseline, old_matches, *frames[:2],
                         source_space="source", destination_space="destination"), policy)
    new = decide(measure(cached, new_matches, *frames[:2],
                         source_space="source", destination_space="destination"), policy)
    assert old == new


def test_synthetic_prepared_reference_rejects_changed_source_and_mask():
    frames = _frames()
    mask = np.ones(frames[0].shape, dtype=bool)
    prepared = pipeline.prepare_source_features(frames[0], mask)
    changed = frames[0].copy()
    changed[0, 0] ^= 1
    with pytest.raises(ValueError, match="do not match"):
        pipeline.actual_estimate({"source": changed, "destination": frames[1], "seed": 1},
                                 source_mask=mask, destination_mask=mask, prepared_source=prepared)
    changed_mask = mask.copy()
    changed_mask[0, 0] = False
    with pytest.raises(ValueError, match="do not match"):
        pipeline.actual_estimate({"source": frames[0], "destination": frames[1], "seed": 1},
                                 source_mask=changed_mask, destination_mask=mask,
                                 prepared_source=prepared)
    prepared.features.descriptors[0, 0] += 1
    with pytest.raises(ValueError, match="do not match"):
        pipeline.actual_estimate({"source": frames[0], "destination": frames[1], "seed": 1},
                                 source_mask=mask, destination_mask=mask, prepared_source=prepared)


def test_synthetic_sequence_detects_reference_once_per_segment():
    frames = _frames()
    original = pipeline.detect_features
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["coordinate_space"])
        return original(*args, **kwargs)

    with patch.object(pipeline, "detect_features", counted):
        result = process_sequence(frames, ["a", "b", "c"], [0., .04, .08],
                                  nominal_interval=.04, infer_foreground=False)
    assert result.scene_ids == (0, 0, 0)
    assert calls == ["source", "destination", "destination"]
