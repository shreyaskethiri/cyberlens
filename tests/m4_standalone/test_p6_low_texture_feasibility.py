"""Synthetic development-only observability checks; no production fallback."""

import numpy as np

from reports.m4_standalone.p6_low_texture_feasibility import case, estimate
from m4_standalone.features import FeatureConfig, detect_features


def test_synthetic_uniform_motion_is_unobservable_from_pixels():
    source, target, truth, observable = case("uniform", 0)
    assert truth != (0, 0) and not observable
    assert np.array_equal(source, target)


def test_synthetic_periodic_motion_is_ambiguous_modulo_period():
    source, target, truth, observable = case("periodic", 0)
    assert truth == (8, 0) and not observable
    assert np.array_equal(source, target)


def test_synthetic_development_estimator_direction_on_textured_translation():
    source = np.random.default_rng(6681).integers(0, 256, (128, 160), dtype=np.uint8)
    target = np.roll(source, (2, -3), axis=(0, 1))
    for method in ("phase", "gradient_phase"):
        row = estimate(method, source, target)
        assert row["status"] == "ESTIMATED"
        assert abs(row["dx"] + 3) < .1
        assert abs(row["dy"] - 2) < .1


def test_synthetic_recoverable_low_contrast_has_no_sift_features_but_phase_evidence():
    source, target, truth, observable = case("recoverable", 0)
    config = FeatureConfig("sift", max_features=1500, sift_enable_precise_upscale=False)
    assert observable and detect_features(source, coordinate_space="source", config=config).count == 0
    row = estimate("phase", source, target)
    assert row["status"] == "ESTIMATED"
    assert np.hypot(row["dx"] - truth[0], row["dy"] - truth[1]) < .3


def test_synthetic_periodic_ecc_response_does_not_prove_correct_motion():
    source, target, truth, observable = case("periodic", 0)
    row = estimate("ecc", source, target)
    assert not observable and np.array_equal(source, target)
    assert row["status"] == "ESTIMATED" and row["response"] > .99
    assert np.hypot(row["dx"] - truth[0], row["dy"] - truth[1]) > 1
