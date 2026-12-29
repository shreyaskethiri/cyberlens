"""Synthetic-only checks for the diagnostic stress-set generator."""

import numpy as np
import pytest

from m4_standalone.stress_evaluation import (
    STRESS_CONDITIONS,
    StressProtocolError,
    _make_stress_case,
    _motion_bin,
)


@pytest.mark.parametrize("condition", STRESS_CONDITIONS)
def test_synthetic_stress_condition_reproduces_images_and_ground_truth(condition):
    first, _ = _make_stress_case(731, "translation", condition, 0)
    second, _ = _make_stress_case(731, "translation", condition, 0)
    assert first.source_image.dtype == np.uint8
    assert first.destination_image.dtype == np.uint8
    assert first.source_image.shape == first.destination_image.shape == (256, 320, 3)
    assert np.array_equal(first.source_image, second.source_image)
    assert np.array_equal(first.destination_image, second.destination_image)
    assert np.array_equal(first.ground_truth.matrix, second.ground_truth.matrix)
    assert first.ground_truth.source_space == "source"
    assert first.ground_truth.destination_space == "destination"


def test_synthetic_stress_overlap_condition_has_seventy_percent_valid_geometry():
    case, parameters = _make_stress_case(732, "projective", "overlap_70", 0)
    assert case.metadata["transform_kind"] == "translation"
    assert parameters["expected_geometric_overlap_fraction"] == 0.70
    assert float(case.valid_mask.mean()) == pytest.approx(0.70, abs=1 / (256 * 320))


def test_synthetic_stress_motion_bins_are_fixed_and_half_open():
    assert _motion_bin(0.0) == "0_to_lt5"
    assert _motion_bin(4.999) == "0_to_lt5"
    assert _motion_bin(5.0) == "5_to_lt15"
    assert _motion_bin(15.0) == "15_to_lt30"
    assert _motion_bin(30.0) == "30_or_more"
