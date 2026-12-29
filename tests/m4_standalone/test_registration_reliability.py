"""Synthetic tests for operational registration reliability and failure reasons."""

from dataclasses import replace

import numpy as np
import pytest

from m4_standalone.matching import FeatureMatch, MatchResult
from m4_standalone.registration import RegistrationConfig, estimate_homography
from m4_standalone.registration_quality import (
    ReliabilityConfig,
    ReliabilityError,
    assess_registration,
)


def _points(rows=5, columns=6, *, x0=10, y0=8, dx=20, dy=17):
    return np.asarray(
        [[x0 + column * dx, y0 + row * dy] for row in range(rows) for column in range(columns)],
        dtype=np.float64,
    )


def _matches(source, destination, *, status="MATCHED"):
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    destination = np.asarray(destination, dtype=np.float64).reshape(-1, 2)
    records = tuple(
        FeatureMatch(i, i, 0.0, tuple(source[i]), tuple(destination[i]))
        for i in range(len(source))
    )
    return MatchResult(
        detector="sift",
        distance_metric="L2",
        source_space="source",
        destination_space="destination",
        matches=records,
        status=status,
        reason=None if status == "MATCHED" else "no usable descriptor correspondences",
        metadata={
            "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
            "match_direction": "source_to_destination",
            "source_count": len(source),
            "destination_count": len(destination),
        },
    )


def _estimate(source, destination, *, config=None):
    return estimate_homography(
        _matches(source, destination),
        config=config or RegistrationConfig(reprojection_threshold_px=1.0, max_iterations=2000),
    )


def test_synthetic_well_supported_registration_is_algorithmically_reliable():
    source = _points()
    destination = source + [12.0, 5.0]
    estimate = _estimate(source, destination)

    result = assess_registration(
        estimate,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
    )

    assert result.status == "RELIABLE"
    assert result.failure_codes == ()
    assert result.inlier_ratio == 1.0
    assert result.source_spatial_coverage > 0.01
    assert result.destination_spatial_coverage > 0.01
    assert result.diagnostics["decision_scope"] == "algorithmic_reliability_only_not_ground_truth_accuracy"
    assert result.diagnostics["threshold_classification"] == "proposed_operational_heuristics_not_approved_acceptance_thresholds"


def test_synthetic_minimal_homography_support_is_not_reliable_by_default():
    source = np.array([[0, 0], [80, 0], [80, 60], [0, 60]], dtype=np.float64)
    estimate = _estimate(source, source + [2, 3])

    result = assess_registration(
        estimate,
        source_image_size_hw=(100, 120),
        destination_image_size_hw=(100, 120),
    )

    assert estimate.status == "ESTIMATED"
    assert result.status == "UNRELIABLE"
    assert "INSUFFICIENT_INLIER_SUPPORT" in result.failure_codes


def test_synthetic_low_inlier_ratio_fails_operational_reliability_gate():
    source = _points(rows=6, columns=7)
    destination = source + [9.0, -4.0]
    destination[::4] += [55.0, -39.0]
    estimate = _estimate(source, destination)
    result = assess_registration(
        estimate,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
        config=ReliabilityConfig(minimum_inlier_ratio=0.9),
    )
    assert estimate.status == "ESTIMATED"
    assert result.status == "UNRELIABLE"
    assert result.inlier_ratio < 0.9
    assert "LOW_INLIER_RATIO" in result.failure_codes


def test_synthetic_excessive_outliers_fail_default_ratio_gate():
    rng = np.random.default_rng(171)
    true_source = np.asarray(
        [[10 + column * 25, 10 + row * 23] for row in range(4) for column in range(5)],
        dtype=np.float64,
    )
    outlier_source = rng.uniform([0.0, 0.0], [150.0, 110.0], size=(80, 2))
    source = np.vstack((true_source, outlier_source))
    destination = np.vstack(
        (true_source + [7.0, -4.0], rng.uniform([0.0, 0.0], [150.0, 110.0], size=(80, 2)))
    )
    estimate = _estimate(
        source,
        destination,
        config=RegistrationConfig(
            method="USAC", reprojection_threshold_px=0.5, max_iterations=10000, random_seed=17
        ),
    )
    result = assess_registration(
        estimate,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
    )
    assert estimate.status == "ESTIMATED"
    assert estimate.inlier_count == 20
    assert result.status == "UNRELIABLE"
    assert result.inlier_ratio == 0.2
    assert "LOW_INLIER_RATIO" in result.failure_codes


def test_synthetic_clustered_inliers_fail_spatial_distribution_gate():
    source = _points(rows=4, columns=4, x0=20, y0=20, dx=2, dy=2)
    estimate = _estimate(source, source + [3.0, 2.0])
    result = assess_registration(
        estimate,
        source_image_size_hw=(1000, 1000),
        destination_image_size_hw=(1000, 1000),
    )
    assert estimate.status == "ESTIMATED"
    assert result.status == "UNRELIABLE"
    assert "INSUFFICIENT_SOURCE_SPATIAL_COVERAGE" in result.failure_codes
    assert "INSUFFICIENT_DESTINATION_SPATIAL_COVERAGE" in result.failure_codes


def test_synthetic_residual_limit_is_operational_and_configurable():
    source = _points(rows=6, columns=7)
    rng = np.random.default_rng(2901)
    destination = source + [8.0, -5.0] + rng.normal(0, 0.25, source.shape)
    estimate = _estimate(source, destination)
    result = assess_registration(
        estimate,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
        config=ReliabilityConfig(maximum_inlier_rmse_px=0.01),
    )
    assert estimate.status == "ESTIMATED"
    assert result.status == "UNRELIABLE"
    assert "INLIER_RMSE_EXCEEDS_OPERATIONAL_LIMIT" in result.failure_codes


def test_synthetic_residual_diagnostics_must_match_the_forward_homography():
    source = _points()
    estimate = _estimate(source, source + [3.0, -2.0])
    altered_residuals = estimate.residuals_px.copy()
    altered_residuals[0] += 0.25
    altered = replace(estimate, residuals_px=altered_residuals)
    result = assess_registration(
        altered,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
    )
    assert result.status == "UNRELIABLE"
    assert "RESIDUAL_ARRAY_DOES_NOT_MATCH_HOMOGRAPHY" in result.failure_codes


def test_synthetic_out_of_bounds_correspondence_cannot_be_reliable():
    source = _points()
    estimate = _estimate(source, source + [2.0, 1.0])
    records = list(estimate.matches)
    records[0] = replace(records[0], source_point_xy=(-1.0, 5.0))
    altered = replace(estimate, matches=tuple(records))
    result = assess_registration(
        altered,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
    )
    assert result.status == "UNRELIABLE"
    assert "FEATURE_COORDINATE_OUT_OF_BOUNDS_OR_MALFORMED" in result.failure_codes


def test_synthetic_forward_horizon_crossing_is_not_reliable():
    source = _points(rows=4, columns=4, x0=3, y0=5, dx=5, dy=10)
    denominator = 1.0 - 0.025 * source[:, 0]
    destination = np.column_stack((source[:, 0] / denominator, source[:, 1] / denominator))
    estimate = _estimate(source, destination)
    result = assess_registration(
        estimate,
        source_image_size_hw=(100, 100),
        destination_image_size_hw=(100, 100),
    )
    assert estimate.status == "ESTIMATED"
    assert result.status == "UNRELIABLE"
    assert "SOURCE_DOMAIN_HORIZON_CROSSING" in result.failure_codes


def test_synthetic_estimation_failure_propagates_without_identity_fallback():
    source = _points(rows=1, columns=3)
    failed_estimate = estimate_homography(_matches(source, source + [2, 3]))
    result = assess_registration(
        failed_estimate,
        source_image_size_hw=(120, 160),
        destination_image_size_hw=(120, 160),
    )
    assert failed_estimate.status == "ESTIMATION_FAILED"
    assert failed_estimate.homography is None
    assert result.status == "UNRELIABLE"
    assert "ESTIMATOR_FAILED" in result.failure_codes
    assert "INSUFFICIENT_INLIER_SUPPORT" in result.failure_codes


def test_synthetic_repeated_descriptor_pattern_failure_is_not_relabelled_reliable():
    source = _points(rows=2, columns=3)
    result = estimate_homography(_matches(source, source + [1, 1], status="INSUFFICIENT_MATCHES"))
    assessment = assess_registration(
        result,
        source_image_size_hw=(100, 100),
        destination_image_size_hw=(100, 100),
    )
    assert result.status == "ESTIMATION_FAILED"
    assert result.homography is None
    assert assessment.status == "UNRELIABLE"
    assert "ESTIMATOR_FAILED" in assessment.failure_codes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_inliers": 3},
        {"minimum_inlier_ratio": 1.1},
        {"minimum_spatial_coverage": -0.1},
        {"maximum_inlier_rmse_px": 0},
        {"maximum_homography_condition": float("inf")},
    ],
)
def test_synthetic_invalid_reliability_configuration_is_rejected(kwargs):
    with pytest.raises(ReliabilityError):
        ReliabilityConfig(**kwargs)


def test_synthetic_invalid_image_dimensions_are_rejected():
    source = _points()
    estimate = _estimate(source, source + [2, 3])
    with pytest.raises(ReliabilityError, match="integer dimensions"):
        assess_registration(
            estimate,
            source_image_size_hw=(1, 100),
            destination_image_size_hw=(100, 100),
        )
