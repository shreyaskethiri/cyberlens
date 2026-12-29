"""Synthetic and controlled tests for robust homography estimation."""

from dataclasses import replace

import numpy as np
import pytest

from m4_standalone.matching import FeatureMatch, MatchResult
from m4_standalone.registration import RegistrationConfig, RegistrationError, estimate_homography


def _match_result(source, destination, *, direction="source_to_destination", source_count=None, destination_count=None):
    source = np.asarray(source, dtype=np.float64).reshape(-1, 2)
    destination = np.asarray(destination, dtype=np.float64).reshape(-1, 2)
    assert len(source) == len(destination)
    matches = tuple(
        FeatureMatch(i, i, 0.0, tuple(source[i]), tuple(destination[i]))
        for i in range(len(source))
    )
    return MatchResult(
        detector="sift",
        distance_metric="L2",
        source_space="src",
        destination_space="dst",
        matches=matches,
        status="MATCHED",
        reason=None,
        metadata={
            "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
            "match_direction": direction,
            "source_count": len(source) if source_count is None else source_count,
            "destination_count": len(destination) if destination_count is None else destination_count,
        },
    )


def _grid_points(rows=5, columns=6, *, x0=10, y0=8, dx=20, dy=17):
    return np.asarray(
        [[x0 + column * dx, y0 + row * dy] for row in range(rows) for column in range(columns)],
        dtype=np.float64,
    )


def test_synthetic_ransac_recovers_independent_forward_translation():
    source = _grid_points()
    destination = source + np.array([13.25, -7.5])
    matches = _match_result(source, destination)

    result = estimate_homography(
        matches,
        config=RegistrationConfig(
            method="RANSAC", reprojection_threshold_px=0.25, confidence=0.999, max_iterations=1000
        ),
    )

    assert result.status == "ESTIMATED"
    assert result.homography is not None
    assert result.homography.source_space == "src"
    assert result.homography.destination_space == "dst"
    assert result.diagnostics["transform_direction"] == "forward_source_to_destination"
    np.testing.assert_allclose(
        result.homography.map_points([[0.0, 0.0], [100.0, 60.0], [47.5, 32.25]]),
        np.array([[0.0, 0.0], [100.0, 60.0], [47.5, 32.25]]) + [13.25, -7.5],
        atol=1e-7,
        rtol=0.0,
    )
    assert result.inlier_mask.shape == (len(source),)
    assert result.inlier_mask.all()
    assert result.inlier_count == len(source)
    assert result.rmse_inlier_residual_px is not None and result.rmse_inlier_residual_px < 1e-7


def test_synthetic_usac_seeded_run_is_repeatable_in_this_opencv_build():
    source = _grid_points()
    destination = source @ np.array([[1.01, 0.02], [-0.015, 0.99]]).T + [8.0, 4.0]
    destination[::5] += np.array([45.0, -38.0])
    matches = _match_result(source, destination)
    config = RegistrationConfig(
        method="USAC", reprojection_threshold_px=1.0, confidence=0.999,
        max_iterations=1500, random_seed=7081,
    )

    first = estimate_homography(matches, config=config)
    second = estimate_homography(matches, config=config)

    assert first.status == second.status == "ESTIMATED"
    np.testing.assert_array_equal(first.inlier_mask, second.inlier_mask)
    np.testing.assert_allclose(first.homography.matrix, second.homography.matrix, atol=0.0, rtol=0.0)
    assert first.diagnostics["random_seed"] == 7081
    assert first.inlier_count == len(source) - len(source[::5])


@pytest.mark.parametrize("method", ["RANSAC", "USAC"])
def test_synthetic_noisy_correspondences_retain_residual_diagnostics(method):
    source = _grid_points(rows=6, columns=7)
    rng = np.random.default_rng(905)
    destination = source + [6.0, -9.0] + rng.normal(0.0, 0.15, source.shape)
    result = estimate_homography(
        _match_result(source, destination),
        config=RegistrationConfig(method=method, reprojection_threshold_px=1.0, max_iterations=2000, random_seed=91 if method == "USAC" else None),
    )
    assert result.status == "ESTIMATED"
    assert result.inlier_count >= 4
    assert len(result.residuals_px) == len(source)
    assert result.median_inlier_residual_px is not None
    assert result.rmse_inlier_residual_px is not None
    assert result.max_inlier_residual_px is not None
    assert np.isfinite(result.residuals_px[result.inlier_mask]).all()


def test_synthetic_controlled_outliers_are_excluded_in_original_match_order():
    source = _grid_points(rows=6, columns=7)
    destination = source + [11.0, 5.0]
    outlier_indices = np.arange(0, len(source), 4)
    destination[outlier_indices] += np.array([57.0, -41.0])
    result = estimate_homography(
        _match_result(source, destination),
        config=RegistrationConfig(method="RANSAC", reprojection_threshold_px=0.75, confidence=0.999, max_iterations=3000),
    )
    assert result.status == "ESTIMATED"
    assert result.inlier_mask.shape == (len(source),)
    assert not result.inlier_mask[outlier_indices].any()
    assert result.inlier_mask.sum() == len(source) - len(outlier_indices)
    assert result.matches[0].source_index == 0
    assert result.inlier_mask.flags.writeable is False


def test_synthetic_minimal_four_noncollinear_pairs_can_estimate():
    source = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], dtype=np.float64)
    destination = source + [2, 3]
    result = estimate_homography(
        _match_result(source, destination),
        config=RegistrationConfig(reprojection_threshold_px=0.1, max_iterations=100),
    )
    assert result.status == "ESTIMATED"
    assert result.inlier_count == 4


def test_synthetic_insufficient_collinear_duplicate_and_wrong_direction_inputs_fail_explicitly():
    collinear = np.column_stack((np.arange(6, dtype=float), 2 * np.arange(6, dtype=float)))
    duplicate = _grid_points(rows=2, columns=3)
    cases = [
        (_match_result(_grid_points(1, 3), _grid_points(1, 3)), "INSUFFICIENT_CORRESPONDENCES"),
        (_match_result(collinear, collinear + [1, 2]), "DEGENERATE_CORRESPONDENCES"),
        (_match_result(duplicate, np.repeat([[1.0, 1.0]], len(duplicate), axis=0)), "INSUFFICIENT_AFTER_DUPLICATE_FILTER"),
        (_match_result(_grid_points(), _grid_points() + [1, 2], direction="destination_to_source"), "INVALID_MATCH_INPUT"),
    ]
    for matches, expected_code in cases:
        result = estimate_homography(matches)
        assert result.status == "ESTIMATION_FAILED"
        assert result.homography is None
        assert result.failure_code == expected_code
        assert result.inlier_count == 0


def test_synthetic_duplicate_coordinates_are_filtered_without_losing_original_alignment():
    source = _grid_points(rows=3, columns=3)
    destination = source + np.array([6.0, -4.0])
    source = np.vstack((source, source[2]))
    destination = np.vstack((destination, destination[2]))
    matches = _match_result(source, destination)

    result = estimate_homography(
        matches,
        config=RegistrationConfig(method="USAC", random_seed=20261124),
    )

    assert result.status == "ESTIMATED"
    assert result.match_count == 10
    assert result.inlier_mask.shape == (10,)
    assert result.diagnostics["estimation_input_count"] == 9
    assert result.diagnostics["duplicate_coordinate_rejections"] == 1
    assert result.diagnostics["estimation_match_indices"] == list(range(9))
    assert not result.inlier_mask[9]
    assert result.inlier_mask[:9].all()
    np.testing.assert_allclose(result.homography.matrix, [[1, 0, 6], [0, 1, -4], [0, 0, 1]], atol=1e-8)


def test_synthetic_near_singular_mapping_is_rejected_as_degenerate():
    source = _grid_points(rows=5, columns=6)
    destination = source.copy()
    destination[:, 1] *= 1.0e-15
    result = estimate_homography(_match_result(source, destination))
    assert result.status == "ESTIMATION_FAILED"
    assert result.homography is None
    assert result.failure_code == "DEGENERATE_CORRESPONDENCES"


def test_synthetic_bad_indices_and_duplicate_match_indices_fail_closed():
    points = _grid_points(rows=2, columns=3)
    valid = _match_result(points, points + [2, 3])
    out_of_range = replace(valid, matches=(replace(valid.matches[0], source_index=99),) + valid.matches[1:])
    duplicate = replace(valid, matches=(valid.matches[0], replace(valid.matches[1], source_index=0)) + valid.matches[2:])
    invalid_index_result = estimate_homography(out_of_range)
    duplicate_index_result = estimate_homography(duplicate)
    assert invalid_index_result.status == "ESTIMATION_FAILED"
    assert invalid_index_result.failure_code == "INVALID_MATCH_INPUT"
    assert duplicate_index_result.status == "ESTIMATION_FAILED"
    assert duplicate_index_result.failure_code == "DEGENERATE_CORRESPONDENCES"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "LMEDS"},
        {"reprojection_threshold_px": 0.0},
        {"confidence": 1.0},
        {"max_iterations": 0},
        {"method": "RANSAC", "random_seed": 5},
        {"method": "USAC", "random_seed": 2**31},
    ],
)
def test_synthetic_invalid_estimator_configuration_is_rejected(kwargs):
    with pytest.raises(RegistrationError):
        RegistrationConfig(**kwargs)


def test_synthetic_estimator_does_not_substitute_identity_on_failure():
    points = _grid_points(rows=1, columns=3)
    result = estimate_homography(_match_result(points, points + [25, 9]))
    assert result.status == "ESTIMATION_FAILED"
    assert result.homography is None
    assert result.failure_code == "INSUFFICIENT_CORRESPONDENCES"
