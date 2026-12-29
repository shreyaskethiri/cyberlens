"""Synthetic tests for the standalone M4 geometric foundations."""

import numpy as np
import pytest

from m4_standalone.geometry import (
    Homography,
    center_aligned_resize,
    compose,
    identity_transform,
    invert,
    projective_transform,
    rotation,
    scale,
    translation,
)


def test_synthetic_mapping_is_forward_between_explicit_spaces():
    transform = translation(
        3.0, -2.0, source_space="frame-a", destination_space="frame-b"
    )
    np.testing.assert_allclose(transform.map_points([1.0, 4.0]), [4.0, 2.0])
    assert transform.source_space == "frame-a"
    assert transform.destination_space == "frame-b"


def test_synthetic_projective_mapping_normalizes_homogeneous_coordinate():
    transform = projective_transform(
        [[2.0, 0.0, 2.0], [0.0, 3.0, 3.0], [0.5, 0.0, 2.0]],
        source_space="src",
        destination_space="dst",
    )
    # (2, 1, 1) maps to (6, 6, 3), hence Cartesian (2, 2).
    np.testing.assert_allclose(transform.map_points([2.0, 1.0]), [2.0, 2.0])


def test_synthetic_geometric_translation_rotation_and_scale_contracts():
    translate = translation(4.0, -3.0, source_space="a", destination_space="b")
    np.testing.assert_allclose(translate.map_points([2.0, 5.0]), [6.0, 2.0])

    rotate = rotation(
        np.pi / 2,
        source_space="a",
        destination_space="b",
        center_xy=(1.0, 1.0),
    )
    np.testing.assert_allclose(rotate.map_points([2.0, 1.0]), [1.0, 2.0], atol=1e-14)

    enlarge = scale(2.0, 3.0, source_space="a", destination_space="b", center_xy=(1, 1))
    np.testing.assert_allclose(enlarge.map_points([2.0, 3.0]), [3.0, 7.0])


def test_synthetic_resize_uses_approved_half_pixel_center_alignment():
    resize = center_aligned_resize(2.0, source_space="small", destination_space="large")
    np.testing.assert_allclose(resize.map_points([[0.0, 0.0], [1.0, 1.0]]), [[0.5, 0.5], [2.5, 2.5]])


def test_synthetic_composition_order_and_space_labels_are_enforced():
    first = translation(2.0, 0.0, source_space="a", destination_space="b")
    second = scale(3.0, source_space="b", destination_space="c")
    combined = compose(first, second)
    assert combined.source_space == "a"
    assert combined.destination_space == "c"
    np.testing.assert_allclose(combined.map_points([1.0, 2.0]), [9.0, 6.0])
    np.testing.assert_allclose(first.then(second).matrix, combined.matrix)
    with pytest.raises(ValueError, match="destination_space"):
        compose(first, translation(1.0, 0.0, source_space="other", destination_space="c"))


def test_synthetic_inverse_round_trip_has_sub_hundredth_pixel_error():
    transform = projective_transform(
        [[1.02, -0.03, 17.5], [0.04, 0.98, -8.25], [2e-5, -3e-5, 1.0]],
        source_space="camera-1",
        destination_space="camera-2",
    )
    points = np.array(
        [[0.0, 0.0], [1.0, 1.0], [1279.0, 719.0], [640.25, 359.75], [-20.0, 90.0]],
        dtype=np.float64,
    )
    recovered = invert(transform).map_points(transform.map_points(points))
    maximum_error = float(np.max(np.linalg.norm(recovered - points, axis=1)))
    assert maximum_error < 0.01


def test_synthetic_repeated_mapping_is_deterministic():
    transform = rotation(0.123, source_space="a", destination_space="b").then(
        translation(11.0, -7.0, source_space="b", destination_space="c")
    )
    points = np.random.default_rng(20261120).uniform(-500, 500, size=(128, 2))
    first = transform.map_points(points)
    for _ in range(5):
        np.testing.assert_array_equal(transform.map_points(points), first)


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((3, 3)),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1e-18]],
        [[1, 0], [0, 1]],
        [[1, 0, 0], [0, np.nan, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1j]],
    ],
)
def test_synthetic_invalid_or_noninvertible_matrices_are_rejected(matrix):
    with pytest.raises(ValueError):
        Homography(matrix, "a", "b")


def test_synthetic_invalid_spaces_and_points_are_rejected():
    with pytest.raises(ValueError, match="source_space"):
        identity_transform(" ")
    transform = identity_transform("frame")
    for points in ([1.0], [[1.0, 2.0, 3.0]], [[np.inf, 0.0]]):
        with pytest.raises(ValueError):
            transform.map_points(points)


def test_synthetic_points_on_projective_horizon_are_rejected():
    transform = projective_transform(
        [[1, 0, 0], [0, 1, 0], [1, 0, -2]],
        source_space="src",
        destination_space="dst",
    )
    with pytest.raises(ValueError, match="horizon"):
        transform.map_points([2.0, 1.0])


@pytest.mark.parametrize(
    "transform",
    [
        translation(31.25, -17.5, source_space="src", destination_space="dst"),
        rotation(0.37, source_space="src", destination_space="dst", center_xy=(639.5, 359.5)),
        scale(1.7, 0.6, source_space="src", destination_space="dst", center_xy=(639.5, 359.5)),
        projective_transform(
            [[1.01, 0.02, 13.0], [-0.015, 0.99, 8.0], [1e-5, -2e-5, 1.0]],
            source_space="src",
            destination_space="dst",
        ),
        projective_transform(
            [[1.0, 0.08, 20.0], [0.03, 1.0, -11.0], [0.0, 0.0, 1.0]],
            source_space="src",
            destination_space="dst",
        ),
    ],
    ids=["translation", "rotation", "scale", "homography", "affine"],
)
def test_synthetic_round_trip_at_image_corners_centers_and_boundaries(transform):
    # 1280x720 pixel centers span [0,1279] x [0,719]. The half-integer
    # positions are the outer pixel-cell boundaries under the approved convention.
    points = np.array(
        [
            [0.0, 0.0], [1279.0, 0.0], [0.0, 719.0], [1279.0, 719.0],
            [639.5, 359.5], [320.0, 180.0],
            [-0.5, -0.5], [1279.5, -0.5], [-0.5, 719.5], [1279.5, 719.5],
        ],
        dtype=np.float64,
    )
    destination = transform.map_points(points)
    recovered = transform.inverse().map_points(destination)
    maximum_error = float(np.max(np.linalg.norm(recovered - points, axis=1)))
    assert maximum_error < 0.01


def test_synthetic_composition_matches_independent_coordinate_calculation():
    first = translation(5.0, -2.0, source_space="src", destination_space="mid")
    second = rotation(
        np.pi / 2, source_space="mid", destination_space="dst", center_xy=(1.0, 2.0)
    )
    point = np.array([4.0, 7.0])

    # Independent scalar calculation: translate to (9,5), then rotate the
    # center-relative (8,3) vector counterclockwise algebraically in image xy:
    # (-3,8), then restore the center to obtain (-2,10).
    expected = np.array([-2.0, 10.0])
    composed = compose(first, second)
    np.testing.assert_allclose(composed.map_points(point), expected, atol=1e-14)
    np.testing.assert_allclose(second.map_points(first.map_points(point)), expected, atol=1e-14)


def test_synthetic_geometric_scale_is_not_half_pixel_raster_resize():
    geometric = scale(2.0, source_space="small", destination_space="large")
    resized = center_aligned_resize(2.0, source_space="small", destination_space="large")
    np.testing.assert_array_equal(geometric.map_points([0.0, 0.0]), [0.0, 0.0])
    np.testing.assert_allclose(resized.map_points([0.0, 0.0]), [0.5, 0.5])


def test_synthetic_near_singular_and_horizon_near_miss_fail_explicitly():
    # The relative singular-value guard must reject a matrix whose inverse
    # would amplify float64 error beyond a stable geometric calculation.
    with pytest.raises(ValueError, match="numerically non-invertible"):
        Homography([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-16]], "a", "b")

    near_horizon = projective_transform(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -1.0]],
        source_space="src",
        destination_space="dst",
    )
    with pytest.raises(ValueError, match="horizon"):
        near_horizon.map_points([1.0 + np.finfo(float).eps, 2.0])


@pytest.mark.parametrize(
    "factory_call",
    [
        lambda: translation(np.inf, 0.0, source_space="a", destination_space="b"),
        lambda: rotation(np.nan, source_space="a", destination_space="b"),
        lambda: scale(1.0, np.inf, source_space="a", destination_space="b"),
        lambda: rotation(0.1, source_space="a", destination_space="b", center_xy=(0.0, np.nan)),
    ],
    ids=["infinite-translation", "nan-rotation", "infinite-scale", "nan-center"],
)
def test_synthetic_nonfinite_transform_parameters_are_rejected(factory_call):
    with pytest.raises(ValueError):
        factory_call()
