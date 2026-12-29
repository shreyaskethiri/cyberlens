"""Synthetic mathematical checks for the declared M4 pixel-center convention."""

import numpy as np

from m4_standalone.geometry_conventions import (
    backward_warp_matrix,
    center_aligned_scale_matrix,
    center_to_edge_matrix,
    convert_homography_convention,
    scale_homography,
    transform_points,
)


def test_synthetic_integer_coordinates_denote_pixel_centers_and_half_pixel_scaling():
    scale = center_aligned_scale_matrix(2.0)
    got = transform_points(np.array([[0.0, 0.0], [1.0, 1.0]]), scale)
    np.testing.assert_allclose(got, [[0.5, 0.5], [2.5, 2.5]])


def test_synthetic_identity_scales_use_center_aligned_formula():
    points = np.array([[0.0, 0.0], [3.0, 2.0]])
    scaled = transform_points(points, center_aligned_scale_matrix(0.5))
    np.testing.assert_allclose(scaled, [[-0.25, -0.25], [1.25, 0.75]])


def test_synthetic_homography_direction_inverse_and_scaling_conjugation():
    forward = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]])
    points = np.array([[2.0, 5.0], [7.0, 9.0]])
    destination = transform_points(points, forward)
    recovered = transform_points(destination, backward_warp_matrix(forward))
    np.testing.assert_allclose(recovered, points)

    source_scale = center_aligned_scale_matrix(0.5, 0.75)
    destination_scale = center_aligned_scale_matrix(2.0, 1.5)
    scaled_h = scale_homography(forward, source_scale, destination_scale)
    source_scaled = transform_points(points, source_scale)
    dest_scaled = transform_points(destination, destination_scale)
    np.testing.assert_allclose(transform_points(source_scaled, scaled_h), dest_scaled)


def test_synthetic_center_to_edge_half_pixel_homography_conversion():
    center_h = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    c = center_to_edge_matrix()
    edge_h = convert_homography_convention(center_h, c, c)
    center_points = np.array([[0.0, 0.0], [4.0, 2.0]])
    edge_points = transform_points(center_points, c)
    expected_edge = transform_points(transform_points(center_points, center_h), c)
    np.testing.assert_allclose(transform_points(edge_points, edge_h), expected_edge)
    np.testing.assert_allclose(edge_h[:2, 2], [3.0, -1.0])
