"""Synthetic tests for deterministic backward reference rendering."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from m4_standalone.geometry import Homography, projective_transform, rotation, scale, translation
from m4_standalone.renderer import render_reference


def test_synthetic_identity_render_preserves_grayscale_and_rgb_bytes():
    gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
    gray_result = render_reference(
        gray, Homography(np.eye(3), "src", "dst"), gray.shape
    )
    np.testing.assert_array_equal(gray_result.image, gray)
    assert gray_result.image.dtype == np.uint8
    assert gray_result.valid_mask.dtype == np.bool_
    assert gray_result.valid_mask.all()

    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    rgb_result = render_reference(rgb, Homography(np.eye(3), "src", "dst"), rgb.shape[:2])
    np.testing.assert_array_equal(rgb_result.image, rgb)
    np.testing.assert_array_equal(rgb_result.valid_mask, np.ones((3, 4), dtype=bool))


def test_synthetic_translation_uses_inverse_sampling_and_constant_outside_fill():
    source = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    transform = translation(1.0, 0.0, source_space="src", destination_space="dst")
    result = render_reference(source, transform, (2, 3), fill_value=99)
    np.testing.assert_array_equal(result.image, [[99, 10, 20], [99, 40, 50]])
    np.testing.assert_array_equal(result.valid_mask, [[False, True, True], [False, True, True]])


def test_synthetic_rotation_maps_source_corners_forward_then_samples_backward():
    source = np.arange(9, dtype=np.uint8).reshape(3, 3)
    transform = rotation(
        np.pi / 2,
        source_space="src",
        destination_space="dst",
        center_xy=(1.0, 1.0),
    )
    result = render_reference(source, transform, (3, 3), fill_value=255)
    expected = np.rot90(source, k=-1)
    np.testing.assert_array_equal(result.image, expected)
    assert result.valid_mask.all()


def test_synthetic_geometric_scale_and_resize_use_their_distinct_contracts():
    source = np.arange(9, dtype=np.uint8).reshape(3, 3)
    geometric = scale(2.0, source_space="src", destination_space="dst")
    result = render_reference(source, geometric, (7, 7), fill_value=200)
    assert result.image[0, 0] == 0
    assert result.image[0, 2] == 1
    assert result.image[2, 2] == 4
    assert result.image[0, 1] == 0 and result.valid_mask[0, 1]  # half of 0 and 1 rounds ties-to-even
    assert result.image[0, 6] == 200 and not result.valid_mask[0, 6]


def test_synthetic_perspective_render_matches_independent_linear_ramp_reference():
    height, width = 5, 5
    yy, xx = np.indices((height, width))
    source = (xx + 10 * yy).astype(np.uint8)
    transform = projective_transform(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.05, 0.0, 1.0]],
        source_space="src",
        destination_space="dst",
    )
    result = render_reference(source, transform, (4, 4), fill_value=250)
    # For destination (1,1), inverse projective mapping gives source
    # (1/(1-.05), 1/(1-.05)); the ramp interpolates to 11.5789..., rounded 12.
    assert result.image[1, 1] == 12
    assert result.valid_mask[1, 1]


def test_synthetic_bilinear_rounding_is_nearest_ties_to_even():
    transform_half = translation(-0.5, 0.0, source_space="src", destination_space="dst")
    zero_one = np.array([[0, 1]], dtype=np.uint8)
    one_two = np.array([[1, 2]], dtype=np.uint8)
    assert render_reference(zero_one, transform_half, (1, 1)).image[0, 0] == 0
    assert render_reference(one_two, transform_half, (1, 1)).image[0, 0] == 2


def test_synthetic_projective_horizon_pixels_are_filled_and_marked_invalid():
    destination_to_source = np.array(
        [[1.0, 0.0, -5.0], [0.0, 1.0, -5.0], [-1.0, 0.0, 2.0]]
    )
    source_to_destination = np.linalg.inv(destination_to_source)
    transform = Homography(source_to_destination, "src", "dst")
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    result = render_reference(source, transform, (4, 4), fill_value=77)
    assert np.all(result.image[:, 2] == 77)
    assert not result.valid_mask[:, 2].any()
    assert result.valid_mask[2:, 3].all()
    assert not result.valid_mask[:2, 3].any()


def test_synthetic_channel_fill_and_channel_order_are_preserved():
    source = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    transform = translation(1.0, 0.0, source_space="src", destination_space="dst")
    result = render_reference(source, transform, (1, 2), fill_value=(1, 2, 3))
    np.testing.assert_array_equal(result.image, [[[1, 2, 3], [10, 20, 30]]])


@pytest.mark.parametrize(
    "image, transform, shape, fill",
    [
        (np.zeros((2, 2), dtype=np.float32), Homography(np.eye(3), "a", "b"), (2, 2), 0),
        (np.zeros((2, 2, 1, 1), dtype=np.uint8), Homography(np.eye(3), "a", "b"), (2, 2), 0),
        (np.zeros((0, 2), dtype=np.uint8), Homography(np.eye(3), "a", "b"), (2, 2), 0),
        (np.zeros((2, 2), dtype=np.uint8), np.eye(3), (2, 2), 0),
        (np.zeros((2, 2), dtype=np.uint8), Homography(np.eye(3), "a", "b"), (2, 2), 256),
        (np.zeros((2, 2, 3), dtype=np.uint8), Homography(np.eye(3), "a", "b"), (2, 2), (0, 1)),
        (np.zeros((2, 2), dtype=np.uint8), Homography(np.eye(3), "a", "b"), (2, 0), 0),
    ],
    ids=["dtype", "rank", "empty", "wrong-transform", "fill-range", "fill-channels", "shape"],
)
def test_synthetic_malformed_renderer_inputs_fail_explicitly(image, transform, shape, fill):
    with pytest.raises(ValueError):
        render_reference(image, transform, shape, fill_value=fill)


def test_synthetic_two_fresh_processes_render_identical_bytes_and_sha256():
    code = r'''
import hashlib, numpy as np
from m4_standalone.geometry import translation
from m4_standalone.renderer import render_reference
image=np.arange(60,dtype=np.uint8).reshape(4,5,3)
transform=translation(1.0,-1.0,source_space="src",destination_space="dst")
result=render_reference(image,transform,(4,5),fill_value=(7,8,9))
print(result.image.shape)
print(hashlib.sha256(result.image.tobytes(order="C")).hexdigest())
print(hashlib.sha256(result.valid_mask.tobytes(order="C")).hexdigest())
print(result.image.tobytes(order="C").hex())
'''
    root = Path(__file__).resolve().parents[2]
    outputs = []
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    output_lines = outputs[0].splitlines()
    assert output_lines[0] == "(4, 5, 3)"
    assert len(output_lines[1]) == 64 and len(output_lines[2]) == 64
    assert hashlib.sha256(bytes.fromhex(output_lines[3])).hexdigest() == output_lines[1]


def test_synthetic_reference_render_is_repeatable_in_process():
    image = np.arange(20, dtype=np.uint8).reshape(4, 5)
    transform = translation(0.25, -0.5, source_space="src", destination_space="dst")
    a = render_reference(image, transform, (4, 5), fill_value=4)
    b = render_reference(image, transform, (4, 5), fill_value=4)
    assert a.image.tobytes() == b.image.tobytes()
    assert a.valid_mask.tobytes() == b.valid_mask.tobytes()
    assert hashlib.sha256(a.image.tobytes()).digest() == hashlib.sha256(b.image.tobytes()).digest()


def test_synthetic_resize_2x2_to_4x4_uses_strict_pixel_center_domain():
    source = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    resize = Homography(
        [[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]],
        "small",
        "large",
    )
    result = render_reference(source, resize, (4, 4), fill_value=99)
    np.testing.assert_array_equal(
        result.image,
        [[99, 99, 99, 99], [99, 18, 22, 99], [99, 28, 32, 99], [99, 99, 99, 99]],
    )
    np.testing.assert_array_equal(
        result.valid_mask,
        [[False, False, False, False], [False, True, True, False],
         [False, True, True, False], [False, False, False, False]],
    )


def test_synthetic_inverse_homography_horizon_does_not_admit_content_across_line():
    # The supplied matrix is H_dst_to_src. Its w=0 line is destination x=2.
    inverse = np.array([[1.0, 0.0, -5.0], [0.0, 1.0, -5.0], [-1.0, 0.0, 2.0]])
    forward = np.linalg.inv(inverse)
    source = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    result = render_reference(source, Homography(forward, "src", "dst"), (16, 16), fill_value=211)
    assert not result.valid_mask[:, :3].any()
    assert result.valid_mask[:, 3:].any()
    assert np.all(result.image[~result.valid_mask] == 211)

    # Multiplication by a negative scalar denotes the same projective mapping;
    # all-negative homogeneous denominators remain accepted.
    neg_scaled = render_reference(source, Homography(-forward, "src", "dst"), (16, 16), fill_value=211)
    np.testing.assert_array_equal(neg_scaled.image, result.image)
    np.testing.assert_array_equal(neg_scaled.valid_mask, result.valid_mask)
    for factor in (7.0, -7.0):
        scaled = render_reference(source, Homography(factor * forward, "src", "dst"), (16, 16), fill_value=211)
        np.testing.assert_array_equal(scaled.valid_mask, result.valid_mask)
        # Float64 rescaling can perturb an exact half-integer interpolation by
        # a final bit; output remains within one uint8 level.
        delta = np.abs(scaled.image.astype(np.int16) - result.image.astype(np.int16))
        assert int(delta.max()) <= 1


def test_synthetic_source_domain_horizon_crossing_is_rejected_scale_invariantly():
    # This H_dst_to_src has a horizon at x=64; its inverse has a horizon
    # crossing the 128x128 source pixel-center rectangle.
    destination_to_source = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -64.0]]
    )
    forward = np.linalg.inv(destination_to_source)
    image = np.zeros((128, 128), dtype=np.uint8)
    for matrix in (forward, -7.0 * forward):
        with pytest.raises(ValueError, match="projective horizon crosses"):
            render_reference(image, Homography(matrix, "src", "dst"), (128, 128))


def test_synthetic_horizon_grid_uses_bounded_vector_mapping_calls(monkeypatch):
    original = Homography.map_points
    calls = 0

    def counted(self, points):
        nonlocal calls
        calls += 1
        return original(self, points)

    monkeypatch.setattr(Homography, "map_points", counted)
    inverse = np.array([[1.0, 0.0, -5.0], [0.0, 1.0, -5.0], [-1.0, 0.0, 2.0]])
    forward = np.linalg.inv(inverse)
    result = render_reference(
        np.arange(128 * 128, dtype=np.uint8).reshape(128, 128),
        Homography(forward, "src", "dst"),
        (128, 128),
    )
    assert (~result.valid_mask).any()
    assert result.valid_mask.any()
    # Complexity guard: the horizon path must not call a Python point mapper
    # once per output pixel. This is stable across machine speeds.
    assert calls <= 1


def test_synthetic_result_arrays_are_fresh_and_writable_without_source_aliasing():
    source = np.arange(9, dtype=np.uint8).reshape(3, 3)
    original = source.copy()
    result = render_reference(source, Homography(np.eye(3), "src", "dst"), source.shape)
    assert result.image.flags.writeable and result.valid_mask.flags.writeable
    result.image[0, 0] = 255
    result.valid_mask[0, 0] = False
    np.testing.assert_array_equal(source, original)
