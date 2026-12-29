"""Synthetic-only tests for the deterministic M4 ground-truth generator."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from m4_standalone.geometry import translation
from m4_standalone.renderer import render_reference
from m4_standalone.synthetic import (
    SUPPORTED_TRANSFORMS,
    generate_synthetic_case,
    synthetic_case_sha256,
)
from m4_standalone.replay import replay_record


@pytest.mark.parametrize("transform_kind", SUPPORTED_TRANSFORMS)
def test_synthetic_supported_ground_truth_transforms_are_named_and_safe(transform_kind):
    case = generate_synthetic_case(seed=20261120, transform_kind=transform_kind, image_shape=(64, 80))
    assert case.ground_truth.source_space == "source"
    assert case.ground_truth.destination_space == "destination"
    assert case.metadata["transform_direction"] == "forward_source_to_destination"
    assert case.metadata["coordinate_convention"] == "m4_integer_pixel_centers_y_down_v1"
    assert case.metadata["transform_kind"] == transform_kind
    singular_values = np.linalg.svd(case.ground_truth.matrix, compute_uv=False)
    assert singular_values[-1] > 32 * np.finfo(float).eps * singular_values[0]
    assert case.source_image.shape == case.destination_image.shape == (64, 80, 3)
    assert case.valid_mask.shape == (64, 80)
    assert case.source_image.dtype == case.destination_image.dtype == np.uint8


@pytest.mark.parametrize("color_mode, expected_shape", [("gray", (48, 64)), ("rgb", (48, 64, 3))])
def test_synthetic_image_modes_have_reproducible_geometric_features(color_mode, expected_shape):
    case = generate_synthetic_case(seed=19, image_shape=(48, 64), color_mode=color_mode)
    assert case.source_image.shape == expected_shape
    assert len(np.unique(case.source_image)) > 8
    assert case.metadata["color_mode"] == color_mode


def test_synthetic_same_seed_reproduces_arrays_transform_mask_metadata_and_hash():
    kwargs = dict(
        seed=441,
        transform_kind="projective",
        image_shape=(72, 96),
        color_mode="rgb",
        noise_sigma=3.25,
        partial_overlap=True,
    )
    first = generate_synthetic_case(**kwargs)
    second = generate_synthetic_case(**kwargs)
    np.testing.assert_array_equal(first.source_image, second.source_image)
    np.testing.assert_array_equal(first.destination_image, second.destination_image)
    np.testing.assert_array_equal(first.valid_mask, second.valid_mask)
    np.testing.assert_array_equal(first.ground_truth.matrix, second.ground_truth.matrix)
    assert first.metadata == second.metadata
    assert first.replay_record == second.replay_record
    assert synthetic_case_sha256(first) == synthetic_case_sha256(second)


def test_synthetic_different_seeds_generate_distinct_safe_cases():
    first = generate_synthetic_case(seed=1, transform_kind="affine", image_shape=(64, 80))
    second = generate_synthetic_case(seed=2, transform_kind="affine", image_shape=(64, 80))
    assert synthetic_case_sha256(first) != synthetic_case_sha256(second)
    assert not np.array_equal(first.source_image, second.source_image)
    assert not np.array_equal(first.ground_truth.matrix, second.ground_truth.matrix)
    for case in (first, second):
        assert np.isfinite(case.ground_truth.matrix).all()
        assert np.isfinite(case.ground_truth.map_points([[0.0, 0.0], [79.0, 63.0]])).all()


def test_synthetic_noise_and_partial_overlap_are_explicit_and_deterministic():
    case = generate_synthetic_case(
        seed=55,
        transform_kind="translation",
        image_shape=(64, 80),
        noise_sigma=5.0,
        partial_overlap=True,
    )
    assert case.metadata["noise_sigma_float64_hex"] == float(5.0).hex()
    assert case.metadata["noise_application"] == "source_before_reference_render"
    assert case.metadata["partial_overlap"] is True
    assert 0 < case.metadata["valid_pixel_count"] < case.valid_mask.size
    assert 0.0 < float.fromhex(case.metadata["valid_fraction_float64_hex"]) < 1.0


def test_synthetic_geometry_and_replay_round_trips_below_point_one_hundredth_pixel():
    case = generate_synthetic_case(seed=20261120, transform_kind="projective", image_shape=(120, 160))
    points = np.array(
        [[0.0, 0.0], [159.0, 0.0], [0.0, 119.0], [159.0, 119.0], [79.5, 59.5], [34.25, 91.75]]
    )
    mapped = case.ground_truth.map_points(points)
    recovered = case.ground_truth.inverse().map_points(mapped)
    geometry_error = float(np.max(np.linalg.norm(recovered - points, axis=1)))
    replayed = replay_record(case.replay_record)
    replay_error = float(np.max(np.linalg.norm(replayed - mapped[:4], axis=1)))
    assert geometry_error < 0.01
    assert replay_error < 0.01
    assert case.replay_record["transform_direction"] == "forward_source_to_destination"


def test_synthetic_points_just_inside_on_and_outside_renderer_boundaries():
    image = np.full((32, 32), 123, dtype=np.uint8)
    # Destination (0,0) samples source x=-tx. The tiny negative tx is within
    # the renderer's documented floating-point edge snap tolerance.
    inside = render_reference(
        image,
        translation(-1e-14, 0.0, source_space="src", destination_space="dst"),
        (1, 1),
        fill_value=9,
    )
    on_edge = render_reference(
        image,
        translation(0.0, 0.0, source_space="src", destination_space="dst"),
        (1, 1),
        fill_value=9,
    )
    outside = render_reference(
        image,
        translation(1e-8, 0.0, source_space="src", destination_space="dst"),
        (1, 1),
        fill_value=9,
    )
    assert inside.valid_mask[0, 0] and inside.image[0, 0] == 123
    assert on_edge.valid_mask[0, 0] and on_edge.image[0, 0] == 123
    assert not outside.valid_mask[0, 0] and outside.image[0, 0] == 9


def test_synthetic_generator_does_not_change_global_random_state():
    before = np.random.get_state()
    generate_synthetic_case(seed=7, image_shape=(32, 32))
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"seed": -1},
        {"seed": 1, "transform_kind": "unknown"},
        {"seed": 1, "image_shape": (16, 16)},
        {"seed": 1, "image_shape": (32, 32), "color_mode": "bgr"},
        {"seed": 1, "image_shape": (32, 32), "noise_sigma": np.inf},
        {"seed": 1, "image_shape": (32, 32), "noise_sigma": 100.0},
        {"seed": 1, "image_shape": (32, 32), "partial_overlap": 1},
    ],
    ids=["bool-seed", "negative-seed", "unknown-transform", "small-image", "unknown-color", "infinite-noise", "excess-noise", "nonbool-overlap"],
)
def test_synthetic_invalid_generator_inputs_fail_closed(kwargs):
    with pytest.raises(ValueError):
        generate_synthetic_case(**kwargs)


def test_synthetic_two_fresh_processes_emit_identical_case_hashes():
    code = r'''
from m4_standalone.synthetic import generate_synthetic_case, synthetic_case_sha256
c=generate_synthetic_case(seed=20261120,transform_kind="projective",image_shape=(72,96),color_mode="rgb",noise_sigma=2.5,partial_overlap=True)
print(synthetic_case_sha256(c))
print(c.metadata["source_image_sha256"])
print(c.metadata["destination_image_sha256"])
print(c.metadata["valid_mask_sha256"])
'''
    root = Path(__file__).resolve().parents[2]
    outputs = []
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    assert len(outputs[0].splitlines()) == 4
    assert all(len(value) == 64 for value in outputs[0].splitlines())
