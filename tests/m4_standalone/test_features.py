"""Synthetic-only tests for standalone SIFT/ORB feature detection."""

import numpy as np
import pytest
import cv2

from m4_standalone.features import (
    FeatureConfig,
    FeatureDetectionError,
    detect_features,
)
from m4_standalone.synthetic import generate_synthetic_case


def test_synthetic_full_valid_mask_preserves_default_sift_output():
    image = np.random.default_rng(87).integers(0, 256, (96, 128), dtype=np.uint8)
    config = FeatureConfig("sift", max_features=200)
    default = detect_features(image, coordinate_space="source", config=config)
    all_valid = detect_features(image, coordinate_space="source", config=config,
                                valid_mask=np.ones(image.shape, dtype=bool))
    np.testing.assert_array_equal(default.keypoints_xy, all_valid.keypoints_xy)
    np.testing.assert_array_equal(default.descriptors, all_valid.descriptors)


@pytest.mark.parametrize(
    "detector,descriptor_dtype,descriptor_width",
    [("sift", np.float32, 128), ("orb", np.uint8, 32)],
)
def test_synthetic_feature_rich_image_returns_aligned_detector_results(
    detector, descriptor_dtype, descriptor_width
):
    case = generate_synthetic_case(
        seed=20261120,
        image_shape=(256, 320),
        color_mode="gray",
        noise_sigma=10.0,
    )
    result = detect_features(
        case.source_image,
        coordinate_space="synthetic-source",
        config=FeatureConfig(detector=detector, max_features=500),
    )

    count = result.count
    assert count > 0
    assert result.detector == detector
    assert result.coordinate_space == "synthetic-source"
    assert result.image_size_hw == (256, 320)
    assert result.keypoints_xy.shape == (count, 2)
    assert result.descriptors.shape == (count, descriptor_width)
    assert result.descriptors.dtype == descriptor_dtype
    for values in (
        result.responses,
        result.sizes,
        result.angles_degrees,
        result.octaves,
        result.class_ids,
    ):
        assert values.shape == (count,)
    assert np.isfinite(result.keypoints_xy).all()
    assert np.isfinite(result.responses).all()
    assert np.isfinite(result.sizes).all()
    assert np.isfinite(result.angles_degrees).all()
    assert np.all(result.sizes > 0)
    assert np.all((0 <= result.keypoints_xy[:, 0]) & (result.keypoints_xy[:, 0] <= 319))
    assert np.all((0 <= result.keypoints_xy[:, 1]) & (result.keypoints_xy[:, 1] <= 255))
    assert result.metadata["coordinate_convention"] == "m4_integer_pixel_centers_y_down_v1"
    assert result.metadata["keypoint_order"] == "y,x,-response,size,angle,octave,class_id,descriptor_bytes"


@pytest.mark.parametrize(
    "detector,descriptor_dtype,descriptor_width",
    [("sift", np.float32, 128), ("orb", np.uint8, 32)],
)
def test_synthetic_uniform_image_returns_well_shaped_empty_result(
    detector, descriptor_dtype, descriptor_width
):
    image = np.full((64, 80), 127, dtype=np.uint8)
    result = detect_features(
        image, coordinate_space="uniform", config=FeatureConfig(detector=detector)
    )

    assert result.count == 0
    assert result.keypoints_xy.shape == (0, 2)
    assert result.descriptors.shape == (0, descriptor_width)
    assert result.descriptors.dtype == descriptor_dtype
    assert result.metadata["empty_reason"] == "opencv_returned_no_keypoints_or_descriptors"


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_gray_and_rgb_inputs_use_explicit_consistent_conversion(detector):
    case = generate_synthetic_case(
        seed=31, image_shape=(128, 160), color_mode="rgb"
    )
    config = FeatureConfig(detector=detector, max_features=300)
    gray = np.ascontiguousarray(cv2.cvtColor(case.source_image, cv2.COLOR_RGB2GRAY))
    gray_result = detect_features(gray, coordinate_space="scene", config=config)
    rgb_result = detect_features(case.source_image, coordinate_space="scene", config=config)

    np.testing.assert_array_equal(gray_result.keypoints_xy, rgb_result.keypoints_xy)
    np.testing.assert_array_equal(gray_result.descriptors, rgb_result.descriptors)
    assert gray_result.metadata["input_mode"] == "GRAY"
    assert gray_result.metadata["gray_conversion"] == "none"
    assert rgb_result.metadata["input_mode"] == "RGB"
    assert rgb_result.metadata["gray_conversion"] == "cv2.COLOR_RGB2GRAY"


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_noisy_partial_overlap_results_are_in_bounds(detector):
    case = generate_synthetic_case(
        seed=52,
        transform_kind="translation",
        image_shape=(128, 160),
        noise_sigma=4.0,
        partial_overlap=True,
    )
    config = FeatureConfig(detector=detector, max_features=400)
    source = detect_features(case.source_image, coordinate_space="source", config=config)
    destination = detect_features(
        case.destination_image, coordinate_space="destination", config=config
    )

    assert source.count > 0 and destination.count > 0
    for result in (source, destination):
        x, y = result.keypoints_xy.T
        assert np.all((x >= 0) & (x <= 159))
        assert np.all((y >= 0) & (y <= 127))
        assert result.descriptors.shape[0] == result.count


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_repeated_calls_have_identical_ordered_results(detector):
    case = generate_synthetic_case(seed=96, image_shape=(144, 176), color_mode="rgb")
    config = FeatureConfig(detector=detector, max_features=400)
    first = detect_features(case.source_image, coordinate_space="source", config=config)
    second = detect_features(case.source_image, coordinate_space="source", config=config)

    for field in (
        "keypoints_xy",
        "responses",
        "sizes",
        "angles_degrees",
        "octaves",
        "class_ids",
        "descriptors",
    ):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
    assert first.metadata == second.metadata


def test_synthetic_feature_detection_does_not_change_numpy_global_rng_state():
    case = generate_synthetic_case(seed=18, image_shape=(96, 128))
    before = np.random.get_state()
    detect_features(
        case.source_image,
        coordinate_space="source",
        config=FeatureConfig(detector="orb"),
    )
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize(
    "image",
    [
        [[0, 1], [2, 3]],
        np.zeros((8, 8), dtype=np.float32),
        np.zeros((8, 8, 1), dtype=np.uint8),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((0, 8), dtype=np.uint8),
    ],
)
def test_synthetic_invalid_image_inputs_fail_closed(image):
    with pytest.raises(ValueError):
        detect_features(image, coordinate_space="source", config=FeatureConfig("orb"))


def test_synthetic_empty_coordinate_space_and_invalid_config_are_rejected():
    image = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="coordinate_space"):
        detect_features(image, coordinate_space="  ", config=FeatureConfig("orb"))
    with pytest.raises(ValueError, match="detector"):
        FeatureConfig("surf")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="orb_wta_k"):
        FeatureConfig("orb", orb_wta_k=5)
    with pytest.raises(ValueError, match="orb_patch_size"):
        FeatureConfig("orb", orb_patch_size=30)
    with pytest.raises(ValueError, match="max_features"):
        FeatureConfig("sift", max_features=True)
    with pytest.raises(ValueError, match="config"):
        detect_features(image, coordinate_space="source", config={})  # type: ignore[arg-type]


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_small_image_is_empty_or_fails_explicitly(detector):
    image = np.zeros((8, 8), dtype=np.uint8)
    try:
        result = detect_features(
            image, coordinate_space="small", config=FeatureConfig(detector=detector)
        )
    except FeatureDetectionError:
        return
    assert result.count == 0
    assert result.descriptors.shape == (0, 128 if detector == "sift" else 32)
