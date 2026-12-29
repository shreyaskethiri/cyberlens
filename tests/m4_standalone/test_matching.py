"""Synthetic and controlled-array tests for descriptor matching (no geometry fit)."""

from dataclasses import replace

import numpy as np
import pytest

from m4_standalone.features import FeatureConfig, FeatureSet, detect_features
from m4_standalone.matching import (
    DescriptorMatchingError,
    MatchingConfig,
    _distance_block,
    match_features,
)
from m4_standalone.synthetic import generate_synthetic_case


def _feature_set(detector, descriptors, points, space, *, metadata_update=None):
    dtype = np.float32 if detector == "sift" else np.uint8
    width = 128 if detector == "sift" else 32
    descriptor_array = np.asarray(descriptors, dtype=dtype).reshape(-1, width)
    point_array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    config = FeatureConfig(detector=detector)
    metadata = {
        "config": config.__dict__.copy(),
        "opencv_version": "synthetic-fixture",
        "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
    }
    if metadata_update:
        metadata.update(metadata_update)
    count = len(point_array)
    return FeatureSet(
        detector=detector,
        coordinate_space=space,
        image_size_hw=(64, 96),
        keypoints_xy=point_array,
        responses=np.ones(count, dtype=np.float64),
        sizes=np.ones(count, dtype=np.float64),
        angles_degrees=np.zeros(count, dtype=np.float64),
        octaves=np.zeros(count, dtype=np.int32),
        class_ids=np.arange(count, dtype=np.int32),
        descriptors=descriptor_array,
        metadata=metadata,
    )


def _sift_rows(values):
    return [[value, *([0.0] * 127)] for value in values]


def _orb_rows(values):
    rows = []
    for value in values:
        row = [0] * 32
        row[0] = value
        rows.append(row)
    return rows


def test_synthetic_sift_native_distance_matches_independent_float64_l2():
    rng = np.random.default_rng(6281)
    source = rng.normal(size=(5, 128)).astype(np.float32)
    destination = rng.normal(size=(7, 128)).astype(np.float32)
    measured = _distance_block(source, destination, "sift")
    expected = np.array([[np.sqrt(np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2))
                          for b in destination] for a in source])
    assert measured.shape == (5, 7)
    np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-14)
    assert np.array_equal(measured, _distance_block(source, destination, "sift"))


def test_synthetic_controlled_sift_matches_use_l2_and_source_to_destination_direction():
    source = _feature_set(
        "sift", _sift_rows([0.0, 10.0]), [[3, 5], [20, 10]], "camera-source"
    )
    destination = _feature_set(
        "sift", _sift_rows([0.25, 10.5, 80.0]), [[31, 12], [44, 21], [80, 50]], "camera-destination"
    )

    result = match_features(source, destination, config=MatchingConfig(ratio_threshold=0.8))

    assert result.status == "MATCHED"
    assert result.detector == "sift" and result.distance_metric == "L2"
    assert result.source_space == "camera-source"
    assert result.destination_space == "camera-destination"
    assert [(m.source_index, m.destination_index) for m in result.matches] == [(0, 0), (1, 1)]
    assert result.matches[0].source_point_xy == (3.0, 5.0)
    assert result.matches[0].destination_point_xy == (31.0, 12.0)
    assert result.matches[0].distance == pytest.approx(0.25)
    assert result.metadata["match_direction"] == "source_to_destination"


def test_synthetic_controlled_orb_matches_use_hamming_distance():
    source = _feature_set("orb", _orb_rows([0b00000000, 0b11110000]), [[2, 4], [30, 40]], "src")
    destination = _feature_set(
        "orb", _orb_rows([0b00000011, 0b11110001, 0b00001111]), [[4, 8], [31, 42], [70, 50]], "dst"
    )

    result = match_features(source, destination)

    assert result.status == "MATCHED"
    assert result.distance_metric == "HAMMING"
    assert [(m.source_index, m.destination_index) for m in result.matches] == [(0, 0), (1, 1)]
    assert [m.distance for m in result.matches] == [2.0, 1.0]


def test_synthetic_orb_wta_three_or_four_uses_hamming2_symbol_distance():
    orb_config = {**FeatureConfig(detector="orb").__dict__, "orb_wta_k": 4}
    source = _feature_set(
        "orb", _orb_rows([0]), [[1, 1]], "src", metadata_update={"config": orb_config}
    )
    destination = _feature_set(
        "orb",
        _orb_rows([0b00000011, 0b00000101]),
        [[2, 2], [3, 3]],
        "dst",
        metadata_update={"config": orb_config},
    )

    result = match_features(source, destination, config=MatchingConfig(ratio_threshold=None))

    assert result.distance_metric == "HAMMING2"
    assert result.matches[0].destination_index == 0
    assert result.matches[0].distance == 1.0


def test_synthetic_incompatible_orb_wta_metadata_is_rejected():
    source_config = FeatureConfig(detector="orb").__dict__.copy()
    destination_config = {**source_config, "orb_wta_k": 4}
    source = _feature_set(
        "orb", _orb_rows([0, 10]), [[1, 1], [2, 2]], "src",
        metadata_update={"config": source_config},
    )
    destination = _feature_set(
        "orb", _orb_rows([0, 10]), [[11, 1], [12, 2]], "dst",
        metadata_update={"config": destination_config},
    )
    with pytest.raises(DescriptorMatchingError, match="WTA_K metadata must match"):
        match_features(source, destination)


def test_synthetic_ratio_filter_is_strict_and_rejects_weak_nearest_neighbor():
    source = _feature_set("orb", _orb_rows([0]), [[1, 1]], "src")
    destination = _feature_set("orb", _orb_rows([0b00000111, 0b00111111]), [[2, 2], [3, 3]], "dst")

    accepted = match_features(source, destination, config=MatchingConfig(ratio_threshold=0.6))
    rejected = match_features(source, destination, config=MatchingConfig(ratio_threshold=0.2))

    assert accepted.status == "MATCHED"
    assert accepted.matches[0].distance == 3.0
    assert rejected.status == "INSUFFICIENT_MATCHES"
    assert rejected.matches == ()
    assert rejected.metadata["ratio_rejected"] == 1


def test_synthetic_zero_distance_duplicate_tie_is_rejected_as_ambiguous():
    source = _feature_set("sift", _sift_rows([0.0]), [[7, 9]], "src")
    destination = _feature_set("sift", _sift_rows([0.0, 0.0]), [[8, 10], [9, 11]], "dst")

    result = match_features(source, destination, config=MatchingConfig(ratio_threshold=None))

    assert result.status == "INSUFFICIENT_MATCHES"
    assert result.matches == ()
    assert result.metadata["source_ties_rejected"] == 1


def test_synthetic_ratio_policy_rejects_single_destination_neighbor_explicitly():
    source = _feature_set("orb", _orb_rows([0]), [[1, 1]], "src")
    destination = _feature_set("orb", _orb_rows([0]), [[2, 2]], "dst")

    result = match_features(source, destination)

    assert result.status == "INSUFFICIENT_NEIGHBORS"
    assert result.matches == ()
    assert result.reason == "ratio_filter_requires_at_least_two_destination_descriptors"
    unfiltered = match_features(source, destination, config=MatchingConfig(ratio_threshold=None))
    assert unfiltered.status == "MATCHED"
    assert unfiltered.matches[0].distance == 0.0


def test_synthetic_mutual_nearest_filter_accepts_only_reciprocal_correspondences():
    source = _feature_set("sift", _sift_rows([0.0, 0.2]), [[1, 1], [2, 2]], "src")
    destination = _feature_set("sift", _sift_rows([0.0, 50.0]), [[11, 1], [12, 2]], "dst")

    one_way = match_features(source, destination, config=MatchingConfig(ratio_threshold=0.8))
    mutual = match_features(
        source,
        destination,
        config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=True),
    )

    assert [(m.source_index, m.destination_index) for m in one_way.matches] == [(0, 0)]
    assert [(m.source_index, m.destination_index) for m in mutual.matches] == [(0, 0)]
    assert mutual.metadata["mutual_rejected"] >= 1


def test_synthetic_destination_uniqueness_keeps_best_and_reports_duplicate_drop():
    source = _feature_set("orb", _orb_rows([0, 1]), [[3, 3], [4, 4]], "src")
    destination = _feature_set("orb", _orb_rows([0, 255]), [[30, 30], [40, 40]], "dst")

    result = match_features(source, destination, config=MatchingConfig(ratio_threshold=None))

    assert len(result.matches) == 1
    assert result.matches[0].source_index == 0
    assert result.matches[0].destination_index == 0
    assert result.metadata["duplicate_destination_drops"] == 1
    assert result.metadata["uniqueness_policy"].startswith("one_source_to_one_destination")


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_empty_inputs_return_explicit_no_features(detector):
    empty = _feature_set(detector, np.empty((0, 128 if detector == "sift" else 32)), [], "empty")
    populated = _feature_set(
        detector,
        _sift_rows([0.0, 2.0]) if detector == "sift" else _orb_rows([0, 2]),
        [[1, 1], [2, 2]],
        "populated",
    )

    result = match_features(empty, populated)

    assert result.status == "NO_FEATURES"
    assert result.matches == ()
    assert result.source_space == "empty" and result.destination_space == "populated"


def test_synthetic_invalid_metadata_and_descriptor_index_alignment_are_rejected():
    source = _feature_set("orb", _orb_rows([0, 255]), [[1, 2], [3, 4]], "src")
    destination = _feature_set("orb", _orb_rows([0, 255]), [[11, 12], [13, 14]], "dst")
    malformed = replace(source, descriptors=source.descriptors[:1])
    with pytest.raises(DescriptorMatchingError, match="not aligned"):
        match_features(malformed, destination)
    bad_meta = _feature_set(
        "orb", _orb_rows([0, 255]), [[1, 2], [3, 4]], "src",
        metadata_update={"coordinate_convention": "unknown"},
    )
    with pytest.raises(DescriptorMatchingError, match="coordinate convention"):
        match_features(bad_meta, destination)

    result = match_features(source, destination)
    assert result.matches[0].source_point_xy == (1.0, 2.0)
    assert result.matches[0].destination_point_xy == (11.0, 12.0)
    assert result.matches[1].source_point_xy == (3.0, 4.0)
    assert result.matches[1].destination_point_xy == (13.0, 14.0)


def test_synthetic_invalid_detector_combinations_and_descriptor_types_are_rejected():
    sift = _feature_set("sift", _sift_rows([0.0, 10.0]), [[1, 1], [2, 2]], "src")
    orb = _feature_set("orb", _orb_rows([0, 10]), [[1, 1], [2, 2]], "dst")
    with pytest.raises(DescriptorMatchingError, match="detector types must match"):
        match_features(sift, orb)
    wrong_dtype = replace(sift, descriptors=sift.descriptors.astype(np.float64))
    with pytest.raises(DescriptorMatchingError, match="SIFT descriptors"):
        match_features(wrong_dtype, sift)


@pytest.mark.parametrize("kwargs", [{"ratio_threshold": 1.0}, {"ratio_threshold": 0.0}, {"minimum_matches": 0}, {"mutual_nearest": 1}])
def test_synthetic_invalid_matching_configuration_is_rejected(kwargs):
    with pytest.raises(DescriptorMatchingError):
        MatchingConfig(**kwargs)


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_repeated_matching_is_deterministic(detector):
    rows = _sift_rows([0.0, 10.0, 20.0]) if detector == "sift" else _orb_rows([0, 10, 20])
    source = _feature_set(detector, rows, [[1, 1], [2, 2], [3, 3]], "src")
    destination = _feature_set(
        detector,
        _sift_rows([0.1, 10.1, 20.1, 100.0]) if detector == "sift" else _orb_rows([1, 11, 21, 255]),
        [[11, 1], [12, 2], [13, 3], [90, 60]],
        "dst",
    )
    config = MatchingConfig(ratio_threshold=0.8, mutual_nearest=True)
    first = match_features(source, destination, config=config)
    for _ in range(4):
        assert match_features(source, destination, config=config) == first


def test_synthetic_matching_across_descriptor_chunks_preserves_global_nearest_indices():
    rng = np.random.default_rng(7201)
    destination_rows = rng.integers(0, 256, size=(320, 32), dtype=np.uint8)
    source_rows = destination_rows[:40].copy()
    source_points = np.column_stack((np.arange(40, dtype=np.float64), np.arange(40, dtype=np.float64)))
    destination_points = np.column_stack(
        (np.arange(320, dtype=np.float64) % 96, np.arange(320, dtype=np.float64) % 64)
    )
    source = _feature_set("orb", source_rows, source_points, "src")
    destination = _feature_set("orb", destination_rows, destination_points, "dst")

    result = match_features(source, destination, config=MatchingConfig(mutual_nearest=True))

    assert result.status == "MATCHED"
    assert len(result.matches) == 40
    assert [(match.source_index, match.destination_index) for match in result.matches] == [
        (index, index) for index in range(40)
    ]


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_noisy_partial_overlap_features_match_without_fixed_count(detector):
    case = generate_synthetic_case(
        seed=1234,
        transform_kind="translation",
        image_shape=(128, 160),
        noise_sigma=4.0,
        partial_overlap=True,
    )
    feature_config = FeatureConfig(detector=detector, max_features=300)
    source = detect_features(case.source_image, coordinate_space="source", config=feature_config)
    destination = detect_features(
        case.destination_image, coordinate_space="destination", config=feature_config
    )

    result = match_features(
        source,
        destination,
        config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=True),
    )

    assert result.detector == detector
    assert result.source_space == "source"
    assert result.destination_space == "destination"
    assert result.status in {"MATCHED", "INSUFFICIENT_MATCHES"}
    assert all(match.source_index < source.count for match in result.matches)
    assert all(match.destination_index < destination.count for match in result.matches)
