"""Deterministic SIFT/ORB descriptor matching for standalone M4.

This module returns descriptor-space correspondences only. It does not perform
geometric verification, estimate a transform, or classify RANSAC inliers.
Source and destination indices preserve the direction of the supplied
``FeatureSet`` objects, and point coordinates use the approved M4 integer
pixel-center convention without conversion.

Policies:

* SIFT uses Euclidean L2 distance. ORB uses Hamming for WTA_K=2 and
  OpenCV-compatible Hamming2 symbol distance for WTA_K=3 or 4.
* Lowe ratio filtering compares the closest and second-closest destination
  descriptor. The comparison is strict (``d1 < ratio * d2``). If ratio
  filtering is enabled and fewer than two destination descriptors exist, no
  matches are emitted (``INSUFFICIENT_NEIGHBORS``).
* A source descriptor tied for its closest distance is rejected, including a
  zero-distance duplicate tie. This avoids treating an arbitrary index-order
  choice as an unambiguous match.
* Every source contributes at most one candidate. If multiple source features
  select one destination, the lowest-distance candidate wins; exact distance
  ties are broken by source index. Discard counts are exposed in the result.
  ``mutual_nearest`` additionally requires the destination's unique nearest
  source to be that same source.
* Output matches are ordered by source index, then destination index, then
  distance. Floating SIFT distances are computed in float64 from float32
  descriptors. ORB Hamming distances are exact integer counts represented as
  float values in the public match record.

Matching output is deterministic for a fixed input result and runtime. Feature
detection and numeric kernels can differ across OpenCV/NumPy builds; no
cross-platform bit-identical claim is made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

from m4_standalone.features import FeatureSet

DistanceMetric = Literal["L2", "HAMMING", "HAMMING2"]
_CONVENTION = "m4_integer_pixel_centers_y_down_v1"
_POPCOUNT = np.asarray([value.bit_count() for value in range(256)], dtype=np.uint8)
_POPCOUNT2 = np.asarray(
    [sum(((value >> shift) & 0b11) != 0 for shift in (0, 2, 4, 6)) for value in range(256)],
    dtype=np.uint8,
)


class DescriptorMatchingError(ValueError):
    """Raised when feature results or matching configuration are invalid."""


@dataclass(frozen=True)
class MatchingConfig:
    """Matching policy. ``ratio_threshold=None`` disables ratio filtering."""

    ratio_threshold: float | None = 0.8
    mutual_nearest: bool = False
    minimum_matches: int = 1

    def __post_init__(self) -> None:
        if self.ratio_threshold is not None:
            value = self.ratio_threshold
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise DescriptorMatchingError("ratio_threshold must be a real number or None")
            if not math.isfinite(float(value)) or not 0.0 < float(value) < 1.0:
                raise DescriptorMatchingError("ratio_threshold must be finite and strictly between 0 and 1")
        if not isinstance(self.mutual_nearest, (bool, np.bool_)):
            raise DescriptorMatchingError("mutual_nearest must be a boolean")
        if isinstance(self.minimum_matches, (bool, np.bool_)) or not isinstance(
            self.minimum_matches, (int, np.integer)
        ):
            raise DescriptorMatchingError("minimum_matches must be an integer")
        if int(self.minimum_matches) < 1:
            raise DescriptorMatchingError("minimum_matches must be at least 1")


@dataclass(frozen=True)
class FeatureMatch:
    """One descriptor correspondence from source feature to destination feature."""

    source_index: int
    destination_index: int
    distance: float
    source_point_xy: tuple[float, float]
    destination_point_xy: tuple[float, float]


@dataclass(frozen=True)
class MatchResult:
    """Structured descriptor matches and explicit filtering outcome."""

    detector: Literal["sift", "orb"]
    distance_metric: DistanceMetric
    source_space: str
    destination_space: str
    matches: tuple[FeatureMatch, ...]
    status: Literal["MATCHED", "NO_FEATURES", "INSUFFICIENT_NEIGHBORS", "INSUFFICIENT_MATCHES"]
    reason: str | None
    metadata: dict[str, object]


def _validate_feature_set(features: FeatureSet, label: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(features, FeatureSet):
        raise DescriptorMatchingError(f"{label} must be a FeatureSet")
    if features.detector not in ("sift", "orb"):
        raise DescriptorMatchingError(f"{label} detector must be 'sift' or 'orb'")
    if not isinstance(features.coordinate_space, str) or not features.coordinate_space.strip():
        raise DescriptorMatchingError(f"{label} coordinate_space is missing or malformed")
    if (
        not isinstance(features.image_size_hw, tuple)
        or len(features.image_size_hw) != 2
        or any(
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or int(dimension) <= 0
            for dimension in features.image_size_hw
        )
    ):
        raise DescriptorMatchingError(f"{label} image_size_hw is malformed")
    if not isinstance(features.metadata, dict):
        raise DescriptorMatchingError(f"{label} metadata must be a dictionary")
    if features.metadata.get("coordinate_convention") != _CONVENTION:
        raise DescriptorMatchingError(f"{label} coordinate convention is missing or unsupported")
    config_metadata = features.metadata.get("config")
    if not isinstance(config_metadata, dict) or config_metadata.get("detector") != features.detector:
        raise DescriptorMatchingError(f"{label} detector metadata is missing or inconsistent")
    if features.detector == "orb":
        wta_k = config_metadata.get("orb_wta_k")
        if isinstance(wta_k, (bool, np.bool_)) or not isinstance(wta_k, (int, np.integer)) or wta_k not in (2, 3, 4):
            raise DescriptorMatchingError(f"{label} ORB WTA_K metadata is missing or invalid")
    if not isinstance(features.metadata.get("opencv_version"), str):
        raise DescriptorMatchingError(f"{label} OpenCV version metadata is missing")

    keypoints = features.keypoints_xy
    descriptors = features.descriptors
    if not isinstance(keypoints, np.ndarray) or keypoints.dtype != np.float64 or keypoints.ndim != 2 or keypoints.shape[1] != 2:
        raise DescriptorMatchingError(f"{label} keypoints must be float64 with shape (N,2)")
    if not isinstance(descriptors, np.ndarray) or descriptors.ndim != 2:
        raise DescriptorMatchingError(f"{label} descriptors must be a two-dimensional NumPy array")
    count = int(keypoints.shape[0])
    if descriptors.shape[0] != count:
        raise DescriptorMatchingError(f"{label} descriptor rows are not aligned with keypoint indices")
    expected_dtype = np.float32 if features.detector == "sift" else np.uint8
    expected_width = 128 if features.detector == "sift" else 32
    if descriptors.dtype != expected_dtype or descriptors.shape[1] != expected_width:
        raise DescriptorMatchingError(
            f"{label} {features.detector.upper()} descriptors must be {expected_dtype} with width {expected_width}"
        )
    if not np.isfinite(keypoints).all():
        raise DescriptorMatchingError(f"{label} keypoints contain non-finite coordinates")
    aligned_float_fields = (
        ("responses", features.responses),
        ("sizes", features.sizes),
        ("angles_degrees", features.angles_degrees),
    )
    for field_name, field_value in aligned_float_fields:
        if (
            not isinstance(field_value, np.ndarray)
            or field_value.dtype != np.float64
            or field_value.shape != (count,)
            or not np.isfinite(field_value).all()
        ):
            raise DescriptorMatchingError(f"{label} {field_name} metadata is malformed or unaligned")
    if count and np.any(features.sizes <= 0.0):
        raise DescriptorMatchingError(f"{label} keypoint sizes must be positive")
    for field_name, field_value in (("octaves", features.octaves), ("class_ids", features.class_ids)):
        if (
            not isinstance(field_value, np.ndarray)
            or field_value.dtype != np.int32
            or field_value.shape != (count,)
        ):
            raise DescriptorMatchingError(f"{label} {field_name} metadata is malformed or unaligned")
    height, width = map(int, features.image_size_hw)
    if count and (
        np.any(keypoints[:, 0] < 0.0)
        or np.any(keypoints[:, 0] > width - 1)
        or np.any(keypoints[:, 1] < 0.0)
        or np.any(keypoints[:, 1] > height - 1)
    ):
        raise DescriptorMatchingError(f"{label} keypoint lies outside image pixel-center bounds")
    if features.detector == "sift" and not np.isfinite(descriptors).all():
        raise DescriptorMatchingError(f"{label} SIFT descriptors contain non-finite values")
    return keypoints, descriptors


def _distance_block(query: np.ndarray, train: np.ndarray, detector: str) -> np.ndarray:
    if detector == "sift":
        # SciPy computes the same float64 Euclidean metric in native code,
        # without materializing a query x train x descriptor tensor.
        return cdist(query, train, metric="euclidean")
    xor = np.bitwise_xor(query[:, None, :], train[None, :, :])
    return _POPCOUNT[xor].sum(axis=2, dtype=np.uint16).astype(np.float64)


def _distance_metric(detector: str, wta_k: int | None) -> DistanceMetric:
    if detector == "sift":
        return "L2"
    return "HAMMING" if wta_k == 2 else "HAMMING2"


def _orb_wta_k(features: FeatureSet) -> int | None:
    if features.detector == "sift":
        return None
    return int(features.metadata["config"]["orb_wta_k"])


def _distance_block_with_wta(
    query: np.ndarray, train: np.ndarray, detector: str, wta_k: int | None
) -> np.ndarray:
    if detector != "orb" or wta_k == 2:
        return _distance_block(query, train, detector)
    xor = np.bitwise_xor(query[:, None, :], train[None, :, :])
    return _POPCOUNT2[xor].sum(axis=2, dtype=np.uint16).astype(np.float64)


def _empty_result(
    source: FeatureSet,
    destination: FeatureSet,
    detector: Literal["sift", "orb"],
    distance_metric: DistanceMetric,
    status: Literal["NO_FEATURES", "INSUFFICIENT_NEIGHBORS"],
    reason: str,
    config: MatchingConfig,
) -> MatchResult:
    return MatchResult(
        detector=detector,
        distance_metric=distance_metric,
        source_space=source.coordinate_space,
        destination_space=destination.coordinate_space,
        matches=(),
        status=status,
        reason=reason,
        metadata={
            "ratio_threshold": config.ratio_threshold,
            "mutual_nearest": bool(config.mutual_nearest),
            "minimum_matches": int(config.minimum_matches),
            "uniqueness_policy": "one_source_to_one_destination; destination conflicts choose minimum distance then source index",
            "source_count": int(source.keypoints_xy.shape[0]),
            "destination_count": int(destination.keypoints_xy.shape[0]),
            "coordinate_convention": _CONVENTION,
        },
    )


def match_features(
    source: FeatureSet,
    destination: FeatureSet,
    *,
    config: MatchingConfig = MatchingConfig(),
) -> MatchResult:
    """Match source descriptors to destination descriptors deterministically.

    The returned indices and points retain source-to-destination direction.
    Input feature arrays are validated before distance calculation. Per-source
    candidates use nearest descriptor distance, optional strict ratio filtering,
    optional mutual-nearest filtering, and final one-to-one destination
    uniqueness enforcement. Insufficient/empty input returns an explicit status
    with no matches; malformed input raises :class:`DescriptorMatchingError`.
    """
    if not isinstance(config, MatchingConfig):
        raise DescriptorMatchingError("config must be a MatchingConfig")
    source_points, source_desc = _validate_feature_set(source, "source")
    destination_points, destination_desc = _validate_feature_set(destination, "destination")
    if source.detector != destination.detector:
        raise DescriptorMatchingError("source and destination detector types must match")
    detector = source.detector
    if source_desc.dtype != destination_desc.dtype or source_desc.shape[1:] != destination_desc.shape[1:]:
        raise DescriptorMatchingError("source and destination descriptor types/shapes must match")
    source_wta_k, destination_wta_k = _orb_wta_k(source), _orb_wta_k(destination)
    if source_wta_k != destination_wta_k:
        raise DescriptorMatchingError("source and destination ORB WTA_K metadata must match")
    distance_metric = _distance_metric(detector, source_wta_k)
    if source_points.shape[0] == 0 or destination_points.shape[0] == 0:
        return _empty_result(
            source, destination, detector, distance_metric, "NO_FEATURES", "source_or_destination_has_no_features", config
        )
    if config.ratio_threshold is not None and destination_desc.shape[0] < 2:
        return _empty_result(
            source,
            destination,
            detector,
            distance_metric,
            "INSUFFICIENT_NEIGHBORS",
            "ratio_filter_requires_at_least_two_destination_descriptors",
            config,
        )

    source_count, destination_count = source_desc.shape[0], destination_desc.shape[0]
    neighbor_width = 2 if destination_count > 1 else 1
    neighbor_indices = np.full((source_count, neighbor_width), -1, dtype=np.int64)
    neighbor_distances = np.full(neighbor_indices.shape, np.inf, dtype=np.float64)
    reverse_best_distance = np.full(destination_count, np.inf, dtype=np.float64)
    reverse_best_source = np.full(destination_count, -1, dtype=np.int64)
    reverse_tied = np.zeros(destination_count, dtype=bool)

    # Bound both dimensions of the temporary descriptor-distance tensor rather
    # than allocating source x destination x descriptor data in one operation.
    descriptor_width = int(source_desc.shape[1])
    block_target_elements = 1_000_000
    query_block_rows = max(1, min(32, int(math.sqrt(block_target_elements / descriptor_width))))
    destination_block_rows = max(
        1, min(256, block_target_elements // (query_block_rows * descriptor_width))
    )
    for query_start in range(0, source_count, query_block_rows):
        query_stop = min(source_count, query_start + query_block_rows)
        query_block = source_desc[query_start:query_stop]
        current_best_distances = np.full((len(query_block), neighbor_width), np.inf, dtype=np.float64)
        current_best_indices = np.full((len(query_block), neighbor_width), -1, dtype=np.int64)

        for destination_start in range(0, destination_count, destination_block_rows):
            destination_stop = min(destination_count, destination_start + destination_block_rows)
            train_block = destination_desc[destination_start:destination_stop]
            distances = _distance_block_with_wta(query_block, train_block, detector, source_wta_k)

            local_width = min(neighbor_width, len(train_block))
            local_order = np.argsort(distances, axis=1, kind="stable")[:, :local_width]
            local_distances = np.take_along_axis(distances, local_order, axis=1)
            local_indices = local_order.astype(np.int64) + destination_start
            candidate_distances = np.concatenate((current_best_distances, local_distances), axis=1)
            candidate_indices = np.concatenate((current_best_indices, local_indices), axis=1)
            ordering = np.lexsort((candidate_indices, candidate_distances), axis=1)[:, :neighbor_width]
            current_best_distances = np.take_along_axis(candidate_distances, ordering, axis=1)
            current_best_indices = np.take_along_axis(candidate_indices, ordering, axis=1)

            local_best = np.min(distances, axis=0)
            local_source = np.argmin(distances, axis=0).astype(np.int64) + query_start
            local_tied = np.count_nonzero(distances == local_best[None, :], axis=0) > 1
            block_slice = slice(destination_start, destination_stop)
            prior_best = reverse_best_distance[block_slice]
            improved = local_best < prior_best
            equal = local_best == prior_best
            prior_tied = reverse_tied[block_slice]
            reverse_best_distance[block_slice] = np.where(improved, local_best, prior_best)
            reverse_best_source[block_slice] = np.where(
                improved, local_source, reverse_best_source[block_slice]
            )
            reverse_tied[block_slice] = np.where(
                improved, local_tied, prior_tied | equal
            )

        neighbor_distances[query_start:query_stop] = current_best_distances
        neighbor_indices[query_start:query_stop] = current_best_indices

    candidates: list[tuple[int, int, float]] = []
    rejected_source_ties = 0
    rejected_ratio = 0
    rejected_mutual = 0
    for source_index in range(source_count):
        destination_index = int(neighbor_indices[source_index, 0])
        best = float(neighbor_distances[source_index, 0])
        second = float(neighbor_distances[source_index, 1]) if destination_count > 1 else math.inf
        if destination_count > 1 and best == second:
            rejected_source_ties += 1
            continue
        if config.ratio_threshold is not None and not best < float(config.ratio_threshold) * second:
            rejected_ratio += 1
            continue
        if config.mutual_nearest and (
            reverse_tied[destination_index]
            or int(reverse_best_source[destination_index]) != source_index
        ):
            rejected_mutual += 1
            continue
        candidates.append((source_index, destination_index, best))

    # Enforce destination uniqueness deterministically. The metadata exposes
    # how many otherwise accepted candidates were removed by this policy.
    candidates.sort(key=lambda item: (item[1], item[2], item[0]))
    unique: list[tuple[int, int, float]] = []
    duplicate_destination_drops = 0
    last_destination = -1
    for candidate in candidates:
        if candidate[1] == last_destination:
            duplicate_destination_drops += 1
            continue
        unique.append(candidate)
        last_destination = candidate[1]
    unique.sort(key=lambda item: (item[0], item[1], item[2]))

    matches = tuple(
        FeatureMatch(
            source_index=source_index,
            destination_index=destination_index,
            distance=float(distance),
            source_point_xy=(float(source_points[source_index, 0]), float(source_points[source_index, 1])),
            destination_point_xy=(
                float(destination_points[destination_index, 0]),
                float(destination_points[destination_index, 1]),
            ),
        )
        for source_index, destination_index, distance in unique
    )
    if len(matches) < int(config.minimum_matches):
        status = "INSUFFICIENT_MATCHES"
        reason = f"only_{len(matches)}_matches_after_filtering; minimum_required={config.minimum_matches}"
    else:
        status = "MATCHED"
        reason = None
    return MatchResult(
        detector=detector,
        distance_metric=distance_metric,
        source_space=source.coordinate_space,
        destination_space=destination.coordinate_space,
        matches=matches,
        status=status,
        reason=reason,
        metadata={
            "ratio_threshold": config.ratio_threshold,
            "ratio_comparison": "strict_best_less_than_ratio_times_second_best",
            "zero_distance_ties": "rejected_as_ambiguous",
            "mutual_nearest": bool(config.mutual_nearest),
            "minimum_matches": int(config.minimum_matches),
            "uniqueness_policy": "one_source_to_one_destination; destination conflicts choose minimum distance then source index",
            "source_count": int(source_count),
            "destination_count": int(destination_count),
            "source_ties_rejected": rejected_source_ties,
            "ratio_rejected": rejected_ratio,
            "mutual_rejected": rejected_mutual,
            "duplicate_destination_drops": duplicate_destination_drops,
            "coordinate_convention": _CONVENTION,
            "match_direction": "source_to_destination",
            "orb_wta_k": source_wta_k,
        },
    )
