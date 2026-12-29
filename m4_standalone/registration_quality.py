"""Operational reliability checks for P2 homography estimates.

The defaults below are proposed engineering gates, not approved M4 acceptance
thresholds and not claims of ground-truth accuracy. They must be reviewed when
P2.5 freezes its evaluation protocol. A RELIABLE result means only that the
estimate passes these configured algorithmic consistency checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from m4_standalone.registration import RegistrationResult

_FLOAT_EPS = np.finfo(np.float64).eps


class ReliabilityError(ValueError):
    """Raised for invalid reliability-check inputs or policy configuration."""


@dataclass(frozen=True)
class ReliabilityConfig:
    """Provisional algorithmic quality gates, explicitly not P2 acceptance."""

    minimum_inliers: int = 8
    minimum_inlier_ratio: float = 0.25
    minimum_spatial_coverage: float = 0.01
    maximum_inlier_rmse_px: float = 3.0
    maximum_homography_condition: float = 1.0e12

    def __post_init__(self) -> None:
        if isinstance(self.minimum_inliers, (bool, np.bool_)) or not isinstance(
            self.minimum_inliers, (int, np.integer)
        ) or int(self.minimum_inliers) < 4:
            raise ReliabilityError("minimum_inliers must be an integer of at least four")
        for field_name in ("minimum_inlier_ratio", "minimum_spatial_coverage"):
            value = getattr(self, field_name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ReliabilityError(f"{field_name} must be finite and in [0,1]")
        for field_name in ("maximum_inlier_rmse_px", "maximum_homography_condition"):
            value = getattr(self, field_name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ReliabilityError(f"{field_name} must be finite and positive")


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Algorithmic reliability decision plus auditable diagnostics."""

    status: Literal["RELIABLE", "UNRELIABLE"]
    failure_codes: tuple[str, ...]
    reason: str | None
    inlier_ratio: float
    source_spatial_coverage: float
    destination_spatial_coverage: float
    homography_condition: float | None
    diagnostics: dict[str, object]


def _image_size(value: object, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or int(dimension) < 2
            for dimension in value
        )
    ):
        raise ReliabilityError(f"{name} must be (height,width) with integer dimensions >= 2")
    return int(value[0]), int(value[1])


def _convex_hull_area(points: np.ndarray) -> float:
    unique = sorted(set((float(x), float(y)) for x, y in points))
    if len(unique) < 3:
        return 0.0

    def cross(origin, first, second):
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (second[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    return abs(
        sum(
            hull[index][0] * hull[(index + 1) % len(hull)][1]
            - hull[(index + 1) % len(hull)][0] * hull[index][1]
            for index in range(len(hull))
        )
    ) * 0.5


def _coverage(points: np.ndarray, size_hw: tuple[int, int]) -> float:
    height, width = size_hw
    pixel_domain_area = float((height - 1) * (width - 1))
    if pixel_domain_area <= 0.0:
        return 0.0
    return min(1.0, _convex_hull_area(points) / pixel_domain_area)


def _domain_horizon_crosses(matrix: np.ndarray, size_hw: tuple[int, int]) -> bool:
    height, width = size_hw
    corners = np.asarray(
        [[0.0, 0.0, 1.0], [width - 1.0, 0.0, 1.0], [0.0, height - 1.0, 1.0], [width - 1.0, height - 1.0, 1.0]],
        dtype=np.float64,
    )
    values = corners @ matrix[2, :]
    scales = np.abs(corners[:, 0] * matrix[2, 0]) + np.abs(corners[:, 1] * matrix[2, 1]) + abs(matrix[2, 2])
    tolerance = 64.0 * _FLOAT_EPS * scales
    return bool(np.any(np.abs(values) <= tolerance) or not (np.all(values > 0.0) or np.all(values < 0.0)))


def _recompute_residuals(matrix: np.ndarray, source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((source, np.ones(len(source), dtype=np.float64)))
    projected = homogeneous @ matrix.T
    denominator = projected[:, 2]
    scale = np.abs(source[:, 0] * matrix[2, 0]) + np.abs(source[:, 1] * matrix[2, 1]) + abs(matrix[2, 2])
    valid = np.isfinite(projected).all(axis=1) & (np.abs(denominator) > 64.0 * _FLOAT_EPS * scale)
    result = np.full(len(source), np.inf, dtype=np.float64)
    if np.any(valid):
        normalized = projected[valid, :2] / denominator[valid, None]
        result[valid] = np.linalg.norm(normalized - destination[valid], axis=1)
    return result


def assess_registration(
    estimate: RegistrationResult,
    *,
    source_image_size_hw: tuple[int, int],
    destination_image_size_hw: tuple[int, int],
    config: ReliabilityConfig = ReliabilityConfig(),
) -> ReliabilityAssessment:
    """Apply explicit operational checks, without claiming ground-truth accuracy."""
    if not isinstance(config, ReliabilityConfig):
        raise ReliabilityError("config must be a ReliabilityConfig")
    if not isinstance(estimate, RegistrationResult):
        raise ReliabilityError("estimate must be a RegistrationResult")
    source_size = _image_size(source_image_size_hw, "source_image_size_hw")
    destination_size = _image_size(destination_image_size_hw, "destination_image_size_hw")
    match_count = int(estimate.match_count)
    inlier_count = int(estimate.inlier_count)
    estimation_count = estimate.diagnostics.get("estimation_input_count", match_count)
    if isinstance(estimation_count, bool) or not isinstance(estimation_count, int) or not 0 <= estimation_count <= match_count:
        estimation_count = -1
    ratio = float(inlier_count / estimation_count) if estimation_count > 0 else 0.0
    failure_codes: list[str] = []
    source_coverage = 0.0
    destination_coverage = 0.0
    condition: float | None = None
    mask_valid = (
        isinstance(estimate.inlier_mask, np.ndarray)
        and estimate.inlier_mask.dtype == np.bool_
        and estimate.inlier_mask.shape == (match_count,)
    )
    residuals_valid = (
        isinstance(estimate.residuals_px, np.ndarray)
        and estimate.residuals_px.dtype == np.float64
        and estimate.residuals_px.shape == (match_count,)
    )
    matches_valid = isinstance(estimate.matches, tuple) and len(estimate.matches) == match_count
    coordinates_valid = matches_valid
    if matches_valid:
        try:
            all_source_points = np.asarray(
                [match.source_point_xy for match in estimate.matches], dtype=np.float64
            ).reshape(-1, 2)
            all_destination_points = np.asarray(
                [match.destination_point_xy for match in estimate.matches], dtype=np.float64
            ).reshape(-1, 2)
            source_height, source_width = source_size
            destination_height, destination_width = destination_size
            coordinates_valid = bool(
                np.isfinite(all_source_points).all()
                and np.isfinite(all_destination_points).all()
                and np.all((all_source_points[:, 0] >= 0.0) & (all_source_points[:, 0] <= source_width - 1))
                and np.all((all_source_points[:, 1] >= 0.0) & (all_source_points[:, 1] <= source_height - 1))
                and np.all((all_destination_points[:, 0] >= 0.0) & (all_destination_points[:, 0] <= destination_width - 1))
                and np.all((all_destination_points[:, 1] >= 0.0) & (all_destination_points[:, 1] <= destination_height - 1))
            )
        except (AttributeError, TypeError, ValueError):
            coordinates_valid = False

    if estimate.status != "ESTIMATED" or estimate.homography is None:
        failure_codes.append("ESTIMATOR_FAILED")
    if (
        match_count <= 0
        or not mask_valid
        or not residuals_valid
        or not matches_valid
        or not coordinates_valid
        or (mask_valid and inlier_count != int(np.count_nonzero(estimate.inlier_mask)))
    ):
        failure_codes.append("MALFORMED_ESTIMATE_DIAGNOSTICS")
    if not coordinates_valid:
        failure_codes.append("FEATURE_COORDINATE_OUT_OF_BOUNDS_OR_MALFORMED")
    if estimate.inlier_count < int(config.minimum_inliers):
        failure_codes.append("INSUFFICIENT_INLIER_SUPPORT")
    if ratio < float(config.minimum_inlier_ratio):
        failure_codes.append("LOW_INLIER_RATIO")

    if estimate.homography is not None and estimate.status == "ESTIMATED" and mask_valid and matches_valid and coordinates_valid:
        source_inliers = np.asarray(
            [match.source_point_xy for match, is_inlier in zip(estimate.matches, estimate.inlier_mask) if is_inlier],
            dtype=np.float64,
        ).reshape(-1, 2)
        destination_inliers = np.asarray(
            [match.destination_point_xy for match, is_inlier in zip(estimate.matches, estimate.inlier_mask) if is_inlier],
            dtype=np.float64,
        ).reshape(-1, 2)
        all_source = np.asarray([match.source_point_xy for match in estimate.matches], dtype=np.float64).reshape(-1, 2)
        all_destination = np.asarray([match.destination_point_xy for match in estimate.matches], dtype=np.float64).reshape(-1, 2)
        estimation_indices = estimate.diagnostics.get("estimation_match_indices", list(range(match_count)))
        if (
            not isinstance(estimation_indices, list)
            or any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < match_count for index in estimation_indices)
            or len(set(estimation_indices)) != len(estimation_indices)
            or estimation_count < 0
            or len(estimation_indices) != estimation_count
        ):
            failure_codes.append("INVALID_ESTIMATION_MATCH_INDICES")
            estimation_indices = []
        recomputed = np.full(match_count, np.inf, dtype=np.float64)
        if estimation_indices:
            selected = np.asarray(estimation_indices, dtype=np.int64)
            recomputed[selected] = _recompute_residuals(
                estimate.homography.matrix, all_source[selected], all_destination[selected]
            )
        if residuals_valid and not np.allclose(
            recomputed, estimate.residuals_px, rtol=1e-9, atol=1e-10, equal_nan=False
        ):
            failure_codes.append("RESIDUAL_ARRAY_DOES_NOT_MATCH_HOMOGRAPHY")
        source_coverage = _coverage(source_inliers, source_size)
        destination_coverage = _coverage(destination_inliers, destination_size)
        if source_coverage < float(config.minimum_spatial_coverage):
            failure_codes.append("INSUFFICIENT_SOURCE_SPATIAL_COVERAGE")
        if destination_coverage < float(config.minimum_spatial_coverage):
            failure_codes.append("INSUFFICIENT_DESTINATION_SPATIAL_COVERAGE")
        condition = float(np.linalg.cond(estimate.homography.matrix))
        if not math.isfinite(condition) or condition > float(config.maximum_homography_condition):
            failure_codes.append("NUMERICALLY_UNSAFE_HOMOGRAPHY")
        if _domain_horizon_crosses(estimate.homography.matrix, source_size):
            failure_codes.append("SOURCE_DOMAIN_HORIZON_CROSSING")
        try:
            inverse = estimate.homography.inverse()
        except ValueError:
            failure_codes.append("NON_INVERTIBLE_HOMOGRAPHY")
        else:
            if _domain_horizon_crosses(inverse.matrix, destination_size):
                failure_codes.append("DESTINATION_DOMAIN_HORIZON_CROSSING")
    else:
        source_inliers = np.empty((0, 2), dtype=np.float64)
        destination_inliers = np.empty((0, 2), dtype=np.float64)

    if mask_valid and residuals_valid:
        inlier_residuals = estimate.residuals_px[estimate.inlier_mask]
    else:
        inlier_residuals = np.empty((0,), dtype=np.float64)
    if inlier_residuals.size:
        computed_rmse = float(np.sqrt(np.mean(inlier_residuals**2)))
        computed_median = float(np.median(inlier_residuals))
        computed_max = float(np.max(inlier_residuals))
        metrics = (
            estimate.rmse_inlier_residual_px,
            estimate.median_inlier_residual_px,
            estimate.max_inlier_residual_px,
        )
        if any(value is None or not math.isfinite(float(value)) for value in metrics):
            failure_codes.append("INVALID_INLIER_RESIDUAL_METRIC")
        elif not (
            math.isclose(float(metrics[0]), computed_rmse, rel_tol=1e-9, abs_tol=1e-12)
            and math.isclose(float(metrics[1]), computed_median, rel_tol=1e-9, abs_tol=1e-12)
            and math.isclose(float(metrics[2]), computed_max, rel_tol=1e-9, abs_tol=1e-12)
        ):
            failure_codes.append("INLIER_RESIDUAL_METRIC_INCONSISTENCY")
    else:
        computed_rmse = math.inf
        failure_codes.append("INVALID_INLIER_RESIDUAL_METRIC")
    if not math.isfinite(computed_rmse):
        failure_codes.append("INVALID_INLIER_RESIDUAL_METRIC")
    elif computed_rmse > float(config.maximum_inlier_rmse_px):
        failure_codes.append("INLIER_RMSE_EXCEEDS_OPERATIONAL_LIMIT")
    if inlier_residuals.size and not np.isfinite(inlier_residuals).all():
        failure_codes.append("NONFINITE_INLIER_RESIDUAL")

    failures = tuple(dict.fromkeys(failure_codes))
    diagnostics = {
        "decision_scope": "algorithmic_reliability_only_not_ground_truth_accuracy",
        "threshold_classification": "proposed_operational_heuristics_not_approved_acceptance_thresholds",
        "configured_gates": {
            "minimum_inliers": int(config.minimum_inliers),
            "minimum_inlier_ratio": float(config.minimum_inlier_ratio),
            "minimum_spatial_coverage": float(config.minimum_spatial_coverage),
            "maximum_inlier_rmse_px": float(config.maximum_inlier_rmse_px),
            "maximum_homography_condition": float(config.maximum_homography_condition),
        },
        "source_image_size_hw": source_size,
        "destination_image_size_hw": destination_size,
        "inlier_count": inlier_count,
        "match_count": match_count,
        "estimation_input_count": estimation_count,
        "inlier_residual_count": int(inlier_residuals.size),
        "estimator_failure_code": estimate.failure_code,
    }
    return ReliabilityAssessment(
        status="UNRELIABLE" if failures else "RELIABLE",
        failure_codes=failures,
        reason=";".join(failures) if failures else None,
        inlier_ratio=ratio,
        source_spatial_coverage=source_coverage,
        destination_spatial_coverage=destination_coverage,
        homography_condition=condition,
        diagnostics=diagnostics,
    )
