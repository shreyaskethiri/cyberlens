"""Robust source-to-destination homography estimation for standalone M4.

P2.3 estimates a transform from already matched feature points. P2.4's separate
reliability assessment is implemented in :mod:`m4_standalone.registration_quality`.
No identity transform is substituted on failure, and no ground-truth data is
read or used by this estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from m4_standalone.geometry import Homography, projective_transform
from m4_standalone.matching import MatchResult

EstimatorMethod = Literal["RANSAC", "USAC"]
_CONVENTION = "m4_integer_pixel_centers_y_down_v1"
_FLOAT_EPS = np.finfo(np.float64).eps


class RegistrationError(ValueError):
    """Raised for malformed registration input or configuration."""


@dataclass(frozen=True)
class RegistrationConfig:
    """Validated OpenCV estimator controls.

    ``reprojection_threshold_px`` is an operational RANSAC/USAC inlier
    threshold, not the approved final P2 accuracy threshold. A seeded run is
    supported for USAC via ``UsacParams.randomGeneratorState``. Legacy OpenCV
    RANSAC uses process-global OpenCV RNG state; this module does not mutate
    that global state, so a seed is rejected for RANSAC.
    """

    method: EstimatorMethod = "RANSAC"
    reprojection_threshold_px: float = 3.0
    confidence: float = 0.995
    max_iterations: int = 2000
    random_seed: int | None = None

    def __post_init__(self) -> None:
        if self.method not in ("RANSAC", "USAC"):
            raise RegistrationError("method must be exactly 'RANSAC' or 'USAC'")
        threshold = self.reprojection_threshold_px
        if isinstance(threshold, (bool, np.bool_)) or not isinstance(
            threshold, (int, float, np.integer, np.floating)
        ) or not math.isfinite(float(threshold)) or float(threshold) <= 0:
            raise RegistrationError("reprojection_threshold_px must be finite and positive")
        confidence = self.confidence
        if isinstance(confidence, (bool, np.bool_)) or not isinstance(
            confidence, (int, float, np.integer, np.floating)
        ) or not math.isfinite(float(confidence)) or not 0.0 < float(confidence) < 1.0:
            raise RegistrationError("confidence must be finite and strictly between 0 and 1")
        iterations = self.max_iterations
        if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or int(iterations) <= 0:
            raise RegistrationError("max_iterations must be a positive integer")
        if self.random_seed is not None:
            seed = self.random_seed
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
                raise RegistrationError("random_seed must be a signed 32-bit integer or None")
            if not -(2**31) <= int(seed) < 2**31:
                raise RegistrationError("random_seed must be a signed 32-bit integer")
            if self.method != "USAC":
                raise RegistrationError(
                    "seeded reproducibility is unavailable for legacy RANSAC without changing global OpenCV RNG state; use USAC"
                )


@dataclass(frozen=True)
class RegistrationResult:
    """Estimate and diagnostics aligned to the original ``MatchResult.matches``."""

    status: Literal["ESTIMATED", "ESTIMATION_FAILED"]
    failure_code: str | None
    homography: Homography | None
    inlier_mask: np.ndarray
    residuals_px: np.ndarray
    inlier_count: int
    match_count: int
    median_inlier_residual_px: float | None
    rmse_inlier_residual_px: float | None
    max_inlier_residual_px: float | None
    source_space: str
    destination_space: str
    matches: tuple
    diagnostics: dict[str, object]


def _collinear(points: np.ndarray) -> bool:
    centered = points - np.mean(points, axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if singular_values.size < 2 or singular_values[0] == 0.0:
        return True
    tolerance = 64.0 * _FLOAT_EPS * max(points.shape) * singular_values[0]
    return bool(singular_values[-1] <= tolerance)


def _validate_matches(matches: MatchResult) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(matches, MatchResult):
        raise RegistrationError("matches must be a MatchResult")
    if matches.status != "MATCHED":
        raise RegistrationError(f"input match result is not MATCHED (status={matches.status})")
    if matches.detector not in ("sift", "orb"):
        raise RegistrationError("match result detector is malformed")
    if matches.detector == "sift" and matches.distance_metric != "L2":
        raise RegistrationError("SIFT match result must use L2 distance")
    if not isinstance(matches.metadata, dict):
        raise RegistrationError("match result metadata must be a dictionary")
    if matches.detector == "orb":
        wta_k = matches.metadata.get("orb_wta_k")
        if isinstance(wta_k, (bool, np.bool_)) or not isinstance(wta_k, (int, np.integer)) or wta_k not in (2, 3, 4):
            raise RegistrationError("ORB WTA_K metadata is missing or invalid")
        required_metric = "HAMMING" if wta_k == 2 else "HAMMING2"
        if matches.distance_metric != required_metric:
            raise RegistrationError(f"ORB WTA_K={wta_k} correspondences must use {required_metric}")
    if matches.metadata.get("coordinate_convention") != _CONVENTION:
        raise RegistrationError("match coordinate convention is missing or unsupported")
    if matches.metadata.get("match_direction") != "source_to_destination":
        raise RegistrationError("matches must explicitly preserve source-to-destination direction")
    if not isinstance(matches.source_space, str) or not matches.source_space.strip():
        raise RegistrationError("source coordinate space is missing")
    if not isinstance(matches.destination_space, str) or not matches.destination_space.strip():
        raise RegistrationError("destination coordinate space is missing")
    if not isinstance(matches.matches, tuple):
        raise RegistrationError("matches must be an immutable tuple of FeatureMatch records")
    if len(matches.matches) < 4:
        raise RegistrationError("at least four correspondences are required for a homography")
    source_points: list[tuple[float, float]] = []
    destination_points: list[tuple[float, float]] = []
    source_indices: set[int] = set()
    destination_indices: set[int] = set()
    source_count = matches.metadata.get("source_count")
    destination_count = matches.metadata.get("destination_count")
    if (
        isinstance(source_count, bool)
        or not isinstance(source_count, (int, np.integer))
        or isinstance(destination_count, bool)
        or not isinstance(destination_count, (int, np.integer))
    ):
        raise RegistrationError("match result feature-count metadata is malformed")
    for position, match in enumerate(matches.matches):
        try:
            source_index, destination_index = match.source_index, match.destination_index
            source_xy, destination_xy = match.source_point_xy, match.destination_point_xy
            distance = match.distance
        except AttributeError as exc:
            raise RegistrationError(f"match at position {position} is malformed") from exc
        if (
            isinstance(source_index, bool)
            or not isinstance(source_index, (int, np.integer))
            or isinstance(destination_index, bool)
            or not isinstance(destination_index, (int, np.integer))
            or not 0 <= int(source_index) < int(source_count)
            or not 0 <= int(destination_index) < int(destination_count)
        ):
            raise RegistrationError(f"match at position {position} has an invalid feature index")
        if int(source_index) in source_indices or int(destination_index) in destination_indices:
            raise RegistrationError("duplicate source or destination feature indices are not allowed")
        source_indices.add(int(source_index))
        destination_indices.add(int(destination_index))
        try:
            source_pair = np.asarray(source_xy, dtype=np.float64)
            destination_pair = np.asarray(destination_xy, dtype=np.float64)
            descriptor_distance = float(distance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RegistrationError(f"match at position {position} has malformed point coordinates") from exc
        if source_pair.shape != (2,) or destination_pair.shape != (2,):
            raise RegistrationError(f"match at position {position} coordinates must be (x,y) pairs")
        sx, sy = map(float, source_pair)
        dx, dy = map(float, destination_pair)
        if not all(math.isfinite(value) for value in (sx, sy, dx, dy, descriptor_distance)) or descriptor_distance < 0:
            raise RegistrationError(f"match at position {position} contains invalid numeric values")
        source_points.append((sx, sy))
        destination_points.append((dx, dy))
    return np.asarray(source_points, dtype=np.float64), np.asarray(destination_points, dtype=np.float64)


def _unique_coordinate_match_indices(matches: MatchResult) -> list[int]:
    """Retain the lowest-distance match per exact source/destination point."""
    ranked = sorted(
        range(len(matches.matches)),
        key=lambda index: (
            float(matches.matches[index].distance),
            int(matches.matches[index].source_index),
            int(matches.matches[index].destination_index),
            index,
        ),
    )
    seen_source: set[tuple[float, float]] = set()
    seen_destination: set[tuple[float, float]] = set()
    retained: list[int] = []
    for index in ranked:
        match = matches.matches[index]
        source_point = tuple(map(float, match.source_point_xy))
        destination_point = tuple(map(float, match.destination_point_xy))
        if source_point in seen_source or destination_point in seen_destination:
            continue
        seen_source.add(source_point)
        seen_destination.add(destination_point)
        retained.append(index)
    return sorted(retained)


def _scatter_filtered(
    values: np.ndarray, indices: list[int], full_count: int, *, fill_value: float | bool
) -> np.ndarray:
    output = np.full(full_count, fill_value, dtype=values.dtype)
    output[np.asarray(indices, dtype=np.int64)] = values
    return output


def _failed(
    code: str,
    message: str,
    matches: MatchResult,
    *,
    inlier_mask: np.ndarray | None = None,
    residuals: np.ndarray | None = None,
    diagnostics: dict[str, object] | None = None,
) -> RegistrationResult:
    count = len(matches.matches) if isinstance(matches, MatchResult) else 0
    mask = np.zeros(count, dtype=bool) if inlier_mask is None else np.asarray(inlier_mask, dtype=bool)
    errors = np.full(count, np.inf, dtype=np.float64) if residuals is None else np.asarray(residuals, dtype=np.float64)
    mask.setflags(write=False)
    errors.setflags(write=False)
    return RegistrationResult(
        status="ESTIMATION_FAILED",
        failure_code=code,
        homography=None,
        inlier_mask=mask,
        residuals_px=errors,
        inlier_count=int(mask.sum()),
        match_count=count,
        median_inlier_residual_px=None,
        rmse_inlier_residual_px=None,
        max_inlier_residual_px=None,
        source_space=getattr(matches, "source_space", ""),
        destination_space=getattr(matches, "destination_space", ""),
        matches=getattr(matches, "matches", ()),
        diagnostics={"failure_message": message, **(diagnostics or {})},
    )


def _residuals(matrix: np.ndarray, source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((source, np.ones(len(source), dtype=np.float64)))
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]
    scale = (
        np.abs(source[:, 0] * matrix[2, 0])
        + np.abs(source[:, 1] * matrix[2, 1])
        + abs(matrix[2, 2])
    )
    valid = np.isfinite(mapped).all(axis=1) & (np.abs(denominator) > 64 * _FLOAT_EPS * scale)
    result = np.full(len(source), np.inf, dtype=np.float64)
    if np.any(valid):
        points = mapped[valid, :2] / denominator[valid, None]
        result[valid] = np.linalg.norm(points - destination[valid], axis=1)
    return result


def estimate_homography(
    matches: MatchResult,
    *,
    config: RegistrationConfig = RegistrationConfig(),
) -> RegistrationResult:
    """Estimate a forward homography from validated source-to-destination matches."""
    if not isinstance(config, RegistrationConfig):
        raise RegistrationError("config must be a RegistrationConfig")
    try:
        full_source, full_destination = _validate_matches(matches)
    except RegistrationError as exc:
        message = str(exc)
        code = (
            "INSUFFICIENT_CORRESPONDENCES"
            if "at least four" in message
            else "INSUFFICIENT_MATCHES"
            if "not MATCHED" in message
            else "DEGENERATE_CORRESPONDENCES"
            if "collinear" in message or "duplicate" in message
            else "INVALID_MATCH_INPUT"
        )
        return _failed(code, message, matches)

    estimation_indices = _unique_coordinate_match_indices(matches)
    source = full_source[np.asarray(estimation_indices, dtype=np.int64)]
    destination = full_destination[np.asarray(estimation_indices, dtype=np.int64)]
    base_diagnostics: dict[str, object] = {
        "estimation_input_count": len(estimation_indices),
        "duplicate_coordinate_rejections": len(matches.matches) - len(estimation_indices),
        "estimation_match_indices": estimation_indices,
        "inlier_mask_order": "original MatchResult.matches tuple order; rejected duplicate coordinates are false",
    }
    if len(estimation_indices) < 4:
        return _failed(
            "INSUFFICIENT_AFTER_DUPLICATE_FILTER",
            "fewer than four unique source/destination coordinate correspondences remain",
            matches,
            diagnostics=base_diagnostics,
        )
    if _collinear(source):
        return _failed("DEGENERATE_CORRESPONDENCES", "source correspondences are collinear or numerically degenerate", matches, diagnostics=base_diagnostics)
    if _collinear(destination):
        return _failed("DEGENERATE_CORRESPONDENCES", "destination correspondences are collinear or numerically degenerate", matches, diagnostics=base_diagnostics)

    if config.method == "USAC" and not hasattr(cv2, "UsacParams"):
        return _failed("USAC_UNAVAILABLE", "installed OpenCV does not expose UsacParams", matches, diagnostics=base_diagnostics)
    try:
        source_cv = np.ascontiguousarray(source.reshape(-1, 1, 2), dtype=np.float64)
        destination_cv = np.ascontiguousarray(destination.reshape(-1, 1, 2), dtype=np.float64)
        if config.method == "RANSAC":
            matrix, raw_mask = cv2.findHomography(
                source_cv,
                destination_cv,
                cv2.RANSAC,
                float(config.reprojection_threshold_px),
                None,
                int(config.max_iterations),
                float(config.confidence),
            )
            usac_parameters = None
        else:
            params = cv2.UsacParams()
            params.threshold = float(config.reprojection_threshold_px)
            params.confidence = float(config.confidence)
            params.maxIterations = int(config.max_iterations)
            if config.random_seed is not None:
                params.randomGeneratorState = int(config.random_seed)
            matrix, raw_mask = cv2.findHomography(source_cv, destination_cv, params)
            usac_parameters = {
                "random_generator_state": int(params.randomGeneratorState),
                "sampler": int(params.sampler),
                "score": int(params.score),
                "local_optimization_method": int(params.loMethod),
                "local_optimization_iterations": int(params.loIterations),
            }
    except (cv2.error, TypeError, AttributeError) as exc:
        return _failed(
            "ESTIMATOR_ERROR",
            f"OpenCV {config.method} failed: {type(exc).__name__}: {exc}",
            matches,
            diagnostics=base_diagnostics,
        )
    if matrix is None or raw_mask is None:
        return _failed("NO_MODEL", f"OpenCV {config.method} returned no homography", matches, diagnostics=base_diagnostics)
    mask_array = np.asarray(raw_mask)
    if mask_array.size != len(estimation_indices) or not np.isin(mask_array, (0, 1)).all():
        return _failed("INVALID_INLIER_MASK", "OpenCV returned a malformed inlier mask", matches, diagnostics=base_diagnostics)
    filtered_mask = mask_array.reshape(-1).astype(bool)
    inlier_mask = _scatter_filtered(filtered_mask, estimation_indices, len(matches.matches), fill_value=False)
    try:
        matrix_array = np.asarray(matrix, dtype=np.float64)
        if matrix_array.shape != (3, 3) or not np.isfinite(matrix_array).all():
            raise ValueError("homography matrix must be finite with shape (3,3)")
        scale = matrix_array[2, 2]
        if abs(scale) <= 64 * _FLOAT_EPS * np.max(np.abs(matrix_array)):
            scale = np.max(np.abs(matrix_array))
        normalized = matrix_array / scale
        transform = projective_transform(
            normalized,
            source_space=matches.source_space,
            destination_space=matches.destination_space,
        )
    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
        return _failed("NUMERICALLY_UNSAFE_HOMOGRAPHY", str(exc), matches, inlier_mask=inlier_mask, diagnostics=base_diagnostics)

    filtered_residuals = _residuals(transform.matrix, source, destination)
    residuals = _scatter_filtered(filtered_residuals, estimation_indices, len(matches.matches), fill_value=np.inf)
    if np.any(filtered_mask & ~np.isfinite(filtered_residuals)):
        return _failed(
            "INVALID_INLIER_PROJECTION",
            "OpenCV marked a correspondence inlier whose forward projection is invalid",
            matches,
            inlier_mask=inlier_mask,
            residuals=residuals,
            diagnostics=base_diagnostics,
        )
    threshold = float(config.reprojection_threshold_px)
    tolerance = 64 * _FLOAT_EPS * max(1.0, threshold)
    if np.any(filtered_mask & (filtered_residuals > threshold + tolerance)):
        return _failed(
            "INLIER_MASK_RESIDUAL_CONFLICT",
            "OpenCV inlier mask conflicts with independently recomputed forward residuals",
            matches,
            inlier_mask=inlier_mask,
            residuals=residuals,
            diagnostics=base_diagnostics,
        )
    inlier_count = int(inlier_mask.sum())
    if inlier_count < 4:
        return _failed(
            "INSUFFICIENT_INLIERS",
            f"robust estimator found {inlier_count} inliers; a homography requires at least four",
            matches,
            inlier_mask=inlier_mask,
            residuals=residuals,
            diagnostics={"method": config.method, **base_diagnostics},
        )
    if _collinear(source[filtered_mask]) or _collinear(destination[filtered_mask]):
        return _failed(
            "DEGENERATE_INLIERS",
            "robust estimator inliers are collinear or numerically degenerate",
            matches,
            inlier_mask=inlier_mask,
            residuals=residuals,
            diagnostics={"method": config.method, **base_diagnostics},
        )

    inlier_residuals = filtered_residuals[filtered_mask]
    inlier_mask.setflags(write=False)
    residuals.setflags(write=False)
    return RegistrationResult(
        status="ESTIMATED",
        failure_code=None,
        homography=transform,
        inlier_mask=inlier_mask,
        residuals_px=residuals,
        inlier_count=inlier_count,
        match_count=len(matches.matches),
        median_inlier_residual_px=float(np.median(inlier_residuals)),
        rmse_inlier_residual_px=float(np.sqrt(np.mean(inlier_residuals**2))),
        max_inlier_residual_px=float(np.max(inlier_residuals)),
        source_space=matches.source_space,
        destination_space=matches.destination_space,
        matches=matches.matches,
        diagnostics={
            "method": config.method,
            "reprojection_threshold_px": threshold,
            "confidence": float(config.confidence),
            "max_iterations": int(config.max_iterations),
            "random_seed": config.random_seed,
            "opencv_version": cv2.__version__,
            "coordinate_convention": _CONVENTION,
            "transform_direction": "forward_source_to_destination",
            **base_diagnostics,
            "usac_parameters": usac_parameters,
            "seeded_reproducibility": bool(config.method == "USAC" and config.random_seed is not None),
        },
    )
