"""Frozen, reproducible P2.5 synthetic registration evaluation harness.

This module freezes all case inputs before feature estimation, verifies the
frozen manifest and regenerated image hashes before evaluation, and emits
per-case JSONL plus aggregate JSON/Markdown evidence. It never accesses Songdo.

Protocol choices that the approved plan leaves unspecified are explicitly
labelled proposed in the manifest: two transform-family cases per approved
final seed (1001--1100) to satisfy 200 pairs/condition; 256x320 RGB inputs;
Gaussian source noise sigma=4 for the noisy condition; and JPEG quality 85 for
the JPEG condition. No final-case parameter tuning is performed by the
harness. Detector candidates SIFT and ORB are reported independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from m4_standalone.features import FeatureConfig, detect_features
from m4_standalone.matching import MatchingConfig, match_features
from m4_standalone.registration import RegistrationConfig, estimate_homography
from m4_standalone.registration_quality import ReliabilityConfig, assess_registration
from m4_standalone.renderer import render_reference
from m4_standalone.synthetic import SUPPORTED_TRANSFORMS, SyntheticCase, generate_synthetic_case

SCHEMA = "ps09.m4.p2.5-evaluation-protocol"
SCHEMA_VERSION = 1
CONDITIONS = ("clean", "noisy_sigma4", "jpeg_q85")
FINAL_SEEDS = tuple(range(1001, 1101))
IMAGE_SHAPE_HW = (256, 320)
TRANSFORM_COUNT_PER_SEED = 2
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_FILES = (
    "docs/m4/M4_PLAN.md",
    "docs/m4/M4_THRESHOLDS.md",
    "docs/M4_P0_CONVENTIONS.md",
    "docs/m4/P2_REGISTRATION_POLICY.md",
    "m4_standalone/geometry.py",
    "m4_standalone/features.py",
    "m4_standalone/matching.py",
    "m4_standalone/registration.py",
    "m4_standalone/registration_quality.py",
    "m4_standalone/renderer.py",
    "m4_standalone/synthetic.py",
    "m4_standalone/evaluation.py",
)


class EvaluationProtocolError(ValueError):
    """Raised for invalid, altered, or incomplete P2.5 evaluation evidence."""


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    header = _canonical_json_bytes({"dtype": array.dtype.str, "shape": list(array.shape)})
    return _sha256(header + b"\0" + np.ascontiguousarray(array).tobytes())


def _source_hashes() -> dict[str, str]:
    return {relative: _sha256((_PROJECT_ROOT / relative).read_bytes()) for relative in _SOURCE_FILES}


def _case_families(seed_index: int) -> tuple[str, str]:
    first = (seed_index * TRANSFORM_COUNT_PER_SEED) % len(SUPPORTED_TRANSFORMS)
    return tuple(SUPPORTED_TRANSFORMS[(first + slot) % len(SUPPORTED_TRANSFORMS)] for slot in range(TRANSFORM_COUNT_PER_SEED))  # type: ignore[return-value]


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok or encoded is None:
        raise EvaluationProtocolError("OpenCV failed to encode a synthetic JPEG input")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != bgr.shape or decoded.dtype != np.uint8:
        raise EvaluationProtocolError("OpenCV failed to decode the synthetic JPEG input")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _feature_rich_source(base: np.ndarray, seed: int) -> np.ndarray:
    """Add a frozen deterministic texture layer for registration evaluation."""
    image = base.copy()
    height, width = image.shape[:2]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 0x503235])))
    # Asymmetric line/corner structures plus small contrasting regions supply
    # stable SIFT/ORB keypoints without relying on machine fonts or global RNG.
    for index in range(220):
        x = int(rng.integers(5, width - 5))
        y = int(rng.integers(5, height - 5))
        length = int(rng.integers(3, 20))
        color = tuple(int(value) for value in rng.integers(25, 245, size=3))
        thickness = int(rng.integers(1, 3))
        kind = index % 3
        if kind == 0:
            x2 = min(width - 2, x + length)
            y2 = min(height - 2, y + int(rng.integers(-length // 2, length // 2 + 1)))
            cv2.line(image, (x, y), (x2, y2), color, thickness, lineType=cv2.LINE_8)
        elif kind == 1:
            side = max(2, length // 2)
            cv2.rectangle(image, (x, y), (min(width - 2, x + side), min(height - 2, y + side)), color, 1, lineType=cv2.LINE_8)
        else:
            cv2.circle(image, (x, y), max(1, length // 5), color, 1, lineType=cv2.LINE_8)
    return np.ascontiguousarray(image, dtype=np.uint8)


def _add_observation_noise(image: np.ndarray, seed: int, stream_id: int, sigma: float) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 0x4E4F4953, stream_id])))
    noise = rng.normal(0.0, sigma, size=image.shape)
    return np.clip(np.rint(image.astype(np.float64) + noise), 0.0, 255.0).astype(np.uint8)


def _make_case(seed: int, transform_kind: str, condition: str) -> tuple[SyntheticCase, np.ndarray, np.ndarray]:
    if condition not in CONDITIONS:
        raise EvaluationProtocolError(f"unsupported evaluation condition: {condition}")
    case = generate_synthetic_case(
        seed=seed,
        transform_kind=transform_kind,
        image_shape=IMAGE_SHAPE_HW,
        color_mode="rgb",
        noise_sigma=0.0,
        partial_overlap=False,
    )
    source = _feature_rich_source(case.source_image, seed)
    destination_result = render_reference(
        source,
        case.ground_truth,
        case.destination_image.shape[:2],
        fill_value=0,
    )
    destination = destination_result.image
    if condition == "noisy_sigma4":
        source = _add_observation_noise(source, seed, 0, 4.0)
        destination = _add_observation_noise(destination, seed, 1, 4.0)
    if condition == "jpeg_q85":
        source = _jpeg_roundtrip(source, quality=85)
        destination = _jpeg_roundtrip(destination, quality=85)
    case = replace(case, source_image=source, destination_image=destination, valid_mask=destination_result.valid_mask)
    return case, source, destination


def _identity_corner_error(case: SyntheticCase) -> float:
    height, width = case.source_image.shape[:2]
    corners = np.asarray(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float64,
    )
    truth = case.ground_truth.map_points(corners)
    return float(np.sqrt(np.mean(np.sum((corners - truth) ** 2, axis=1))))


def _float_hex_matrix(matrix: np.ndarray) -> list[list[str]]:
    return [[float(value).hex() for value in row] for row in matrix]


def build_protocol_manifest(
    *,
    seeds: Iterable[int] = FINAL_SEEDS,
    conditions: Iterable[str] = CONDITIONS,
) -> dict[str, Any]:
    """Build a frozen protocol manifest; defaults are the approved final set.

    Non-default seed/condition arguments exist for unit tests and must not be
    used for final acceptance. This function generates/hashes inputs only; it
    does not run feature detection or registration.
    """
    raw_seed_values = tuple(seeds)
    if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) for seed in raw_seed_values):
        raise EvaluationProtocolError("seeds must be integer values")
    seed_values = tuple(int(seed) for seed in raw_seed_values)
    condition_values = tuple(conditions)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise EvaluationProtocolError("seed list must be non-empty and unique")
    if any(seed < 0 for seed in seed_values):
        raise EvaluationProtocolError("seeds must be non-negative integers")
    if not condition_values or any(condition not in CONDITIONS for condition in condition_values):
        raise EvaluationProtocolError("conditions must be selected from the frozen P2.5 condition list")
    if seed_values != FINAL_SEEDS or condition_values != CONDITIONS:
        is_final = False
    else:
        is_final = True

    case_rows = []
    for seed_index, seed in enumerate(seed_values):
        for transform_slot, transform_kind in enumerate(_case_families(seed_index)):
            for condition in condition_values:
                case, source, destination = _make_case(seed, transform_kind, condition)
                identity_error = _identity_corner_error(case)
                case_id = f"{condition}__{transform_kind}__seed{seed}__slot{transform_slot}"
                case_rows.append(
                    {
                        "case_id": case_id,
                        "condition": condition,
                        "seed": seed,
                        "transform_slot": transform_slot,
                        "transform_kind": transform_kind,
                        "source_space": case.ground_truth.source_space,
                        "destination_space": case.ground_truth.destination_space,
                        "transform_direction": "forward_source_to_destination",
                        "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
                        "image_size_hw": list(case.source_image.shape[:2]),
                        "source_image_sha256": _array_sha256(source),
                        "destination_image_sha256": _array_sha256(destination),
                        "ground_truth_matrix_float64_hex": _float_hex_matrix(case.ground_truth.matrix),
                        "ground_truth_sha256": _sha256(_canonical_json_bytes(_float_hex_matrix(case.ground_truth.matrix))),
                        "identity_baseline_corner_rms_px": identity_error,
                        "identity_motion_bin": "nontrivial_ge5px" if identity_error >= 5.0 else "lower_than_5px",
                        "valid_pixel_count": int(case.valid_mask.sum()),
                    }
                )

    family_counts = {kind: sum(row["transform_kind"] == kind for row in case_rows) // len(condition_values) for kind in SUPPORTED_TRANSFORMS}
    per_condition_counts = {
        condition: sum(row["condition"] == condition for row in case_rows) for condition in condition_values
    }
    motion_counts = {
        condition: {
            motion_bin: sum(
                row["condition"] == condition and row["identity_motion_bin"] == motion_bin
                for row in case_rows
            )
            for motion_bin in ("nontrivial_ge5px", "lower_than_5px")
        }
        for condition in condition_values
    }
    software = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads_observed": int(cv2.getNumThreads()),
        "platform": platform.platform(),
    }
    protocol: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "purpose": "final_acceptance" if is_final else "synthetic_unit_test_only",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approved_requirements": {
            "clean_median_corner_rms_px_lt": 0.1,
            "noisy_or_jpeg_median_corner_rms_px_lt": 0.3,
            "pairs_per_condition_minimum": 200,
            "pair_error_failure_px_gt": 1.0,
            "failure_rate_lt": 0.02,
            "always_better_than_identity": True,
            "identity_baseline_required_per_case": True,
        },
        "proposed_protocol_choices_not_owner_approved": {
            "pairs_per_condition": 200,
            "two_transform_cases_per_final_seed": True,
            "transform_families": list(SUPPORTED_TRANSFORMS),
            "tuning_only_detector_selection": "SIFT selected as primary for P2.5 gates from tuning seeds 1-20; ORB remains separately reported as a diagnostic. No final seed was used to select or tune this choice.",
            "image_size_hw": list(IMAGE_SHAPE_HW),
            "noisy_condition_sigma": 4.0,
            "jpeg_condition_quality": 85,
            "synthetic_texture": "220 seeded OpenCV line/rectangle/circle marks added to the source; destination generated with P1 reference renderer",
            "noise_application": "independent seeded Gaussian sigma=4 observations added to source and rendered destination after geometry sampling",
            "jpeg_application": "independent OpenCV JPEG encode/decode on source and destination RGB converted through BGR",
            "nontrivial_motion_reporting_cutoff_px": 5.0,
            "failure_policy": "count missing estimates, any UNRELIABLE result, or corner RMS >1px as operational failures; also report approved >1px accuracy failures separately",
            "identity_policy": "compare estimated corner RMS with identity for every produced estimate; report missing/unreliable separately and do not conflate reliability with accuracy",
            "median_policy": "report estimated-case median and reliable-estimate median with explicit denominators; missing cases are never assigned zero",
        },
        "case_plan": {
            "seeds": list(seed_values),
            "conditions": list(condition_values),
            "transform_cases_per_seed": TRANSFORM_COUNT_PER_SEED,
            "transform_family_counts_per_condition": family_counts,
            "case_counts_per_condition": per_condition_counts,
            "identity_motion_bin_counts_per_condition": motion_counts,
            "case_count": len(case_rows),
        },
        "pipeline_configuration": {
            "primary_acceptance_detector": "sift",
            "secondary_diagnostic_detector": "orb",
            "detector_gate_policy": "P2 acceptance gates apply to the preselected SIFT primary; ORB is reported as an independent diagnostic and is not silently substituted",
            "feature_detectors": {
                "sift": FeatureConfig(detector="sift", max_features=1500).__dict__,
                "orb": FeatureConfig(detector="orb", max_features=1500).__dict__,
            },
            "matcher": MatchingConfig(ratio_threshold=0.8, mutual_nearest=True, minimum_matches=1).__dict__,
            "estimator": {
                "method": "USAC",
                "reprojection_threshold_px": 3.0,
                "confidence": 0.995,
                "max_iterations": 2000,
                "random_seed": "seed*2 + transform_slot",
            },
            "reliability": ReliabilityConfig().__dict__,
            "reliability_threshold_classification": "proposed_operational_heuristics_not_approved_acceptance_thresholds",
        },
        "software": software,
        "source_file_sha256": _source_hashes(),
        "cases": case_rows,
    }
    protocol["protocol_sha256"] = _sha256(_canonical_json_bytes(protocol))
    return protocol


def write_protocol_manifest(path: str | Path, *, manifest: dict[str, Any] | None = None) -> str:
    """Create a manifest exactly once; never overwrite an existing protocol."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise EvaluationProtocolError(f"refusing to overwrite frozen protocol: {target}")
    payload = manifest if manifest is not None else build_protocol_manifest()
    with target.open("xb") as stream:
        stream.write(_canonical_json_bytes(payload) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return _sha256(target.read_bytes())


def load_protocol_manifest(path: str | Path, *, verify_code_hashes: bool = True) -> dict[str, Any]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationProtocolError(f"cannot read protocol manifest: {exc}") from exc
    if not isinstance(protocol, dict) or protocol.get("schema") != SCHEMA or protocol.get("schema_version") != SCHEMA_VERSION:
        raise EvaluationProtocolError("unsupported or malformed P2.5 protocol manifest")
    expected_digest = protocol.get("protocol_sha256")
    unsigned = dict(protocol)
    unsigned.pop("protocol_sha256", None)
    if not isinstance(expected_digest, str) or _sha256(_canonical_json_bytes(unsigned)) != expected_digest:
        raise EvaluationProtocolError("protocol manifest digest mismatch")
    if verify_code_hashes and protocol.get("source_file_sha256") != _source_hashes():
        raise EvaluationProtocolError("registration/evaluation source files differ from the frozen protocol")
    if protocol.get("purpose") != "final_acceptance":
        raise EvaluationProtocolError("unit-test protocol manifests cannot be used for final acceptance")
    if protocol.get("case_plan", {}).get("case_count") != 600:
        raise EvaluationProtocolError("final protocol does not contain 200 pairs in each of the three conditions")
    if protocol.get("case_plan", {}).get("seeds") != list(FINAL_SEEDS):
        raise EvaluationProtocolError("final protocol does not use the approved held-out seed range 1001--1100")
    if protocol.get("case_plan", {}).get("conditions") != list(CONDITIONS):
        raise EvaluationProtocolError("final protocol condition bins differ from the frozen P2.5 plan")
    cases = protocol.get("cases")
    if not isinstance(cases, list) or len(cases) != 600:
        raise EvaluationProtocolError("final protocol case list is malformed")
    case_ids = [case.get("case_id") for case in cases if isinstance(case, dict)]
    if len(case_ids) != 600 or len(set(case_ids)) != 600:
        raise EvaluationProtocolError("final protocol case IDs are missing or duplicated")
    for condition in CONDITIONS:
        condition_cases = [case for case in cases if case.get("condition") == condition]
        if len(condition_cases) != 200:
            raise EvaluationProtocolError(f"final protocol does not have 200 {condition} pairs")
        family_counts = {kind: sum(case.get("transform_kind") == kind for case in condition_cases) for kind in SUPPORTED_TRANSFORMS}
        if any(count != 40 for count in family_counts.values()):
            raise EvaluationProtocolError(f"transform families are not balanced for {condition}: {family_counts}")
    runtime = protocol.get("software", {})
    current_runtime = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads_observed": int(cv2.getNumThreads()),
        "platform": platform.platform(),
    }
    if runtime != current_runtime:
        raise EvaluationProtocolError("Python/OpenCV/NumPy/platform runtime differs from frozen protocol")
    return protocol


def _decode_matrix(encoded: list[list[str]]) -> np.ndarray:
    return np.asarray([[float.fromhex(value) for value in row] for row in encoded], dtype=np.float64)


def materialize_case(row: dict[str, Any]) -> tuple[SyntheticCase, np.ndarray, np.ndarray]:
    case, source, destination = _make_case(int(row["seed"]), str(row["transform_kind"]), str(row["condition"]))
    if list(source.shape[:2]) != row.get("image_size_hw"):
        raise EvaluationProtocolError(f"case image dimensions changed: {row.get('case_id')}")
    if _array_sha256(source) != row.get("source_image_sha256"):
        raise EvaluationProtocolError(f"source image bytes differ from frozen manifest: {row.get('case_id')}")
    if _array_sha256(destination) != row.get("destination_image_sha256"):
        raise EvaluationProtocolError(f"destination image bytes differ from frozen manifest: {row.get('case_id')}")
    expected_matrix = _decode_matrix(row["ground_truth_matrix_float64_hex"])
    if not np.array_equal(case.ground_truth.matrix, expected_matrix):
        raise EvaluationProtocolError(f"ground-truth homography differs from frozen manifest: {row.get('case_id')}")
    if _identity_corner_error(case) != float(row["identity_baseline_corner_rms_px"]):
        raise EvaluationProtocolError(f"identity baseline differs from frozen manifest: {row.get('case_id')}")
    return case, source, destination


def evaluate_case(case: SyntheticCase, source_image: np.ndarray, destination_image: np.ndarray, *, detector: str, usac_seed: int) -> dict[str, Any]:
    """Run one complete detector-to-reliability path and score four corners."""
    result: dict[str, Any] = {
        "case_id": case.metadata.get("case_id"),
        "detector": detector,
        "source_space": case.ground_truth.source_space,
        "destination_space": case.ground_truth.destination_space,
        "transform_direction": "forward_source_to_destination",
        "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
        "feature_counts": {},
        "matches": 0,
        "estimate_status": "NOT_RUN",
        "estimation_failure_code": None,
        "reliability_status": "NOT_RUN",
        "reliability_failure_codes": [],
        "corner_rms_px": None,
        "identity_baseline_corner_rms_px": _identity_corner_error(case),
        "strictly_better_than_identity": False,
        "usable_pipeline_better_than_identity": False,
        "operational_failure": True,
        "accuracy_failure_over_1px": True,
    }
    try:
        config = FeatureConfig(detector=detector, max_features=1500)
        source_features = detect_features(source_image, coordinate_space="source", config=config)
        destination_features = detect_features(destination_image, coordinate_space="destination", config=config)
        result["feature_counts"] = {"source": source_features.count, "destination": destination_features.count}
        matches = match_features(
            source_features,
            destination_features,
            config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=True, minimum_matches=1),
        )
        result["matches"] = len(matches.matches)
        result["matching_status"] = matches.status
        result["correspondences"] = [
            {
                "source_index": match.source_index,
                "destination_index": match.destination_index,
                "distance": float(match.distance),
                "source_point_xy": list(match.source_point_xy),
                "destination_point_xy": list(match.destination_point_xy),
            }
            for match in matches.matches
        ]
        if matches.status != "MATCHED":
            result["estimate_status"] = "ESTIMATION_FAILED"
            result["estimation_failure_code"] = "MATCHING_" + matches.status
            result["reliability_status"] = "UNRELIABLE"
            result["reliability_failure_codes"] = ["ESTIMATOR_FAILED", "INSUFFICIENT_INLIER_SUPPORT"]
            return result
        estimator = estimate_homography(
            matches,
            config=RegistrationConfig(
                method="USAC",
                reprojection_threshold_px=3.0,
                confidence=0.995,
                max_iterations=2000,
                random_seed=int(usac_seed),
            ),
        )
        result["estimate_status"] = estimator.status
        result["estimation_failure_code"] = estimator.failure_code
        result["inliers"] = estimator.inlier_count
        result["inlier_match_indices"] = np.flatnonzero(estimator.inlier_mask).tolist()
        if estimator.homography is not None:
            result["estimated_homography_matrix_float64_hex"] = _float_hex_matrix(estimator.homography.matrix)
        result["residual_rmse_px"] = estimator.rmse_inlier_residual_px
        if estimator.status != "ESTIMATED" or estimator.homography is None:
            assessment = assess_registration(
                estimator,
                source_image_size_hw=source_image.shape[:2],
                destination_image_size_hw=destination_image.shape[:2],
            )
            result["reliability_status"] = assessment.status
            result["reliability_failure_codes"] = list(assessment.failure_codes)
            return result
        assessment = assess_registration(
            estimator,
            source_image_size_hw=source_image.shape[:2],
            destination_image_size_hw=destination_image.shape[:2],
        )
        result["reliability_status"] = assessment.status
        result["reliability_failure_codes"] = list(assessment.failure_codes)
        height, width = source_image.shape[:2]
        corners = np.asarray(
            [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
            dtype=np.float64,
        )
        truth_points = case.ground_truth.map_points(corners)
        estimated_points = estimator.homography.map_points(corners)
        corner_error = float(np.sqrt(np.mean(np.sum((estimated_points - truth_points) ** 2, axis=1))))
        result["corner_rms_px"] = corner_error
        result["strictly_better_than_identity"] = bool(corner_error < result["identity_baseline_corner_rms_px"])
        result["usable_pipeline_better_than_identity"] = bool(
            assessment.status == "RELIABLE" and result["strictly_better_than_identity"]
        )
        result["accuracy_failure_over_1px"] = bool(corner_error > 1.0)
        result["operational_failure"] = bool(
            assessment.status != "RELIABLE" or result["accuracy_failure_over_1px"]
        )
        return result
    except Exception as exc:  # Convert processing exceptions into visible per-case failures.
        result["estimate_status"] = "PIPELINE_ERROR"
        result["estimation_failure_code"] = f"{type(exc).__name__}:{exc}"
        result["reliability_status"] = "UNRELIABLE"
        result["reliability_failure_codes"] = ["PIPELINE_ERROR"]
        return result


def _aggregate(rows: list[dict[str, Any]], detector: str, condition: str) -> dict[str, Any]:
    selected = [row for row in rows if row["detector"] == detector and row["condition"] == condition]
    errors = [float(row["corner_rms_px"]) for row in selected if row.get("corner_rms_px") is not None]
    reliable_errors = [
        float(row["corner_rms_px"])
        for row in selected
        if row.get("corner_rms_px") is not None and row["reliability_status"] == "RELIABLE"
    ]
    count = len(selected)
    operational_failures = sum(bool(row["operational_failure"]) for row in selected)
    accuracy_failures = sum(bool(row["accuracy_failure_over_1px"]) for row in selected)
    approved_failure_count = sum(
        row.get("corner_rms_px") is None or bool(row["accuracy_failure_over_1px"])
        for row in selected
    )
    not_better = sum(
        not bool(row["strictly_better_than_identity"])
        for row in selected
        if row.get("corner_rms_px") is not None
    )
    median_limit = 0.1 if condition == "clean" else 0.3
    failure_rate = operational_failures / count if count else 1.0
    approved_failure_rate = approved_failure_count / count if count else 1.0
    median_error = float(np.median(errors)) if errors else None
    median_reliable = float(np.median(reliable_errors)) if reliable_errors else None
    p95_error = float(np.percentile(errors, 95)) if errors else None
    return {
        "detector": detector,
        "condition": condition,
        "attempted_pairs": count,
        "estimated_pairs": len(errors),
        "reliable_pairs": len(reliable_errors),
        "missing_estimates": count - len(errors),
        "median_corner_rms_px_estimates": median_error,
        "p95_corner_rms_px_estimates": p95_error,
        "median_corner_rms_px_reliable_only": median_reliable,
        "approved_median_limit_px_strictly_less_than": median_limit,
        "accuracy_failures_over_1px_including_missing": accuracy_failures,
        "approved_failure_count_over_1px_or_missing": approved_failure_count,
        "approved_failure_rate_over_1px_or_missing": approved_failure_rate,
        "operational_failures_unreliable_or_over_1px_or_missing": operational_failures,
        "operational_failure_rate": failure_rate,
        "estimated_cases_not_better_than_identity": not_better,
        "all_cases_have_estimate_and_are_strictly_better_than_identity": count > 0 and len(errors) == count and not_better == 0,
        "all_estimated_cases_strictly_better_than_identity": bool(errors) and not_better == 0,
        "usable_pipeline_better_than_identity_count": sum(bool(row["usable_pipeline_better_than_identity"]) for row in selected),
        "median_threshold_pass": median_error is not None and median_error < median_limit,
        "approved_failure_rate_threshold_pass": approved_failure_rate < 0.02,
        "operational_failure_rate_threshold_pass_proposed_only": failure_rate < 0.02,
        "acceptance_role": "primary_gate" if detector == "sift" else "secondary_diagnostic_only",
        "diagnostic_metrics_observe_thresholds": (
            median_error is not None
            and median_error < median_limit
            and approved_failure_rate < 0.02
            and count > 0
            and len(errors) == count
            and not_better == 0
            and count >= 200
        ),
        "condition_pass": (
            median_error is not None
            and median_error < median_limit
            and approved_failure_rate < 0.02
            and count > 0
            and len(errors) == count
            and not_better == 0
            and count >= 200
        ) if detector == "sift" else None,
        "note": "approved failure rate is pair error >1px plus missing estimates; operational reliability failures are reported separately; medians use estimates only and missing attempts are never assigned zero",
    }


def _aggregate_family(rows: list[dict[str, Any]], detector: str, condition: str, transform_kind: str) -> dict[str, Any]:
    selected = [
        row for row in rows
        if row["detector"] == detector
        and row["condition"] == condition
        and row["transform_kind"] == transform_kind
    ]
    errors = [float(row["corner_rms_px"]) for row in selected if row.get("corner_rms_px") is not None]
    return {
        "detector": detector,
        "condition": condition,
        "transform_kind": transform_kind,
        "attempted_pairs": len(selected),
        "estimated_pairs": len(errors),
        "reliable_pairs": sum(row["reliability_status"] == "RELIABLE" for row in selected),
        "operational_failures": sum(bool(row["operational_failure"]) for row in selected),
        "median_corner_rms_px_estimates": float(np.median(errors)) if errors else None,
        "not_better_than_identity_count": sum(
            not row["strictly_better_than_identity"] for row in selected if row.get("corner_rms_px") is not None
        ),
        "gate_applied": False,
        "note": "descriptive sub-bin; approved gates apply at full condition level",
    }


def _aggregate_motion(rows: list[dict[str, Any]], detector: str, condition: str, motion_bin: str) -> dict[str, Any]:
    selected = [
        row for row in rows
        if row["detector"] == detector
        and row["condition"] == condition
        and row["identity_motion_bin"] == motion_bin
    ]
    errors = [float(row["corner_rms_px"]) for row in selected if row.get("corner_rms_px") is not None]
    return {
        "detector": detector,
        "condition": condition,
        "identity_motion_bin": motion_bin,
        "attempted_pairs": len(selected),
        "estimated_pairs": len(errors),
        "operational_failures": sum(bool(row["operational_failure"]) for row in selected),
        "median_corner_rms_px_estimates": float(np.median(errors)) if errors else None,
        "gate_applied": False,
        "note": "descriptive motion-amount subgroup; not a separate approved acceptance condition",
    }


def _primary_result_line(summary: dict[str, Any]) -> str:
    """Render the primary gated detector result without conflating diagnostics."""
    passed = summary.get("overall_primary_acceptance_pass")
    if not isinstance(passed, bool):
        raise EvaluationProtocolError("summary is missing the primary acceptance result")
    return f"**Primary SIFT acceptance result:** {'PASS' if passed else 'NO-GO'} under the frozen detector policy. ORB results are separately labeled diagnostics."


def _validate_run_summary(summary: object) -> dict[str, Any]:
    """Fail clearly if the report/CLI contract receives an incomplete summary."""
    required = {
        "run_status": str,
        "overall_primary_acceptance_pass": bool,
        "secondary_orb_diagnostic_conditions_meeting_same_metrics": int,
        "secondary_orb_diagnostic_condition_count": int,
    }
    if not isinstance(summary, dict):
        raise EvaluationProtocolError("run summary must be an object")
    for key, expected_type in required.items():
        value = summary.get(key)
        if isinstance(value, bool) and expected_type is int:
            raise EvaluationProtocolError(f"run summary field {key} has an invalid type")
        if not isinstance(value, expected_type):
            raise EvaluationProtocolError(f"run summary is missing or has invalid field: {key}")
    if summary["run_status"] != "COMPLETE":
        raise EvaluationProtocolError("run summary status is not COMPLETE")
    if not 0 <= summary["secondary_orb_diagnostic_conditions_meeting_same_metrics"] <= summary["secondary_orb_diagnostic_condition_count"]:
        raise EvaluationProtocolError("ORB diagnostic summary counts are inconsistent")
    return summary


def run_final_evaluation(
    protocol_path: str | Path,
    *,
    results_jsonl_path: str | Path,
    summary_json_path: str | Path,
    summary_markdown_path: str | Path,
    attempt_marker_path: str | Path,
) -> dict[str, Any]:
    """Run the frozen final manifest once and publish append-only evidence."""
    for path in (Path(protocol_path), Path(results_jsonl_path), Path(summary_json_path), Path(summary_markdown_path), Path(attempt_marker_path)):
        _assert_reports_path(path)
    protocol = load_protocol_manifest(protocol_path)
    targets = [Path(results_jsonl_path), Path(summary_json_path), Path(summary_markdown_path), Path(attempt_marker_path)]
    if any(path.exists() for path in targets):
        raise EvaluationProtocolError("final-run evidence target already exists; refusing to overwrite or rerun")
    marker = Path(attempt_marker_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as marker_stream:
        marker_stream.write(
            json.dumps({"protocol_sha256": protocol["protocol_sha256"], "run_started_utc": datetime.now(timezone.utc).isoformat()}, sort_keys=True)
        )
        marker_stream.flush()
        os.fsync(marker_stream.fileno())
    results_path = Path(results_jsonl_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    # Keep a flushed JSONL trace so interruption leaves an explicit partial run.
    with results_path.open("x", encoding="utf-8", newline="\n") as stream:
        header = {
            "record_type": "p2_5_run_header",
            "protocol_sha256": protocol["protocol_sha256"],
            "run_started_utc": datetime.now(timezone.utc).isoformat(),
            "software": protocol["software"],
        }
        stream.write(json.dumps(header, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        for case_row in protocol["cases"]:
            case, source, destination = materialize_case(case_row)
            case = replace(case, metadata={**case.metadata, "case_id": case_row["case_id"]})
            seed = int(case_row["seed"])
            usac_seed = seed * TRANSFORM_COUNT_PER_SEED + int(case_row["transform_slot"])
            for detector in ("sift", "orb"):
                result = evaluate_case(case, source, destination, detector=detector, usac_seed=usac_seed)
                result.update(
                    {
                        "record_type": "p2_5_case_result",
                        "condition": case_row["condition"],
                        "seed": seed,
                        "transform_slot": case_row["transform_slot"],
                        "transform_kind": case_row["transform_kind"],
                        "identity_motion_bin": case_row["identity_motion_bin"],
                        "source_image_sha256": case_row["source_image_sha256"],
                        "destination_image_sha256": case_row["destination_image_sha256"],
                    }
                )
                rows.append(result)
                stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    summaries = [
        _aggregate(rows, detector, condition)
        for detector in ("sift", "orb")
        for condition in CONDITIONS
    ]
    family_summaries = [
        _aggregate_family(rows, detector, condition, transform_kind)
        for detector in ("sift", "orb")
        for condition in CONDITIONS
        for transform_kind in SUPPORTED_TRANSFORMS
    ]
    motion_summaries = [
        _aggregate_motion(rows, detector, condition, motion_bin)
        for detector in ("sift", "orb")
        for condition in CONDITIONS
        for motion_bin in ("nontrivial_ge5px", "lower_than_5px")
    ]
    summary = {
        "schema": "ps09.m4.p2.5-results",
        "schema_version": 1,
        "protocol_sha256": protocol["protocol_sha256"],
        "attempted_pipeline_rows": len(rows),
        "results_jsonl_sha256": _sha256(results_path.read_bytes()),
        "p2_5_rows": summaries,
        "transform_family_rows": family_summaries,
        "identity_motion_rows": motion_summaries,
        "overall_primary_acceptance_pass": all(row["condition_pass"] is True for row in summaries if row["detector"] == "sift"),
        "secondary_orb_diagnostic_conditions_meeting_same_metrics": sum(
            row["diagnostic_metrics_observe_thresholds"] for row in summaries if row["detector"] == "orb"
        ),
        "secondary_orb_diagnostic_condition_count": sum(row["detector"] == "orb" for row in summaries),
        "run_status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds_changed": False,
        "cross_platform_parity_claimed": False,
    }
    with Path(summary_json_path).open("xb") as summary_stream:
        summary_stream.write(_canonical_json_bytes(summary) + b"\n")
        summary_stream.flush()
        os.fsync(summary_stream.fileno())
    markdown = [
        "# P2.5 Synthetic Registration Evaluation",
        "",
        f"Protocol SHA-256: `{protocol['protocol_sha256']}`",
        "",
        "The approved acceptance metrics are shown separately from proposed operational reliability gates. No case with a missing estimate was assigned zero error.",
        "",
        "| Detector | Condition | Attempts | Estimates | Reliable | Median RMS (px) | P95 RMS (px) | Approved failures | Approved failure rate | Operational failures | Better than identity every case | Gate role/result |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summaries:
        median = "n/a" if row["median_corner_rms_px_estimates"] is None else f"{row['median_corner_rms_px_estimates']:.6f}"
        p95 = "n/a" if row["p95_corner_rms_px_estimates"] is None else f"{row['p95_corner_rms_px_estimates']:.6f}"
        markdown.append(
            f"| {row['detector']} | {row['condition']} | {row['attempted_pairs']} | {row['estimated_pairs']} | {row['reliable_pairs']} | {median} | {p95} | {row['approved_failure_count_over_1px_or_missing']} | {row['approved_failure_rate_over_1px_or_missing']:.2%} | {row['operational_failures_unreliable_or_over_1px_or_missing']} | {row['all_cases_have_estimate_and_are_strictly_better_than_identity']} | {row['acceptance_role']}: {'PASS' if (row['condition_pass'] if row['acceptance_role'] == 'primary_gate' else row['diagnostic_metrics_observe_thresholds']) else 'FAIL'} |"
        )
    markdown.extend(
        [
            "",
            "## Transform-family summaries (descriptive; no separate gates)",
            "",
            "| Detector | Condition | Family | Attempts | Estimates | Reliable | Median RMS (px) | Failures |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in family_summaries:
        median = "n/a" if row["median_corner_rms_px_estimates"] is None else f"{row['median_corner_rms_px_estimates']:.6f}"
        markdown.append(
            f"| {row['detector']} | {row['condition']} | {row['transform_kind']} | {row['attempted_pairs']} | {row['estimated_pairs']} | {row['reliable_pairs']} | {median} | {row['operational_failures']} |"
        )
    markdown.extend(
        [
            "",
            "## Motion-stratified counts (descriptive; 5 px is a proposed reporting cutoff)",
            "",
            "| Detector | Condition | Identity-motion bin | Attempts | Estimates | Failures | Median RMS (px) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in motion_summaries:
        median = "n/a" if row["median_corner_rms_px_estimates"] is None else f"{row['median_corner_rms_px_estimates']:.6f}"
        markdown.append(
            f"| {row['detector']} | {row['condition']} | {row['identity_motion_bin']} | {row['attempted_pairs']} | {row['estimated_pairs']} | {row['operational_failures']} | {median} |"
        )
    markdown.extend(
        [
            "",
            _primary_result_line(summary),
            "",
            "Operational gates are provisional and do not redefine the approved P2 acceptance thresholds. Detector matches and reliability labels do not establish independent ground-truth accuracy; the corner metric is computed against the frozen synthetic forward homography.",
            "",
            f"Per-case machine-readable trace: `{Path(results_jsonl_path).name}`. Summary JSON: `{Path(summary_json_path).name}`.",
        ]
    )
    with Path(summary_markdown_path).open("x", encoding="utf-8", newline="\n") as markdown_stream:
        markdown_stream.write("\n".join(markdown) + "\n")
        markdown_stream.flush()
        os.fsync(markdown_stream.fileno())
    return summary


def _default_reports_dir() -> Path:
    return _PROJECT_ROOT / "reports" / "m4_standalone"


def _assert_reports_path(path: Path) -> None:
    reports_root = _default_reports_dir().resolve()
    resolved = path.resolve()
    if reports_root != resolved and reports_root not in resolved.parents:
        raise EvaluationProtocolError("P2.5 output must remain under reports/m4_standalone")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze", help="Generate input hashes and a one-time protocol manifest; no feature evaluation")
    freeze.add_argument("--path", type=Path, default=_default_reports_dir() / "P2_5_PROTOCOL.json")
    run = subparsers.add_parser("run-final", help="Run the frozen final set once")
    run.add_argument("--protocol", type=Path, default=_default_reports_dir() / "P2_5_PROTOCOL.json")
    run.add_argument("--results", type=Path, default=_default_reports_dir() / "P2_5_CASE_RESULTS.jsonl")
    run.add_argument("--summary-json", type=Path, default=_default_reports_dir() / "P2_5_SUMMARY.json")
    run.add_argument("--summary-md", type=Path, default=_default_reports_dir() / "P2_5_SUMMARY.md")
    run.add_argument("--attempt-marker", type=Path, default=_default_reports_dir() / "P2_5_FINAL_RUN_STARTED.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            _assert_reports_path(args.path)
            digest = write_protocol_manifest(args.path)
            print(f"PROTOCOL_FROZEN={args.path}; SHA256={digest}")
            return 0
        for output_path in (args.results, args.summary_json, args.summary_md, args.attempt_marker):
            _assert_reports_path(output_path)
        summary = run_final_evaluation(
            args.protocol,
            results_jsonl_path=args.results,
            summary_json_path=args.summary_json,
            summary_markdown_path=args.summary_md,
            attempt_marker_path=args.attempt_marker,
        )
        summary = _validate_run_summary(summary)
        print(
            f"RUN_STATUS={summary['run_status']}; PRIMARY_SIFT_ACCEPTANCE_PASS={summary['overall_primary_acceptance_pass']}; "
            f"ORB_DIAGNOSTIC_METRICS_PASS={summary['secondary_orb_diagnostic_conditions_meeting_same_metrics']}/"
            f"{summary['secondary_orb_diagnostic_condition_count']}"
        )
        return 0 if summary["overall_primary_acceptance_pass"] else 2
    except (EvaluationProtocolError, OSError, ValueError) as exc:
        print(f"P2_5_ERROR={type(exc).__name__}:{exc}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    raise SystemExit(main())
