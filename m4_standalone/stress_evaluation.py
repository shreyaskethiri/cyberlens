"""Frozen, diagnostic-only M4 stress evaluation using synthetic image pairs.

STRESS SET v1 is separate from P2.5 acceptance. It uses only seeds 2001--2100,
never changes the final P2.5 ledger, and records source/destination hashes and
the exact forward ground-truth transform before detector evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.stats import beta

from m4_standalone.evaluation import (
    IMAGE_SHAPE_HW,
    _add_observation_noise,
    _array_sha256,
    _canonical_json_bytes,
    _case_families,
    _feature_rich_source,
    _float_hex_matrix,
    _identity_corner_error,
    _jpeg_roundtrip,
    evaluate_case,
)
from m4_standalone.features import FeatureConfig
from m4_standalone.geometry import Homography, projective_transform, translation
from m4_standalone.renderer import render_reference
from m4_standalone.synthetic import SyntheticCase, generate_synthetic_case

SCHEMA = "ps09.m4.stress-set"
SCHEMA_VERSION = 1
STRESS_SEEDS = tuple(range(2001, 2101))
STRESS_CONDITIONS = (
    "blur_sigma1",
    "blur_sigma2",
    "large_motion",
    "low_texture",
    "noise_sigma8",
    "noise_sigma15",
    "jpeg_q50",
    "overlap_70",
    "moving_foreground_15",
    "brightness_contrast",
)
DETECTORS = ("sift", "orb")
MOTION_BINS = (("0_to_lt5", 0.0, 5.0), ("5_to_lt15", 5.0, 15.0), ("15_to_lt30", 15.0, 30.0), ("30_or_more", 30.0, math.inf))
FAMILY_MAP = {
    "translation": {"translation"},
    "similarity": {"rotation", "scale"},
    "affine": {"affine"},
    "homography": {"projective"},
}
REPORTS_ROOT = Path(__file__).resolve().parents[1] / "reports" / "m4_standalone"
HASHED_SOURCE_FILES = (
    "docs/m4/M4_PLAN.md",
    "docs/m4/M4_THRESHOLDS.md",
    "docs/m4/P2_REGISTRATION_POLICY.md",
    "m4_standalone/geometry.py",
    "m4_standalone/features.py",
    "m4_standalone/matching.py",
    "m4_standalone/registration.py",
    "m4_standalone/registration_quality.py",
    "m4_standalone/renderer.py",
    "m4_standalone/synthetic.py",
    "m4_standalone/evaluation.py",
    "m4_standalone/stress_evaluation.py",
)


class StressProtocolError(ValueError):
    """Raised for invalid stress protocols or evidence outputs."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {name: _sha256((root / name).read_bytes()) for name in HASHED_SOURCE_FILES}


def _low_texture(seed: int) -> np.ndarray:
    height, width = IMAGE_SHAPE_HW
    image = np.full((height, width, 3), (92, 97, 101), dtype=np.uint8)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0x4C4F5754])))
    # Deliberately sparse, low-contrast synthetic structure; no external image.
    for _ in range(18):
        x = int(rng.integers(8, width - 16))
        y = int(rng.integers(8, height - 16))
        w = int(rng.integers(4, 18))
        h = int(rng.integers(4, 16))
        delta = int(rng.choice([-18, -12, 12, 18]))
        color = tuple(int(np.clip(95 + delta + channel * 2, 0, 255)) for channel in range(3))
        cv2.rectangle(image, (x, y), (min(width - 2, x + w), min(height - 2, y + h)), color, 1)
    return image


def _true_displacement(transform: Homography) -> float:
    height, width = IMAGE_SHAPE_HW
    corners = np.asarray([[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]])
    mapped = transform.map_points(corners)
    return float(np.sqrt(np.mean(np.sum((mapped - corners) ** 2, axis=1))))


def _condition_images(source: np.ndarray, destination: np.ndarray, condition: str, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    params: dict[str, Any]
    if condition in {"blur_sigma1", "blur_sigma2"}:
        sigma = 1.0 if condition == "blur_sigma1" else 2.0
        radius = int(math.ceil(3.0 * sigma))
        kernel = radius * 2 + 1
        source = cv2.GaussianBlur(source, (kernel, kernel), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
        destination = cv2.GaussianBlur(destination, (kernel, kernel), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
        params = {"gaussian_sigma_px": sigma, "kernel_size": [kernel, kernel], "border": "BORDER_REFLECT_101"}
    elif condition in {"noise_sigma8", "noise_sigma15"}:
        sigma = 8.0 if condition == "noise_sigma8" else 15.0
        source = _add_observation_noise(source, seed + 0x2000, 0, sigma)
        destination = _add_observation_noise(destination, seed + 0x2000, 1, sigma)
        params = {"gaussian_noise_sigma": sigma, "rng": "PCG64/SeedSequence; independent source/destination streams", "rounding": "nearest-even via numpy.rint", "clip": [0, 255]}
    elif condition in {"jpeg_q50"}:
        source = _jpeg_roundtrip(source, 50)
        destination = _jpeg_roundtrip(destination, 50)
        params = {"quality": 50, "independent_rgb_to_bgr_opencv_roundtrip": True}
    elif condition == "brightness_contrast":
        source = np.clip(np.rint(source.astype(np.float64) * 0.80 + 22.0), 0, 255).astype(np.uint8)
        destination = np.clip(np.rint(destination.astype(np.float64) * 1.15 - 12.0), 0, 255).astype(np.uint8)
        params = {"source_alpha_beta": [0.80, 22.0], "destination_alpha_beta": [1.15, -12.0], "rounding": "numpy.rint", "clip": [0, 255]}
    else:
        params = {}
    return np.ascontiguousarray(source), np.ascontiguousarray(destination), params


def _make_stress_case(seed: int, transform_kind: str, condition: str, slot: int) -> tuple[SyntheticCase, dict[str, Any]]:
    if condition not in STRESS_CONDITIONS:
        raise StressProtocolError(f"unknown stress condition: {condition}")
    base = generate_synthetic_case(seed=seed, transform_kind=transform_kind, image_shape=IMAGE_SHAPE_HW, color_mode="rgb")
    if condition == "low_texture":
        source_base = _low_texture(seed)
    else:
        source_base = _feature_rich_source(base.source_image, seed + 0x5000)

    matrix = np.asarray(base.ground_truth.matrix, dtype=np.float64)
    params: dict[str, Any] = {"base_transform_kind": transform_kind}
    if condition == "large_motion":
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, slot, 0x4D4F544E])))
        tx, ty = float(rng.choice([-1.0, 1.0]) * rng.uniform(42.0, 72.0)), float(rng.uniform(-24.0, 24.0))
        offset = np.asarray([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])
        matrix = offset @ matrix
        params.update({"additional_destination_translation_xy": [tx.hex(), ty.hex()], "motion_policy": "seeded 42..72 px horizontal plus -24..24 px vertical"})
    elif condition == "overlap_70":
        tx = float(IMAGE_SHAPE_HW[1] * 0.30)
        matrix = np.asarray([[1.0, 0.0, tx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        params.update({"forced_transform": "translation", "tx_px": tx, "expected_geometric_overlap_fraction": 0.70})

    transform = projective_transform(matrix, source_space="source", destination_space="destination")
    rendered = render_reference(source_base, transform, IMAGE_SHAPE_HW, fill_value=0)
    source = source_base.copy()
    destination = rendered.image.copy()
    if condition == "moving_foreground_15":
        height, width = IMAGE_SHAPE_HW
        patch_w = int(round(width * 0.40))
        patch_h = int(round(height * 0.375))
        source_xy = (int(width * 0.12), int(height * 0.18))
        dest_xy = (int(width * 0.52), int(height * 0.52))
        color = (244, 28, 210)
        cv2.rectangle(source, source_xy, (source_xy[0] + patch_w, source_xy[1] + patch_h), color, -1)
        cv2.rectangle(destination, dest_xy, (dest_xy[0] + patch_w, dest_xy[1] + patch_h), color, -1)
        params.update({"patch_fraction_approx": round(patch_w * patch_h / (width * height), 6), "patch_size_wh": [patch_w, patch_h], "source_xy": list(source_xy), "destination_xy": list(dest_xy), "patch_color_rgb": list(color), "semantics": "independently moving foreground occluder; background transform unchanged"})
    source, destination, photometric = _condition_images(source, destination, condition, seed)
    params.update(photometric)
    case_id = f"stress_v1__{condition}__{transform_kind}__seed{seed}__slot{slot}"
    case = SyntheticCase(
        source_image=source,
        destination_image=destination,
        valid_mask=rendered.valid_mask,
        ground_truth=transform,
        metadata={"seed": seed, "case_id": case_id, "transform_kind": "translation" if condition == "overlap_70" else transform_kind, "stress_condition": condition},
        replay_record=base.replay_record,
    )
    return case, params


def build_stress_protocol(*, seeds: Iterable[int] = STRESS_SEEDS) -> dict[str, Any]:
    seed_values = tuple(int(seed) for seed in seeds)
    if seed_values != STRESS_SEEDS:
        raise StressProtocolError("STRESS SET v1 is frozen to seeds 2001--2100")
    cases = []
    for seed_index, seed in enumerate(seed_values):
        for slot, transform_kind in enumerate(_case_families(seed_index)):
            for condition in STRESS_CONDITIONS:
                case, condition_parameters = _make_stress_case(seed, transform_kind, condition, slot)
                matrix_hex = _float_hex_matrix(case.ground_truth.matrix)
                displacement = _true_displacement(case.ground_truth)
                height, width = IMAGE_SHAPE_HW
                nominal_overlap = float(case.valid_mask.mean())
                cases.append({
                    "case_id": case.metadata["case_id"],
                    "condition": condition,
                    "seed": seed,
                    "transform_slot": slot,
                    "transform_kind": case.metadata["transform_kind"],
                    "transform_family": "similarity" if case.metadata["transform_kind"] in {"rotation", "scale"} else {"projective": "homography"}.get(case.metadata["transform_kind"], case.metadata["transform_kind"]),
                    "source_space": "source",
                    "destination_space": "destination",
                    "transform_direction": "forward_source_to_destination",
                    "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
                    "image_size_hw": [height, width],
                    "source_image_sha256": _array_sha256(case.source_image),
                    "destination_image_sha256": _array_sha256(case.destination_image),
                    "ground_truth_matrix_float64_hex": matrix_hex,
                    "ground_truth_sha256": _sha256(_canonical_json_bytes(matrix_hex)),
                    "identity_baseline_corner_rms_px": _identity_corner_error(case),
                    "true_corner_displacement_rms_px": displacement,
                    "motion_bin": _motion_bin(displacement),
                    "valid_pixel_fraction": nominal_overlap,
                    "condition_parameters": condition_parameters,
                })
    protocol = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "label": "STRESS SET v1 — DIAGNOSTIC ONLY — NOT AN ACCEPTANCE RESULT",
        "purpose": "diagnostic_only",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_policy": {"seeds": list(seed_values), "disjoint_from_p2_5_final_seeds": True, "tuning_prohibited": True},
        "conditions": list(STRESS_CONDITIONS),
        "case_plan": {"pairs_per_condition": 200, "detector_rows_per_condition": 400, "total_pairs": len(cases), "total_detector_rows": len(cases) * len(DETECTORS), "transform_slots_per_seed": 2, "family_assignment": "same frozen cyclic family assignment as P2.5; overlap_70 is forced translation"},
        "motion_bins": [{"label": label, "minimum_px_inclusive": lo, "maximum_px_exclusive": hi if math.isfinite(hi) else None} for label, lo, hi in MOTION_BINS],
        "metrics": {"four_corner_rms": "RMS over source image pixel-center corners, estimated forward homography versus exact ground truth", "failure": "missing estimate OR UNRELIABLE OR error > 1 px (diagnostic operational definition, not an acceptance gate)", "percentile": "numpy quantile method=linear", "missing_error": "reported as missing and counted as failure; never assigned zero", "confidence_interval": "95% percentile cluster bootstrap over seed, 10,000 resamples; deterministic PCG64 seed 20261124", "failure_bound": "one-sided 95% Clopper-Pearson upper bound on seed clusters with any operational failure; descriptive, not proof of zero risk"},
        "pipeline_configuration": {
            "detectors": {"sift": FeatureConfig(detector="sift", max_features=1500).__dict__, "orb": FeatureConfig(detector="orb", max_features=1500).__dict__},
            "matcher": {"ratio_threshold": 0.8, "mutual_nearest": True, "minimum_matches": 1},
            "estimator": {"method": "USAC", "reprojection_threshold_px": 3.0, "confidence": 0.995, "max_iterations": 2000, "seed": "seed*2 + transform_slot"},
            "reliability": {"minimum_inliers": 8, "minimum_inlier_ratio": 0.25, "minimum_spatial_coverage": 0.01, "maximum_inlier_rmse_px": 3.0, "maximum_homography_condition": 1e12, "classification": "provisional algorithmic reliability; not P4 validated"},
        },
        "texture_provenance": {"type": "procedural synthetic only", "photographic_assets": "none", "external_files": "none", "license": "not applicable to generated test patterns; no external assets incorporated", "limitation": "photographic-domain coverage NOT TESTED"},
        "software": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__, "opencv_threads_observed": int(cv2.getNumThreads()), "platform": platform.platform()},
        "source_file_sha256": _source_hashes(),
        "cases": cases,
    }
    protocol["protocol_sha256"] = _sha256(_canonical_json_bytes(protocol))
    return protocol


def _motion_bin(value: float) -> str:
    for label, low, high in MOTION_BINS:
        if low <= value < high:
            return label
    raise StressProtocolError("motion displacement could not be assigned to a frozen bin")


def write_stress_protocol(path: str | Path) -> str:
    target = Path(path)
    if target.exists():
        raise StressProtocolError(f"refusing to overwrite stress protocol: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_json_bytes(build_stress_protocol()) + b"\n"
    with target.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return _sha256(payload)


def load_stress_protocol(path: str | Path, *, verify_sources: bool = True) -> dict[str, Any]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StressProtocolError(f"cannot read stress protocol: {exc}") from exc
    if not isinstance(protocol, dict) or protocol.get("schema") != SCHEMA or protocol.get("schema_version") != SCHEMA_VERSION:
        raise StressProtocolError("unsupported stress protocol")
    digest = protocol.get("protocol_sha256")
    unsigned = dict(protocol)
    unsigned.pop("protocol_sha256", None)
    if digest != _sha256(_canonical_json_bytes(unsigned)):
        raise StressProtocolError("stress protocol digest mismatch")
    if protocol.get("label") != "STRESS SET v1 — DIAGNOSTIC ONLY — NOT AN ACCEPTANCE RESULT":
        raise StressProtocolError("stress protocol diagnostic-only label missing")
    if protocol.get("seed_policy", {}).get("seeds") != list(STRESS_SEEDS):
        raise StressProtocolError("stress protocol seed set must be exactly 2001--2100")
    if protocol.get("conditions") != list(STRESS_CONDITIONS) or len(protocol.get("cases", [])) != 2000:
        raise StressProtocolError("stress protocol case matrix is incomplete")
    if verify_sources and protocol.get("source_file_sha256") != _source_hashes():
        raise StressProtocolError("M4 stress/evaluation source differs from frozen stress protocol")
    runtime = protocol.get("software", {})
    current = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__, "opencv_threads_observed": int(cv2.getNumThreads()), "platform": platform.platform()}
    if runtime != current:
        raise StressProtocolError("runtime differs from frozen stress protocol")
    return protocol


def _materialize_stress_case(row: dict[str, Any]) -> SyntheticCase:
    case, _ = _make_stress_case(int(row["seed"]), str(row["transform_kind"]), str(row["condition"]), int(row["transform_slot"]))
    expected = [[float.fromhex(value) for value in matrix_row] for matrix_row in row["ground_truth_matrix_float64_hex"]]
    if not np.array_equal(case.ground_truth.matrix, np.asarray(expected, dtype=np.float64)):
        raise StressProtocolError(f"ground-truth matrix differs for {row['case_id']}")
    if _array_sha256(case.source_image) != row["source_image_sha256"] or _array_sha256(case.destination_image) != row["destination_image_sha256"]:
        raise StressProtocolError(f"frozen stress image hash differs for {row['case_id']}")
    return case


def _cluster_bootstrap_ci(rows: list[dict[str, Any]], rng: np.random.Generator, iterations: int = 10000) -> list[float] | None:
    by_seed: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get("corner_rms_px")
        if value is not None:
            by_seed[int(row["seed"])].append(float(value))
    seeds = sorted(by_seed)
    if not seeds:
        return None
    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        drawn = rng.choice(seeds, size=len(seeds), replace=True)
        values = [value for seed in drawn for value in by_seed[int(seed)]]
        samples[index] = float(np.median(values))
    return [float(x) for x in np.quantile(samples, [0.025, 0.975], method="linear")]


def _cluster_upper_bound(rows: list[dict[str, Any]]) -> tuple[int, int, float | None]:
    clusters: dict[int, bool] = defaultdict(bool)
    for row in rows:
        clusters[int(row["seed"])] = clusters[int(row["seed"])] or bool(row["operational_failure"])
    n = len(clusters)
    k = sum(clusters.values())
    upper = float(beta.ppf(0.95, k + 1, n - k)) if n and k < n else (1.0 if n else None)
    return k, n, upper


def _summarize(rows: list[dict[str, Any]], *, bootstrap_seed: int) -> dict[str, Any]:
    values = np.asarray([row["corner_rms_px"] for row in rows if row.get("corner_rms_px") is not None], dtype=np.float64)
    cluster_failures, clusters, upper = _cluster_upper_bound(rows)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([bootstrap_seed, len(rows), clusters])))
    return {
        "attempted_pairs": len(rows),
        "successful_estimates": sum(row.get("estimate_status") == "ESTIMATED" and row.get("corner_rms_px") is not None for row in rows),
        "failed_estimates": sum(row.get("estimate_status") != "ESTIMATED" or row.get("corner_rms_px") is None for row in rows),
        "reliable": sum(row.get("reliability_status") == "RELIABLE" for row in rows),
        "unreliable": sum(row.get("reliability_status") == "UNRELIABLE" for row in rows),
        "median_corner_rms_px": float(np.median(values)) if len(values) else None,
        "p95_corner_rms_px_linear": float(np.quantile(values, 0.95, method="linear")) if len(values) else None,
        "maximum_corner_rms_px": float(np.max(values)) if len(values) else None,
        "median_cluster_bootstrap_ci95": _cluster_bootstrap_ci(rows, rng),
        "operational_failure_count": sum(bool(row["operational_failure"]) for row in rows),
        "operational_failure_rate_observed": sum(bool(row["operational_failure"]) for row in rows) / len(rows) if rows else None,
        "failure_seed_clusters": cluster_failures,
        "seed_cluster_count": clusters,
        "one_sided_95pct_clopper_pearson_upper_on_seed_cluster_failure": upper,
        "better_than_identity_count": sum(bool(row.get("strictly_better_than_identity")) for row in rows if row.get("corner_rms_px") is not None),
        "not_better_than_identity_count": sum(not bool(row.get("strictly_better_than_identity")) for row in rows if row.get("corner_rms_px") is not None),
    }


def _group_summaries(rows: list[dict[str, Any]], group_field: str, groups: Iterable[str], bootstrap_seed: int) -> list[dict[str, Any]]:
    output = []
    for detector in DETECTORS:
        for condition in STRESS_CONDITIONS:
            for group in groups:
                chosen = [row for row in rows if row["detector"] == detector and row["condition"] == condition and row[group_field] == group]
                output.append({"detector": detector, "condition": condition, group_field: group, **_summarize(chosen, bootstrap_seed=bootstrap_seed)})
    return output


def run_stress_evaluation(protocol_path: str | Path, *, results_path: str | Path, summary_path: str | Path, report_path: str | Path, attempt_marker_path: str | Path) -> dict[str, Any]:
    paths = [Path(results_path), Path(summary_path), Path(report_path), Path(attempt_marker_path)]
    if any(path.exists() for path in paths):
        raise StressProtocolError("stress outputs already exist; refusing overwrite or rerun")
    protocol = load_stress_protocol(protocol_path)
    marker = Path(attempt_marker_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"protocol_sha256": protocol["protocol_sha256"], "started_utc": datetime.now(timezone.utc).isoformat()}, sort_keys=True) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    results = Path(results_path)
    rows: list[dict[str, Any]] = []
    with results.open("x", encoding="utf-8", newline="\n") as stream:
        header = {"record_type": "stress_v1_header", "protocol_sha256": protocol["protocol_sha256"], "label": protocol["label"], "software": protocol["software"]}
        stream.write(json.dumps(header, sort_keys=True) + "\n")
        for case_row in protocol["cases"]:
            case = _materialize_stress_case(case_row)
            for detector in DETECTORS:
                result = evaluate_case(case, case.source_image, case.destination_image, detector=detector, usac_seed=int(case_row["seed"]) * 2 + int(case_row["transform_slot"]))
                compact = {key: result.get(key) for key in ("estimate_status", "estimation_failure_code", "reliability_status", "reliability_failure_codes", "corner_rms_px", "identity_baseline_corner_rms_px", "strictly_better_than_identity", "operational_failure", "feature_counts", "matches", "inliers", "residual_rmse_px", "estimated_homography_matrix_float64_hex")}
                compact.update({key: case_row[key] for key in ("case_id", "condition", "seed", "transform_slot", "transform_kind", "transform_family", "motion_bin", "true_corner_displacement_rms_px", "source_image_sha256", "destination_image_sha256", "ground_truth_sha256")})
                compact["detector"] = detector
                compact["record_type"] = "stress_v1_case_result"
                rows.append(compact)
                stream.write(json.dumps(compact, sort_keys=True, allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
    bootstrap_seed = 20261124
    overall = []
    for detector in DETECTORS:
        for condition in STRESS_CONDITIONS:
            selected = [row for row in rows if row["detector"] == detector and row["condition"] == condition]
            overall.append({"detector": detector, "condition": condition, **_summarize(selected, bootstrap_seed=bootstrap_seed)})
    motion = _group_summaries(rows, "motion_bin", [item[0] for item in MOTION_BINS], bootstrap_seed)
    family = _group_summaries(rows, "transform_family", FAMILY_MAP.keys(), bootstrap_seed)
    summary = {"schema": "ps09.m4.stress-results", "schema_version": 1, "label": protocol["label"], "protocol_sha256": protocol["protocol_sha256"], "results_sha256": _sha256(results.read_bytes()), "case_rows": len(protocol["cases"]), "detector_rows": len(rows), "bootstrap_seed": bootstrap_seed, "bootstrap_iterations": 10000, "overall": overall, "motion_bin_rows": motion, "transform_family_rows": family, "photographic_coverage": "NOT TESTED; no licensed photographic textures were locally available or used", "cross_platform_parity_claimed": False}
    with Path(summary_path).open("xb") as stream:
        stream.write(_canonical_json_bytes(summary) + b"\n"); stream.flush(); os.fsync(stream.fileno())
    markdown = ["# STRESS SET v1 — DIAGNOSTIC ONLY — NOT AN ACCEPTANCE RESULT", "", f"Protocol SHA-256: `{protocol['protocol_sha256']}`", f"Results SHA-256: `{summary['results_sha256']}`", "", "No thresholds were changed or applied as official gates. Reliability is provisional algorithmic reliability, not P4 validation.", "", "## Per-condition results", "", "| Detector | Condition | Attempts | Estimates | Failed estimates | Reliable / unreliable | Median px (95% cluster CI) | P95 px | Max px | Operational failures | Failure seed clusters / n | One-sided 95% cluster upper bound | Better than identity |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in overall:
        ci = row["median_cluster_bootstrap_ci95"]
        med = "n/a" if row["median_corner_rms_px"] is None else f"{row['median_corner_rms_px']:.5f} [{ci[0]:.5f}, {ci[1]:.5f}]"
        p95 = "n/a" if row["p95_corner_rms_px_linear"] is None else f"{row['p95_corner_rms_px_linear']:.5f}"
        maximum = "n/a" if row["maximum_corner_rms_px"] is None else f"{row['maximum_corner_rms_px']:.5f}"
        upper = "n/a" if row["one_sided_95pct_clopper_pearson_upper_on_seed_cluster_failure"] is None else f"{row['one_sided_95pct_clopper_pearson_upper_on_seed_cluster_failure']:.4%}"
        markdown.append(f"| {row['detector']} | {row['condition']} | {row['attempted_pairs']} | {row['successful_estimates']} | {row['failed_estimates']} | {row['reliable']} / {row['unreliable']} | {med} | {p95} | {maximum} | {row['operational_failure_count']} ({row['operational_failure_rate_observed']:.2%}) | {row['failure_seed_clusters']} / {row['seed_cluster_count']} | {upper} | {row['better_than_identity_count']} |")
    markdown += ["", "## Group tables", "", "Full motion-bin and transform-family summaries, including all counts, confidence intervals, failures and identity comparisons, are in the machine-readable summary JSON.", "", "## Interpretation and limitations", "", "All results use synthetic images built from procedural textures. Photographic-domain coverage is NOT TESTED. Cases share a source-image generation process and two pairs per seed; seed-cluster bootstrap addresses within-seed pairing but does not make this an independent real-world sample. A zero observed failure count is not proof of zero underlying risk. RELIABLE/UNRELIABLE are provisional algorithmic labels and require P4 calibration. This stress set does not replace P4, P3 Songdo, or real-CCTV validation. No parameters were tuned on the stress results. The set is diagnostic only and is not an acceptance result.", ""]
    with Path(report_path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(markdown)); stream.flush(); os.fsync(stream.fileno())
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--protocol", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_PROTOCOL.json")
    run = sub.add_parser("run")
    run.add_argument("--protocol", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_PROTOCOL.json")
    run.add_argument("--results", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_RESULTS.jsonl")
    run.add_argument("--summary", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_SUMMARY.json")
    run.add_argument("--report", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_REPORT.md")
    run.add_argument("--attempt-marker", type=Path, default=REPORTS_ROOT / "STRESS_SET_v1_STARTED.json")
    args = parser.parse_args(argv)
    try:
        for target in ((args.protocol,) if args.command == "freeze" else (args.protocol, args.results, args.summary, args.report, args.attempt_marker)):
            resolved = target.resolve()
            if REPORTS_ROOT.resolve() != resolved and REPORTS_ROOT.resolve() not in resolved.parents:
                raise StressProtocolError("STRESS SET artifacts must remain under reports/m4_standalone")
        if args.command == "freeze":
            digest = write_stress_protocol(args.protocol)
            print(f"STRESS_PROTOCOL_FROZEN={args.protocol}; SHA256={digest}")
            return 0
        summary = run_stress_evaluation(args.protocol, results_path=args.results, summary_path=args.summary, report_path=args.report, attempt_marker_path=args.attempt_marker)
        print(f"STRESS_STATUS=COMPLETE; CASE_ROWS={summary['case_rows']}; DETECTOR_ROWS={summary['detector_rows']}; RESULTS_SHA256={summary['results_sha256']}")
        return 0
    except (StressProtocolError, OSError, ValueError) as exc:
        print(f"STRESS_ERROR={type(exc).__name__}:{exc}", file=sys.stderr)
        return 64


if __name__ == "__main__":
    raise SystemExit(main())
