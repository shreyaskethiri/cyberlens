"""Independent P3 GCP scorer. Never detects features or estimates a transform.

Offset o means C_o maps an annotation coordinate to an M4 integer-center
coordinate by +(o,o). Both 0 and .5 are hypotheses, never origin claims.
The estimated matrix is already in M4 raster coordinates. Reference/oracle
matrices in annotation coordinates require C_dst H C_src^-1 instead.
"""
from __future__ import annotations

import math
import numpy as np

from m4_standalone.geometry import Homography

OFFSETS = (0.0, 0.5)
BIN_NAMES = ("lt1", "1_to_lt5", "5_to_20", "gt20")


def conversion(offset: float) -> np.ndarray:
    if isinstance(offset, bool) or offset not in OFFSETS:
        raise ValueError("offset must be exactly 0.0 or 0.5")
    return np.array([[1., 0., offset], [0., 1., offset], [0., 0., 1.]])


def normalize(matrix: object) -> np.ndarray:
    """Scale/sign canonicalization using the first largest-magnitude element."""
    matrix = Homography(matrix, "current", "reference").matrix
    pivot = matrix.flat[int(np.argmax(np.abs(matrix)))]
    return matrix / pivot


def convert_transform(matrix: object, offset: float) -> np.ndarray:
    """Annotation-space current->reference matrix to M4 raster coordinates."""
    c = conversion(offset)
    return normalize(c @ normalize(matrix) @ np.linalg.inv(c))


def motion_bin(error: float) -> str:
    if not math.isfinite(error) or error < 0:
        raise ValueError("motion must be finite and nonnegative")
    return "lt1" if error < 1 else "1_to_lt5" if error < 5 else "5_to_20" if error <= 20 else "gt20"


def _points(points: object) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 4 or not np.isfinite(p).all():
        raise ValueError("GCPs require at least four finite paired (x,y) points")
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError("duplicate GCP coordinates")
    return p


def score_pair(matrix: object | None, current: object, reference: object,
               reliability: str) -> dict:
    """Score the same preserved raster estimate under both hypotheses.

    No corner-homography surrogate is used: PS-09 gates point-transfer RMSE.
    Missing/unsafe estimates have null metrics and explicit failure flags.
    """
    src, dst = _points(current), _points(reference)
    if src.shape != dst.shape:
        raise ValueError("GCP point arrays must align by label")
    if reliability not in ("RELIABLE", "UNRELIABLE", "NOT_RUN"):
        raise ValueError("invalid provisional reliability status")
    baseline = float(np.sqrt(np.mean(np.sum((src - dst)**2, axis=1))))
    output = {"identity_rmse_px": baseline, "motion_bin": motion_bin(baseline), "offsets": {}}
    for offset in OFFSETS:
        conversion(offset)
        row = {"offset_px": offset, "gcp_count": len(src), "median_px": None,
               "rmse_px": None, "max_px": None, "residuals_px": None,
               "accuracy_failure": True, "operational_failure": True,
               "strictly_better_than_identity": False, "reason": "MISSING_ESTIMATE"}
        if matrix is not None:
            try:
                transform = Homography(normalize(matrix), "current_m4", "reference_m4")
                residuals = np.linalg.norm(transform.map_points(src + offset) - (dst + offset), axis=1)
                rmse = float(np.sqrt(np.mean(residuals**2)))
                row.update(median_px=float(np.median(residuals)), rmse_px=rmse,
                           max_px=float(np.max(residuals)), residuals_px=residuals.tolist(),
                           accuracy_failure=bool(rmse > baseline or rmse > 2.0),
                           operational_failure=bool(rmse > baseline or rmse > 2.0 or reliability != "RELIABLE"),
                           strictly_better_than_identity=bool(rmse < baseline), reason=None)
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["reason"] = "INVALID_ESTIMATE:" + str(exc)
        output["offsets"][str(offset)] = row
    a, b = [output["offsets"][str(o)]["rmse_px"] for o in OFFSETS]
    output["pair_convention_uncertainty_px"] = abs(a-b) if a is not None and b is not None else None
    return output


def _stats(rows: list[dict], offset: float) -> dict:
    values = [r["metrics"]["offsets"][str(offset)]["rmse_px"] for r in rows]
    finite = [v for v in values if v is not None]
    # Infinity participates in order statistics for missing estimates; serialize
    # resulting nonfinite values as null, never as zero or dropped observations.
    all_values = sorted(math.inf if v is None else v for v in values)
    n = len(all_values)
    median = float(np.median(all_values)) if n else math.inf
    quantile = float(np.quantile(all_values, .95, method="higher")) if n else math.inf
    failures = sum(r["metrics"]["offsets"][str(offset)]["operational_failure"] for r in rows)
    accuracy_failures = sum(r["metrics"]["offsets"][str(offset)]["accuracy_failure"] for r in rows)
    identity = float(np.median([r["metrics"]["identity_rmse_px"] for r in rows])) if n else None
    return {"pair_count": n, "scored_estimates": len(finite), "missing_estimates": n-len(finite),
            "median_pair_rmse_px": median if math.isfinite(median) else None,
            "p95_pair_rmse_px": quantile if math.isfinite(quantile) else None,
            "maximum_pair_rmse_px": max(finite) if len(finite) == n and n else None,
            "finite_estimate_maximum_px": max(finite) if finite else None,
            "identity_median_rmse_px": identity,
            "operational_failure_count": failures, "accuracy_failure_count": accuracy_failures,
            "failure_rate": failures/n if n else None,
            "strict_median_improvement": bool(n and median < identity)}


def validate_score_row(row: dict) -> None:
    """Fail closed on inconsistent saved metrics before aggregating them.

    This validates record consistency, not authenticity of the GCPs or matrix.
    The caller must still verify evidence/manifest hashes and original inputs.
    The 1e-12 tolerance below concerns serialized-metric consistency only; it
    does not relax the exact acceptance comparisons (>2, >identity, <2%).
    """
    def number(value):
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and value >= 0)

    def same(value, expected):
        return number(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)

    try:
        if not isinstance(row, dict) or any(not isinstance(row[k], str) or not row[k] for k in ("pair_id", "case_id")):
            raise ValueError("inconsistent result identifiers")
        reliability = row["reliability"]
        if reliability not in ("RELIABLE", "UNRELIABLE", "NOT_RUN"):
            raise ValueError("inconsistent reliability status")
        metrics = row["metrics"]
        baseline = metrics["identity_rmse_px"]
        if not number(baseline) or metrics["motion_bin"] != motion_bin(baseline):
            raise ValueError("inconsistent identity baseline/motion bin")
        offsets = metrics["offsets"]
        if set(offsets) != {"0.0", "0.5"}:
            raise ValueError("inconsistent offset interpretations")
        counts = []
        rmses = []
        for offset in OFFSETS:
            metric = offsets[str(offset)]
            count = metric["gcp_count"]
            if isinstance(count, bool) or not isinstance(count, int) or not 4 <= count <= 100_000:
                raise ValueError("inconsistent GCP count")
            counts.append(count)
            if isinstance(metric["offset_px"], bool) or metric["offset_px"] != offset:
                raise ValueError("inconsistent offset value")
            rmse = metric["rmse_px"]
            rmses.append(rmse)
            if rmse is None:
                if any(metric[k] is not None for k in ("median_px", "max_px", "residuals_px")):
                    raise ValueError("inconsistent missing-estimate metrics")
                accuracy_failure, operational_failure, better = True, True, False
            else:
                residuals = metric["residuals_px"]
                if (not number(rmse) or not isinstance(residuals, list) or len(residuals) != count
                        or not all(number(v) for v in residuals)):
                    raise ValueError("inconsistent residual array/count")
                residual_array = np.asarray(residuals, dtype=np.float64)
                with np.errstate(over="ignore", invalid="ignore"):
                    computed_rmse = float(np.sqrt(np.mean(residual_array**2)))
                if not (same(rmse, computed_rmse)
                        and same(metric["median_px"], float(np.median(residual_array)))
                        and same(metric["max_px"], float(np.max(residual_array)))):
                    raise ValueError("inconsistent residual summary metrics")
                accuracy_failure = bool(rmse > baseline or rmse > 2.)
                operational_failure = bool(accuracy_failure or reliability != "RELIABLE")
                better = bool(rmse < baseline)
            for key, expected in (("accuracy_failure", accuracy_failure),
                                  ("operational_failure", operational_failure),
                                  ("strictly_better_than_identity", better)):
                if type(metric[key]) is not bool or metric[key] != expected:
                    raise ValueError("inconsistent " + key)
        if counts[0] != counts[1]:
            raise ValueError("inconsistent dual-offset point counts")
        expected_uncertainty = abs(rmses[0]-rmses[1]) if all(v is not None for v in rmses) else None
        actual = metrics["pair_convention_uncertainty_px"]
        if not (actual is None if expected_uncertainty is None else same(actual, expected_uncertainty)):
            raise ValueError("inconsistent convention uncertainty")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("inconsistent or malformed saved score record") from exc


def summarize(rows: list[dict], expected_ids: list[str], *, approved: bool = False) -> dict:
    if type(approved) is not bool:
        raise ValueError("approved must be an explicit boolean")
    if not isinstance(rows, list) or not isinstance(expected_ids, list):
        raise ValueError("rows and expected IDs must be lists")
    if any(not isinstance(value, str) or not value for value in expected_ids):
        raise ValueError("expected IDs must be nonempty strings")
    for row in rows:
        validate_score_row(row)
    ids = [r["pair_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)) or len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids):
        raise ValueError("duplicate, missing or unexpected pair results")
    aggregate = {str(o): _stats(rows, o) for o in OFFSETS}
    medians = [aggregate[str(o)]["median_pair_rmse_px"] for o in OFFSETS]
    uncertainty = abs(medians[0]-medians[1]) if all(v is not None for v in medians) else None
    limit = 2.0 * max(1.0, uncertainty) if uncertainty is not None else None
    case_ids = sorted({r["case_id"] for r in rows})
    by_case = {c: {str(o): _stats([r for r in rows if r["case_id"] == c], o) for o in OFFSETS} for c in case_ids}
    bins = {b: {str(o): _stats([r for r in rows if r["metrics"]["motion_bin"] == b], o)
                for o in OFFSETS} for b in BIN_NAMES}
    gates = {}
    for o in OFFSETS:
        key = str(o)
        gated = [v[key] for v in bins.values() if v[key]["pair_count"] >= 10]
        gates[key] = {
            "median_gate": limit is not None and aggregate[key]["median_pair_rmse_px"] <= limit,
            "failure_rate_gate": aggregate[key]["failure_rate"] < .02,
            "identity_bins_gate": bool(gated) and all(v["strict_median_improvement"] for v in gated),
            "gated_bin_count": len(gated),
        }
    passing = all(all(v[k] for k in ("median_gate", "failure_rate_gate", "identity_bins_gate")) for v in gates.values())
    return {"status": ("PASS" if passing else "NO-GO") if approved else "BLOCKED_PENDING_OWNER_POLICY",
            "aggregate": aggregate, "by_case": by_case, "motion_bins": bins, "gates": gates,
            "convention_uncertainty_px": uncertainty, "operational_margin_px": 1.0,
            "median_limit_px": limit, "reliability_scope": "PROVISIONAL_NOT_P4_VALIDATED",
            "uncertainty_disclosure": "72 pairs clustered in nine cases; descriptive results only; no population failure-rate bound or dataset-wide annotation model"}
