"""New procedural P4 sources and independent geometric/confusion statistics.

Ground truth is never an input to the reliability classifier. The layer cases
declare the background plane as the target, not a global planar scene model.
"""
from __future__ import annotations

import hashlib
import json
import math

import cv2
import numpy as np
from scipy.stats import beta

from m4_standalone.geometry import Homography
from m4_standalone.renderer import render_reference

CONDITIONS = ("clean", "near_identity", "noise", "jpeg", "blur", "illumination",
              "partial_overlap", "repeated", "moving_foreground", "low_texture", "extreme_motion", "parallax")
SPLITS = {"development": tuple(range(1, 11)), "calibration": tuple(range(11, 31)),
          "final": tuple(range(1001, 1101)), "stress": tuple(range(3001, 3011))}
SHAPE = (128, 160)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def image_sha(image: np.ndarray) -> str:
    return sha(canonical({"shape": list(image.shape), "dtype": image.dtype.str})+b"\0"+image.tobytes())


def truth_matrix(seed: int, condition: str) -> np.ndarray:
    h = np.array([[1., .002, 4.], [-.001, 1., 2.], [1e-5, -1e-5, 1.]])
    if condition == "near_identity":
        h = np.array([[1., 0., .02], [0., 1., -.015], [0., 0., 1.]])
    elif condition == "repeated":
        h = np.array([[1., 0., 4.], [0., 1., 2.], [0., 0., 1.]])
    elif condition == "partial_overlap":
        h = np.array([[1., 0., 74.], [0., 1., 0.], [0., 0., 1.]])
    elif condition == "extreme_motion":
        angle = math.radians(25.)
        a = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        center = np.array([79.5, 63.5])
        h[:2, :2] = a; h[:2, 2] = center-a@center+[10., 5.]; h[2] = [0., 0., 1.]
    return h


def generate_case(seed: int, condition: str, *, stress: bool = False,
                  namespace: int = 0x50340001) -> dict:
    if (condition not in CONDITIONS or isinstance(seed, bool) or not isinstance(seed, int)
            or type(namespace) is not int or not 0 <= namespace < 2**32):
        raise ValueError("unsupported P4 seed/condition")
    rng = np.random.default_rng(np.random.SeedSequence([namespace, seed, CONDITIONS.index(condition)]))
    source = cv2.GaussianBlur(rng.integers(25, 230, SHAPE, dtype=np.uint8), (0, 0), .7)
    for _ in range(55):
        x, y = rng.integers([3, 3], [150, 118]); w, h = rng.integers(2, 10, 2)
        cv2.rectangle(source, (int(x), int(y)), (int(x+w), int(y+h)), int(rng.integers(5, 250)), 1)
    if condition == "repeated":
        tile = rng.integers(0, 256, (16, 16), dtype=np.uint8)
        source = np.tile(tile, (8, 10))
    if condition == "low_texture":
        # Nearly flat but seed-specific: identical constant images across
        # partitions would violate the source-image isolation requirement.
        source = rng.integers(127, 130, SHAPE, dtype=np.uint8)
    truth = truth_matrix(seed, condition)
    destination = render_reference(source, Homography(truth, "source", "destination"), SHAPE).image.copy()
    if condition in ("moving_foreground", "parallax"):
        other = truth.copy(); other[0, 2] += 15. if condition == "moving_foreground" else -10.
        layer = render_reference(source, Homography(other, "source", "destination"), SHAPE).image
        destination[20:108, 25:135] = layer[20:108, 25:135]
    if condition == "noise":
        sigma = 35. if stress else 12.
        source = np.clip(np.rint(source.astype(float)+rng.normal(0, sigma, SHAPE)), 0, 255).astype(np.uint8)
        destination = np.clip(np.rint(destination.astype(float)+rng.normal(0, sigma, SHAPE)), 0, 255).astype(np.uint8)
    elif condition == "jpeg":
        def jpeg(image):
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 5 if stress else 20])
            if not ok: raise ValueError("synthetic JPEG encoding failed")
            decoded = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if decoded is None: raise ValueError("synthetic JPEG decoding failed")
            return decoded
        source, destination = jpeg(source), jpeg(destination)
    elif condition == "blur":
        destination = cv2.GaussianBlur(destination, (0, 0), 4. if stress else 2.5)
    elif condition == "illumination":
        destination = np.clip(.6*destination.astype(float)+40., 0, 255).astype(np.uint8)
    return {"seed": seed, "condition": condition, "source": source, "destination": destination,
            "truth": truth, "source_sha256": image_sha(source), "destination_sha256": image_sha(destination)}


def case_plan(split: str) -> list[dict]:
    if split not in SPLITS: raise ValueError("unsupported split")
    result = []
    for seed in SPLITS[split]:
        for condition in CONDITIONS:
            case = generate_case(seed, condition, stress=split == "stress")
            for mode in ("actual_sift", "controlled_wrong"):
                result.append({"case_id": f"{split}/{seed}/{condition}/{mode}", "split": split,
                    "seed": seed, "condition": condition, "mode": mode,
                    "source_sha256": case["source_sha256"], "destination_sha256": case["destination_sha256"],
                    "truth": case["truth"].tolist(), "size_hw": list(SHAPE), "texture": "procedural_only",
                    "truth_scope": "background_plane" if condition in ("parallax", "moving_foreground") else "single_plane"})
    return result


def corner_error(estimate: object | None, truth: object, shape: tuple[int, int]) -> float | None:
    if estimate is None: return None
    h, w = shape
    corners = np.array([[0., 0.], [w-1., 0.], [w-1., h-1.], [0., h-1.]])
    # Independent scalar dehomogenization, not the estimator's residual helper.
    def project(matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all(): raise ValueError("invalid metric matrix")
        scale = float(np.max(np.abs(matrix)))
        if scale == 0: raise ValueError("singular metric matrix")
        matrix = matrix/scale
        singular = np.linalg.svd(matrix, compute_uv=False)
        if singular[-1] <= 32*np.finfo(float).eps*singular[0]: raise ValueError("singular metric matrix")
        x, y = corners.T
        d = matrix[2, 0]*x+matrix[2, 1]*y+matrix[2, 2]
        tolerance = 64*np.finfo(float).eps*(abs(matrix[2,0])*x+abs(matrix[2,1])*y+abs(matrix[2,2]))
        if np.any(np.abs(d) <= tolerance): raise ValueError("metric horizon")
        return np.column_stack(((matrix[0, 0]*x+matrix[0, 1]*y+matrix[0, 2])/d,
                                (matrix[1, 0]*x+matrix[1, 1]*y+matrix[1, 2])/d))
    error = float(np.sqrt(np.mean(np.sum((project(estimate)-project(truth))**2, axis=1))))
    if not math.isfinite(error): raise ValueError("nonfinite metric")
    return error


def confusion(rows: list[dict]) -> dict:
    if not rows or len({r["case_id"] for r in rows}) != len(rows): raise ValueError("empty/duplicate reliability rows")
    counts = {"TR": 0, "FR": 0, "FU": 0, "TU": 0}
    for r in rows:
        error = r["error_px"]
        if error is not None and (isinstance(error, bool) or not isinstance(error, (float, int)) or not math.isfinite(error) or error < 0):
            raise ValueError("invalid ground truth error")
        if r["decision"] not in ("RELIABLE", "UNRELIABLE"): raise ValueError("invalid decision")
        correct = error is not None and error <= 1.
        if r["decision"] == "RELIABLE" and error is None: raise ValueError("missing estimate cannot be reliable")
        counts[("T" if correct else "F")+"R" if r["decision"] == "RELIABLE" else ("F" if correct else "T")+"U"] += 1
    accepted = counts["TR"]+counts["FR"]; correct = counts["TR"]+counts["FU"]; incorrect = counts["FR"]+counts["TU"]
    rate = counts["FR"]/accepted if accepted else None
    upper = float(beta.ppf(.95, counts["FR"]+1, accepted-counts["FR"])) if accepted and counts["FR"] < accepted else (1. if accepted else None)
    return {**counts, "N": len(rows), "accepted": accepted, "correct": correct, "incorrect_or_missing": incorrect,
            "missing": sum(r["error_px"] is None for r in rows), "false_reliable_rate": rate,
            "false_reliable_per_all": counts["FR"]/len(rows), "false_positive_rate": counts["FR"]/incorrect if incorrect else None,
            "false_rejection_rate": counts["FU"]/correct if correct else None,
            "precision": counts["TR"]/accepted if accepted else None, "recall": counts["TR"]/correct if correct else None,
            "coverage": accepted/len(rows), "one_sided_95_iid_upper": upper,
            "empirical_gate": bool(accepted and rate < .01)}


def cluster_interval(rows: list[dict], *, draws: int = 1000) -> dict:
    groups = {s: [r for r in rows if r["seed"] == s] for s in sorted({r["seed"] for r in rows})}
    keys = list(groups); rng = np.random.default_rng(0x5034B007)
    rates = []; empty = 0
    for _ in range(draws):
        sampled = [r for k in rng.choice(keys, len(keys), replace=True) for r in groups[k]]
        accepted = sum(r["decision"] == "RELIABLE" for r in sampled)
        bad = sum(r["decision"] == "RELIABLE" and (r["error_px"] is None or r["error_px"] > 1.) for r in sampled)
        if not accepted: empty += 1
        rates.append(bad/accepted if accepted else 1.)
    return {"clusters": len(keys), "draws": draws, "empty_accepted_draws_conservatively_one": empty,
            "percentile_95": [float(np.quantile(rates, .025)), float(np.quantile(rates, .975))],
            "scope": "source-seed clusters in constructed procedural corpus, not a real-world population guarantee"}
