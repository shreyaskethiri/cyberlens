"""Frozen P3 registration and independent rescoring CLI.

Each image-only worker receives one pair; GCPs/oracles never enter estimation.
Workers have a wall-clock bound and only one pair is resident at a time.
No automatic retry or overwrite. On interruption retain the start marker,
completed rows, worker logs and source snapshot. Independent rescoring uses
saved matrices; a new estimation attempt needs an explicitly approved version.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from m4_standalone.benchmark_runner import run_songdo_benchmark
from m4_standalone.features import FeatureConfig, detect_features
from m4_standalone.matching import MatchingConfig, match_features
from m4_standalone.registration import RegistrationConfig, estimate_homography
from m4_standalone.registration_quality import ReliabilityConfig, assess_registration
from m4_standalone.songdo_annotations import parse_gcp_json
from m4_standalone.songdo_protocol import (DATASET_ROOT, OWNER_POLICY, PROJECT, canonical, digest,
    freeze_sources, prepare_protocol, read_expected, require_protected, verify_sources, write_new)
from m4_standalone.songdo_scoring import normalize, score_pair, summarize


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def register_images(source: np.ndarray, reference: np.ndarray, *, seed: int) -> dict:
    """Accepted P2 configuration, no evaluation metadata or mask input."""
    cfg = FeatureConfig(detector="sift", max_features=1500)
    src = detect_features(source, coordinate_space="current_m4", config=cfg)
    dst = detect_features(reference, coordinate_space="reference_m4", config=cfg)
    matched = match_features(src, dst, config=MatchingConfig(ratio_threshold=.8, mutual_nearest=True))
    row = {"detector": "sift", "feature_counts": [src.count, dst.count], "matches": len(matched.matches),
           "matching_status": matched.status, "estimate_status": "ESTIMATION_FAILED", "matrix": None,
           "reliability": "UNRELIABLE", "failure_codes": [], "inliers": 0,
           "raw_estimate_preserved": True, "accepted_estimate": False,
           "direction": "current_m4_to_reference_m4"}
    if matched.status != "MATCHED":
        row["failure_codes"] = ["MATCHING_" + matched.status]
        return row
    if len(matched.matches) < 4:
        row["failure_codes"] = ["INSUFFICIENT_MATCHES"]
        return row
    result = estimate_homography(matched, config=RegistrationConfig(
        method="USAC", reprojection_threshold_px=3., confidence=.995,
        max_iterations=2000, random_seed=seed))
    assessment = assess_registration(result, source_image_size_hw=source.shape[:2],
                                     destination_image_size_hw=reference.shape[:2], config=ReliabilityConfig())
    row.update(estimate_status=result.status, reliability=assessment.status,
        accepted_estimate=bool(result.status == "ESTIMATED" and assessment.status == "RELIABLE"),
        failure_codes=list(assessment.failure_codes), estimation_failure=result.failure_code,
        inliers=result.inlier_count, inlier_indices=np.flatnonzero(result.inlier_mask).tolist(),
        inlier_rmse_px=result.rmse_inlier_residual_px,
        matrix=normalize(result.homography.matrix).tolist() if result.homography else None,
        correspondences=[{"source_index": m.source_index, "destination_index": m.destination_index,
            "source_xy": list(m.source_point_xy), "destination_xy": list(m.destination_point_xy),
            "distance": m.distance} for m in matched.matches])
    return row


def worker(pair: dict, config: dict) -> dict:
    """Only image bytes read; no GCP or oracle file is opened here."""
    root = require_protected(DATASET_ROOT)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    images = []
    input_hashes = {}
    for key in ("current_image", "reference_image"):
        rel = pair[key]
        raw = read_expected(root, rel, pair["input_files"][rel])
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or list(image.shape[:2]) != pair["size_hw"] or image.dtype != np.uint8:
            raise ValueError("image decode/dimension mismatch")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        input_hashes[rel] = digest(raw)
    result = register_images(*images, seed=pair["usac_seed"])
    result["image_sha256"] = input_hashes
    result["pair_id"] = pair["pair_id"]
    result["source_frame_id"] = pair["current_id"]
    result["destination_frame_id"] = pair["reference_id"]
    return result


def score_saved(pair: dict, estimate: dict, root: Path) -> dict:
    if estimate["pair_id"] != pair["pair_id"]:
        raise ValueError("estimate pair identity mismatch")
    parsed = []
    for key in ("current_gcp", "reference_gcp"):
        rel = pair[key]
        annotation = parse_gcp_json(read_expected(root, rel, pair["input_files"][rel]),
                                    annotation_filename=Path(rel).name)
        points = dict(zip(annotation.labels, annotation.points_xy))
        parsed.append([points[label] for label in pair["labels"]])
    return {"pair_id": pair["pair_id"], "case_id": pair["case_id"], "labels": pair["labels"],
            "metrics": score_pair(estimate["matrix"], *parsed, estimate["reliability"]),
            "reliability": estimate["reliability"], "estimate_sha256": digest(canonical(estimate))}


def _output_path(project: Path, path: Path) -> Path:
    path = path.resolve()
    reports = (project/"reports/m4_standalone").resolve()
    if path == reports or not path.is_relative_to(reports):
        raise ValueError("output must be a dedicated child of reports/m4_standalone")
    return path


def freeze(project: Path = PROJECT) -> dict:
    reports = project/"reports/m4_standalone"
    protocol_path = reports/"P3_EVALUATION_PROTOCOL_v1.json"
    snapshot = reports/"P3_SOURCE_v1"
    if protocol_path.exists() or snapshot.exists():
        raise ValueError("v1 protocol/source snapshot already exists; no overwrite")
    protocol = prepare_protocol(project)
    protocol["output_project"] = str(project)
    write_new(protocol_path, protocol)
    state = freeze_sources(project, snapshot, protocol)
    write_new(reports/"P3_SOURCE_STATE_v1.json", state)
    print("PROTOCOL_SHA256=" + digest(canonical(protocol)), flush=True)
    print("SOURCE_STATE_FILE_SHA256=" + digest((snapshot/"SOURCE_STATE.json").read_bytes()), flush=True)
    return protocol


def execute(protocol_path: Path, snapshot: Path, output: Path) -> dict:
    protocol = json.loads(protocol_path.read_bytes())
    state = json.loads((snapshot/"SOURCE_STATE.json").read_bytes())
    if Path(__file__).resolve().parents[1] != snapshot.resolve():
        raise ValueError("final execution must load the frozen source snapshot")
    if protocol["owner_policy"] != OWNER_POLICY or protocol["status"] != "OWNER_POLICY_APPROVED_PRE_RESULTS":
        raise ValueError("owner acceptance policy is missing")
    verify_sources(snapshot, state, protocol)
    root = require_protected(Path(protocol["dataset_root"]))
    if len(protocol["pairs"]) != 72 or len({p["pair_id"] for p in protocol["pairs"]}) != 72:
        raise ValueError("incomplete/duplicate final population")
    output = _output_path(Path(protocol["output_project"]), output)
    # A different output-directory name must not enable a second final v1 run.
    write_new(Path(protocol["output_project"])/"reports/m4_standalone/P3_FINAL_v1_ATTEMPT.json",
              {"start_utc": utc(), "protocol_sha256": state["protocol_sha256"],
               "output": str(output), "policy": "one final estimation attempt per version"})
    output.mkdir(exist_ok=False)
    write_new(output/"RUN_START.json", {"start_utc": utc(), "protocol_sha256": digest(canonical(protocol)),
        "source_state_sha256": digest(canonical(state)), "command": sys.argv,
        "execution_source": str(snapshot), "resume": "no automatic resume or retry; preserve partial rows"})
    all_rows = []
    def callback(verified_root: Path):
        if digest(Path(protocol["receipt_path"]).read_bytes()) != protocol["receipt_sha256"]:
            raise ValueError("protected-copy receipt changed")
        write_new(output/"PREFLIGHT.json", {"full_inventory": "PASS", "file_count": 21797,
            "logical_bytes": 14894299548, "inventory_sha256": protocol["inventory_sha256"], "utc": utc()})
        for index, pair in enumerate(protocol["pairs"]):
            verify_sources(snapshot, state, protocol)
            stem = f"{index:03d}"
            estimate_path = output/(stem+".estimate.json")
            started = time.monotonic()
            command = [sys.executable, "-B", "-m", "m4_standalone.songdo_runner", "worker",
                       "--protocol", str(protocol_path), "--snapshot", str(snapshot),
                       "--index", str(index), "--output", str(estimate_path)]
            env = dict(os.environ)
            env["PYTHONPATH"] = str(snapshot)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                child = subprocess.run(command, cwd=snapshot, env=env, capture_output=True,
                    timeout=protocol["pipeline"]["pair_timeout_seconds"])
                code, stdout, stderr = child.returncode, child.stdout, child.stderr
            except subprocess.TimeoutExpired as exc:
                code, stdout, stderr = 124, exc.stdout or b"", exc.stderr or b""
            with (output/(stem+".stdout.log")).open("xb") as f:
                f.write(stdout)
            with (output/(stem+".stderr.log")).open("xb") as f:
                f.write(stderr)
            if code:
                # Keep any partial worker artifact intact; record failure separately.
                estimate = {"pair_id": pair["pair_id"], "matrix": None, "reliability": "UNRELIABLE",
                    "estimate_status": "WORKER_FAILED", "failure_codes": [f"WORKER_EXIT_{code}"],
                    "accepted_estimate": False}
                write_new(output/(stem+".worker_failure.json"), estimate)
            else:
                estimate = json.loads(estimate_path.read_bytes())
            verify_sources(snapshot, state, protocol)
            row = score_saved(pair, estimate, verified_root)
            row.update(worker_exit_code=code, elapsed_seconds=time.monotonic()-started,
                       protocol_sha256=state["protocol_sha256"], source_state_sha256=digest(canonical(state)))
            write_new(output/(stem+".score.json"), row)
            all_rows.append(row)
            print(f"PAIR={index+1}/72; ID={pair['pair_id']}; EXIT={code}; RELIABILITY={estimate['reliability']}", flush=True)
        result = summarize(all_rows, [p["pair_id"] for p in protocol["pairs"]], approved=True)
        # Descriptive counts only; P4 precision acceptance is not claimed.
        result["false_reliable_over_1px"] = {str(o): sum(r["reliability"] == "RELIABLE"
            and r["metrics"]["offsets"][str(o)]["rmse_px"] is not None
            and r["metrics"]["offsets"][str(o)]["rmse_px"] > 1 for r in all_rows) for o in (0., .5)}
        result["reliable_count"] = sum(r["reliability"] == "RELIABLE" for r in all_rows)
        verify_sources(snapshot, state, protocol)
        if digest(Path(protocol["receipt_path"]).read_bytes()) != protocol["receipt_sha256"]:
            raise ValueError("protected-copy receipt changed during run")
        write_new(output/"SUMMARY.json", result)
        write_new(output/"RUN_END.json", {"end_utc": utc(), "status": result["status"],
            "completed_pairs": len(all_rows), "source_drift": False, "protocol_sha256": state["protocol_sha256"]})
        checksums = {p.name: digest(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}
        write_new(output/"CHECKSUMS.json", checksums)
        return result
    try:
        return run_songdo_benchmark(root, callback)
    except BaseException as exc:
        write_new(output/"INTERRUPTION.json", {"utc": utc(), "error_type": type(exc).__name__,
                  "reason": str(exc), "completed_pairs": len(all_rows), "partial_results_preserved": True})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "worker"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    try:
        if args.mode == "freeze":
            freeze()
        elif args.mode == "worker":
            protocol = json.loads(args.protocol.read_bytes())
            state = json.loads((args.snapshot/"SOURCE_STATE.json").read_bytes())
            if Path(__file__).resolve().parents[1] != args.snapshot.resolve():
                raise ValueError("worker must use frozen source")
            verify_sources(args.snapshot, state, protocol)
            pair = protocol["pairs"][args.index]
            # The worker input excludes annotations/labels/oracles by construction.
            image_pair = {k: pair[k] for k in ("pair_id", "current_id", "reference_id", "current_image", "reference_image", "size_hw", "usac_seed")}
            image_pair["input_files"] = {r: pair["input_files"][r] for r in (pair["current_image"], pair["reference_image"])}
            result = worker(image_pair, protocol["pipeline"])
            verify_sources(args.snapshot, state, protocol)
            _output_path(Path(protocol["output_project"]), args.output)
            write_new(args.output, result)
        else:
            result = execute(args.protocol, args.snapshot, args.output)
            print("P3_RESULT=" + result["status"], flush=True)
            return 0 if result["status"] == "PASS" else 20
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print("P3_ERROR=" + str(exc), file=sys.stderr, flush=True)
        return 64


if __name__ == "__main__":
    raise SystemExit(main())
