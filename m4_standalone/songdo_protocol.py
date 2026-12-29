"""P3 protocol preparation and source-state capture; no image registration."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2
import numpy as np

from m4_standalone.benchmark_runner import PROTECTED_SONGDO_ROOT
from m4_standalone.features import FeatureConfig
from m4_standalone.matching import MatchingConfig
from m4_standalone.registration_quality import ReliabilityConfig
from m4_standalone.songdo_annotations import parse_case_payload, parse_gcp_json, validate_gcp_image_reference

INVENTORY_SHA256 = "f649a21f99dc88607379729ed4b5312630014437cf3dbde316fdd2af82084945"
OWNER_POLICY = "2026-11-25: owner approved both offsets independently; equal weight across 72 GCP-scored pairs; median per-pair RMSE; strict median identity comparison in bins with at least 10 pairs; uncertainty is absolute difference of aggregate medians; missing/failed/unreliable estimates count as failures"
DATASET_ROOT = PROTECTED_SONGDO_ROOT
RECEIPT = Path(r"C:\ProgramData\PS09\songdo-copy-63a91199b8d5404790d15d3be55bde4b.receipt.json")
PROJECT = Path(__file__).resolve().parents[1]


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def safe_path(root: Path, relative: str) -> Path:
    """Reject traversal and all observed reparse components before any read.

    Relies on the accepted protected ACL boundary; not a privileged-race defense.
    """
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("invalid dataset-relative path")
    raw = PurePosixPath(relative)
    if raw.is_absolute() or PureWindowsPath(relative).drive or ".." in raw.parts:
        raise ValueError("dataset path escapes root")
    root = root.absolute()
    candidate = root
    for part in raw.parts:
        candidate /= part
        info = candidate.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("reparse path prohibited")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise ValueError("dataset path must be a contained regular file")
    return resolved


def require_protected(root: Path) -> Path:
    if os.name != "nt" or root.absolute() != DATASET_ROOT.absolute():
        raise ValueError("only the protected ProgramData Songdo path is authorized")
    for part in (root, *root.parents):
        info = part.lstat()
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("protected dataset ancestor is a reparse point")
    return root.resolve(strict=True)


def inventory(project: Path = PROJECT) -> tuple[Path, dict]:
    path = project / "reports/m4_standalone/songdo_sha256_inventory.json"
    raw = path.read_bytes()
    if digest(raw) != INVENTORY_SHA256:
        raise ValueError("approved inventory digest mismatch")
    inv = json.loads(raw)
    if inv["file_count"] != 21797 or sum(f["size_bytes"] for f in inv["files"]) != 14894299548:
        raise ValueError("approved inventory count/size mismatch")
    return path, inv


def read_expected(root: Path, relative: str, expected: dict) -> bytes:
    p = safe_path(root, relative)
    # Per-input hashing supplements mandatory full-inventory benchmark preflight.
    raw = p.read_bytes()
    if len(raw) != expected["size_bytes"] or digest(raw) != expected["sha256"]:
        raise ValueError("dataset input differs from approved inventory: " + relative)
    return raw


def prepare_protocol(project: Path = PROJECT) -> dict:
    root = require_protected(DATASET_ROOT)
    path, inv = inventory(project)
    indexed = {f["path"]: f for f in inv["files"]}
    receipt_raw = RECEIPT.read_bytes()
    receipt = json.loads(receipt_raw)
    if (receipt.get("status") != "PUBLISHED" or receipt.get("inventory_sha256") != INVENTORY_SHA256
            or Path(receipt.get("destination", "")) != root
            or receipt.get("file_count") != 21797 or receipt.get("logical_bytes") != 14894299548
            or receipt.get("owner_sid") != "S-1-5-32-544"):
        raise ValueError("protected-copy receipt binding mismatch")
    cases, pairs, exclusions = [], [], []
    for group in ("dynamic", "dynamic_tuning"):
        for case_file in sorted((root/group).glob("*/CASE.json")):
            case_rel = case_file.parent.relative_to(root).as_posix()
            rel = case_file.relative_to(root).as_posix()
            meta = parse_case_payload(json.loads(read_expected(root, rel, indexed[rel])))
            gcp_files = sorted((case_file.parent/"gcp").glob("*.json"))
            annotations = {}
            for f in gcp_files:
                relg = f.relative_to(root).as_posix()
                annotation = parse_gcp_json(read_expected(root, relg, indexed[relg]),
                    annotation_filename=f.name, expected_size_wh=(meta.image_width, meta.image_height))
                normalized = validate_gcp_image_reference(annotation, annotation_dir="gcp")
                if normalized != f"images/{annotation.frame_id:06d}.jpg" or annotation.frame_id not in meta.frame_ids:
                    raise ValueError("GCP frame reference mismatch")
                annotations[annotation.frame_id] = (annotation, relg)
            row = {"case_id": case_file.parent.name, "group": group, "case_path": case_rel,
                   "reference_id": meta.reference_frame_id, "declared_frames": len(meta.frame_ids),
                   "size_hw": [meta.image_height, meta.image_width], "cell": json.loads(case_file.read_bytes()).get("cell"),
                   "gcp_files": len(annotations)}
            cases.append(row)
            if group != "dynamic":
                exclusions.append({"case_id": row["case_id"], "reason": "tuning split; not run or scored"})
                continue
            if meta.reference_frame_id not in annotations:
                raise ValueError("reference GCP missing")
            reference, reference_gcp = annotations[meta.reference_frame_id]
            for frame, (annotation, relg) in sorted(annotations.items()):
                if frame == meta.reference_frame_id:
                    continue
                labels = sorted(set(annotation.labels) & set(reference.labels))
                if len(labels) < 4:
                    raise ValueError("insufficient common GCP labels; no silent exclusion")
                pid = f"{row['case_id']}/{frame:06d}->{meta.reference_frame_id:06d}"
                image = f"{case_rel}/images/{frame:06d}.jpg"
                ref_image = f"{case_rel}/images/{meta.reference_frame_id:06d}.jpg"
                pairs.append({"pair_id": pid, "case_id": row["case_id"], "current_id": frame,
                    "reference_id": meta.reference_frame_id, "current_image": image, "reference_image": ref_image,
                    "current_gcp": relg, "reference_gcp": reference_gcp, "labels": labels,
                    "size_hw": row["size_hw"], "usac_seed": 300000 + len(pairs),
                    "input_files": {r: indexed[r] for r in (image, ref_image, relg, reference_gcp, rel)}})
    if len(pairs) != 72 or sum(c["group"] == "dynamic" for c in cases) != 9 or len(cases) != 14:
        raise ValueError("scope differs from approved 9-case/72-pair population")
    return {"schema": "ps09.m4.songdo.p3", "version": 1, "status": "OWNER_POLICY_APPROVED_PRE_RESULTS",
            "owner_policy": OWNER_POLICY, "dataset_root": str(root), "inventory_path": str(path),
            "inventory_sha256": INVENTORY_SHA256, "receipt_path": str(RECEIPT), "receipt_sha256": digest(receipt_raw),
            "operational_floor_px": 1.0, "floor_scope": "two-case published operational repeatability margin, not absolute error or population uncertainty",
            "offsets": [0.0, .5], "offset_mapping": "p_m4=C_o p_annotation; C_o translates by +(o,o); estimated H remains in M4 raster coordinates",
            "oracle_mapping": "H_m4=C_o H_oracle C_o^-1; oracle never passed to estimator or acceptance scorer",
            "raster_policy": "full-resolution 3840x2160; RGB JPEG decoding; integer pixel centers; no resize, crop, masking or image warping",
            "corners": "pixel-center domain [0,W-1]x[0,H-1]; no CTE acceptance metric; benchmark outer corners [0,W]x[0,H] are distinct",
            "aggregation": "equal pair weight; median per-pair RMSE including missing as +infinity; strict bin median RMSE < bin median identity RMSE; both offsets gated independently",
            "failure": "missing, unsafe, failed, unreliable, pair RMSE > identity RMSE or >2 px; denominator all 72 pairs",
            "bins": "[0,1),[1,5),[5,20],(20,infinity); bins n<10 report only; no gated bins means NO-GO",
            "convention_uncertainty": "absolute difference of aggregate median pair RMSE; also report pairwise differences",
            "gate": "each offset: median <=2*max(1.0,convention_uncertainty), failure_rate<0.02, better than identity in every gated bin",
            "missing_data": "no exclusions or zeros for missing estimates; preserve failure row; missing inputs or label/schema mismatch abort",
            "ground_plane_policy": "all common labels from authors ground-plane GCP protocol; no result-dependent point selection; no independently certified ground-plane tags",
            "pipeline": {"features": asdict(FeatureConfig(detector="sift", max_features=1500)),
                "matching": asdict(MatchingConfig(ratio_threshold=.8, mutual_nearest=True)),
                "registration": {"method": "USAC", "reprojection_threshold_px": 3., "confidence": .995, "max_iterations": 2000},
                "reliability": asdict(ReliabilityConfig()), "threads": 1, "opencv_opencl": False,
                "pair_timeout_seconds": 240, "pair_feature_limit": 1500},
            "cases": cases, "excluded_cases": exclusions, "pairs": pairs,
            "sampling_scope": "72 GCP-scored dynamic pairs only; oracle-only pairs not independent acceptance observations; static synthetic data outside P3",
            "uncertainty": "descriptive per-case and pair metrics; nine clustered cases; no population failure probability claim",
            "ledger_schema": "one exclusive JSON per pair; image-only registration estimate separate from scored row; SHA256 checksums and run start/end markers; no overwrite or automatic retry"}


def git_output(project: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise ValueError("Git source-state capture failed")
    return result.stdout.strip()


def runtime() -> dict:
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "machine": platform.machine(), "node": platform.node(), "numpy": np.__version__, "opencv": cv2.__version__,
            "opencv_build_sha256": digest(cv2.getBuildInformation().encode()),
            "dependencies": {p: version(p) for p in ("pytest", "scipy", "scikit-image")}}


def freeze_sources(project: Path, target: Path, protocol: dict) -> dict:
    """Copy actual runtime source bytes once. Final execution uses this copy.

    Snapshot hashes detect later drift; ordinary filesystem protections do not
    authenticate history against a privileged edit-and-restore attacker.
    """
    target.mkdir(exist_ok=False)
    files = sorted((project/"m4_standalone").glob("*.py"))
    files += sorted((project/"tests/m4_standalone").glob("*.py"))
    files += [project/p for p in ("docs/m4/M4_PLAN.md", "docs/m4/M4_THRESHOLDS.md", "docs/M4_P0_CONVENTIONS.md", "docs/m4/P2_REGISTRATION_POLICY.md")]
    manifest = {"schema": "ps09.m4.p3.source_state.v1", "git_head": git_output(project, "rev-parse", "HEAD"),
        "benchmark_git_head": git_output(project/"m4_datasets/tools/stabilo-benchmark", "rev-parse", "HEAD"),
        "protocol_sha256": digest(canonical(protocol)), "inventory_sha256": INVENTORY_SHA256,
        "runtime": runtime(), "files": {}}
    for path in files:
        relative = path.relative_to(project).as_posix()
        raw = path.read_bytes()
        destination = target/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(raw)
        status = git_output(project, "status", "--porcelain", "--", relative)
        tracked = git_output(project, "ls-files", "--", relative)
        manifest["files"][relative] = {"sha256": digest(raw), "git_status": status or "CLEAN",
                                      "tracked": bool(tracked), "state": "TRACKED" if tracked else "UNTRACKED"}
    # Existing benchmark preflight finds the inventory relative to its source.
    invpath, _ = inventory(project)
    invdest = target/"reports/m4_standalone/songdo_sha256_inventory.json"
    invdest.parent.mkdir(parents=True, exist_ok=True)
    invdest.write_bytes(invpath.read_bytes())
    manifest["files"]["reports/m4_standalone/songdo_sha256_inventory.json"] = {
        "sha256": INVENTORY_SHA256, "state": "INVENTORY_COPY", "tracked": False, "git_status": "UNTRACKED"}
    write_new(target/"SOURCE_STATE.json", manifest)
    return manifest


def verify_sources(snapshot: Path, manifest: dict, protocol: dict) -> None:
    if digest(canonical(protocol)) != manifest["protocol_sha256"]:
        raise ValueError("protocol hash mismatch")
    expected_python = {r for r in manifest["files"] if r.endswith(".py")}
    observed_python = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*.py")}
    if observed_python != expected_python:
        raise ValueError("frozen Python source file set changed")
    for rel, meta in manifest["files"].items():
        if digest(safe_path(snapshot, rel).read_bytes()) != meta["sha256"]:
            raise ValueError("frozen source/configuration drift: " + rel)
    if runtime() != manifest["runtime"]:
        raise ValueError("frozen runtime differs")
