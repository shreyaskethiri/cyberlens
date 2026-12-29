"""Replay bundle creation, runtime provenance, and per-node verification."""

import base64
import hashlib
import importlib.metadata
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader
from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m3_engine.schemas import RecipeDAG
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.shared.types import DeterminismClass, ReplayVerdict


class ReplayEnvironmentError(RuntimeError):
    """Replay inputs, image identity, or dependencies are unavailable or invalid."""


D1_PIXEL_MAX_DIFF = 1
D1_PIXEL_MEAN_ABS_DIFF = 0.01
D1_PIXEL_PSNR_DB = 60.0
D1_TRANSFORM_CORNER_DIFF_PX = 0.05


class ReplayManager:
    @staticmethod
    def validate_image_digest(value: str) -> str:
        digest = str(value or "")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ReplayEnvironmentError("A real Docker image ID in sha256:<64 hex> form is required")
        return digest

    @classmethod
    def inspect_image_digest(cls, image_ref: str) -> str:
        """Read the immutable image ID from the local Docker daemon."""
        docker = shutil.which("docker")
        if not docker:
            raise ReplayEnvironmentError("Docker is required to inspect the replay image")
        try:
            result = subprocess.run(
                [docker, "image", "inspect", "--format", "{{.Id}}", image_ref],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReplayEnvironmentError(f"Docker image inspection failed: {exc}") from exc
        if result.returncode != 0:
            raise ReplayEnvironmentError(
                f"Could not inspect replay image {image_ref!r}: {result.stderr.strip()}"
            )
        return cls.validate_image_digest(result.stdout.strip())

    @classmethod
    def current_image_digest(cls, image_ref: str) -> str:
        """Read the built image ID, or the ID injected by a container launcher."""
        injected_digest = os.getenv("CCTV_RUNTIME_IMAGE_DIGEST")
        if injected_digest:
            return cls.validate_image_digest(injected_digest)
        return cls.inspect_image_digest(image_ref)

    @staticmethod
    def runtime_versions() -> Dict[str, Optional[str]]:
        """Capture versions from the current interpreter and installed runtime."""
        try:
            ffmpeg_result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            ffmpeg_version = (
                ffmpeg_result.stdout.splitlines()[0].strip()
                if ffmpeg_result.returncode == 0 and ffmpeg_result.stdout.splitlines()
                else None
            )
        except (OSError, subprocess.TimeoutExpired):
            ffmpeg_version = None

        versions: Dict[str, Optional[str]] = {
            "python": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "opencv": str(cv2.__version__),
            "numpy": str(np.__version__),
            "ffmpeg": ffmpeg_version,
        }
        for package in ("scipy", "cryptography", "pyasn1", "pyasn1-modules"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return versions

    @classmethod
    def generate_replay_bundle(
        cls,
        recipe: RecipeDAG,
        source_evidence_sha256: str,
        source_evidence_path: Optional[str] = None,
        expected_node_outputs: Optional[Dict[str, Dict[str, Any]]] = None,
        container_image_ref: Optional[str] = None,
        recipe_hash: Optional[str] = None,
        attempt_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build an exportable bundle bound to real image and per-node outputs."""
        image_ref = container_image_ref or os.getenv(
            "CCTV_REPLAY_IMAGE_REF", "cctv-forensics:ci"
        )
        image_digest = cls.current_image_digest(image_ref)
        node_hashes: Dict[str, str] = {"SOURCE_EVIDENCE": source_evidence_sha256}
        expected = dict(expected_node_outputs or {})
        for node in DAGPlanner.validate_and_sort(recipe):
            current_node_hash = node.compute_node_hash(node_hashes)
            node_hashes[node.node_id] = current_node_hash
            if node.node_id in expected:
                expected[node.node_id] = dict(expected[node.node_id])
                expected[node.node_id]["node_hash"] = current_node_hash

        weights = {
            node.node_id: node.model_weights_sha256
            for node in recipe.nodes
            if node.model_weights_sha256
        }
        return {
            "format": "CCTVFORENSIC-REPLAY-v2",
            "recipe_id": recipe.recipe_id,
            "case_id": recipe.case_id,
            "evidence_id": recipe.evidence_id,
            "recipe_hash": recipe_hash or recipe.compute_recipe_hash(),
            "source_evidence_sha256": source_evidence_sha256.lower(),
            "source_evidence_path": source_evidence_path,
            "container_image_ref": image_ref,
            "container_image_digest": image_digest,
            "runtime_versions": cls.runtime_versions(),
            "weights_sha256": weights,
            "recipe_dag": recipe.model_dump(mode="json"),
            "expected_node_outputs": expected,
            "attempt_summary": attempt_summary or {
                "total_attempts": 0,
                "by_status": {},
                "versions": [],
            },
            "replay_command": "python -m cctv_forensics.replay <bundle> [--evidence <path>]",
        }

    @staticmethod
    def compare_frames(
        original_frames: List[np.ndarray],
        replayed_frames: List[np.ndarray],
        det_class: DeterminismClass,
    ) -> Dict[str, Any]:
        """Compare outputs exactly for D0 and with a one-level bound for D1."""
        if det_class == DeterminismClass.D2:
            return {
                "verdict": ReplayVerdict.NOT_REPRODUCIBLE_BY_DESIGN.value,
                "max_pixel_diff": None,
                "reason": "Operation belongs to D2 stochastic class",
            }
        if len(original_frames) != len(replayed_frames):
            return {
                "verdict": "FAIL",
                "max_pixel_diff": None,
                "reason": f"Frame count mismatch: {len(original_frames)} vs {len(replayed_frames)}",
            }

        max_pixel_diff = 0
        absolute_difference_sum = 0
        squared_difference_sum = 0
        compared_value_count = 0
        is_bit_identical = True
        for original, replayed in zip(original_frames, replayed_frames):
            if original.shape != replayed.shape:
                return {"verdict": "FAIL", "reason": "Frame shape mismatch"}
            diff = np.abs(original.astype(np.int32) - replayed.astype(np.int32))
            max_pixel_diff = max(max_pixel_diff, int(np.max(diff)))
            absolute_difference_sum += int(np.sum(diff, dtype=np.int64))
            wide_diff = diff.astype(np.int64)
            squared_difference_sum += int(np.sum(wide_diff * wide_diff, dtype=np.int64))
            compared_value_count += int(diff.size)
            if not np.array_equal(original, replayed):
                is_bit_identical = False

        mean_absolute_diff = (
            absolute_difference_sum / compared_value_count if compared_value_count else 0.0
        )
        mean_squared_diff = (
            squared_difference_sum / compared_value_count if compared_value_count else 0.0
        )
        psnr_db = (
            float("inf") if mean_squared_diff == 0
            else 20.0 * math.log10(255.0 / math.sqrt(mean_squared_diff))
        )

        if is_bit_identical:
            verdict = ReplayVerdict.IDENTICAL.value
        elif (
            det_class == DeterminismClass.D1
            and max_pixel_diff <= D1_PIXEL_MAX_DIFF
            and mean_absolute_diff <= D1_PIXEL_MEAN_ABS_DIFF
            and psnr_db >= D1_PIXEL_PSNR_DB
        ):
            verdict = ReplayVerdict.WITHIN_TOLERANCE.value
        else:
            verdict = "FAIL"
        return {
            "verdict": verdict,
            "max_pixel_diff": max_pixel_diff,
            "mean_absolute_diff": mean_absolute_diff,
            "psnr_db": psnr_db,
            "is_bit_identical": is_bit_identical,
        }

    @staticmethod
    def compare_transform_corners(
        reference_corners: np.ndarray,
        replayed_corners: np.ndarray,
    ) -> Dict[str, Any]:
        """Compare corresponding transformed image corners using the owner D1 bound."""
        reference = np.asarray(reference_corners, dtype=np.float64)
        replayed = np.asarray(replayed_corners, dtype=np.float64)
        if (
            reference.ndim != 2
            or reference.shape[1:] != (2,)
            or reference.shape != replayed.shape
            or reference.shape[0] == 0
            or not np.isfinite(reference).all()
            or not np.isfinite(replayed).all()
        ):
            return {"verdict": "FAIL", "max_corner_displacement_diff_px": None}
        per_corner = np.linalg.norm(reference - replayed, axis=1)
        maximum = float(np.max(per_corner))
        return {
            "verdict": "WITHIN_TOLERANCE" if maximum <= D1_TRANSFORM_CORNER_DIFF_PX else "FAIL",
            "max_corner_displacement_diff_px": maximum,
            "tolerance_px": D1_TRANSFORM_CORNER_DIFF_PX,
        }

    @classmethod
    def replay_bundle(
        cls,
        bundle: Dict[str, Any],
        evidence_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Re-run a recipe after checking the source, image, and expected outputs."""
        if bundle.get("format") != "CCTVFORENSIC-REPLAY-v2":
            raise ReplayEnvironmentError("Unsupported replay bundle format")
        image_ref = str(bundle.get("container_image_ref") or "")
        expected_image_id = cls.validate_image_digest(bundle.get("container_image_digest"))
        current_image_id = cls.current_image_digest(image_ref)
        if current_image_id != expected_image_id:
            return {
                "status": "FAIL",
                "failure_type": "IMAGE_DIGEST_MISMATCH",
                "expected_image_digest": expected_image_id,
                "actual_image_digest": current_image_id,
                "node_verdicts": [
                    {"node_id": node.get("node_id"), "verdict": "FAIL",
                     "reason": "Runtime image does not match the replay bundle"}
                    for node in bundle.get("recipe_dag", {}).get("nodes", [])
                ],
            }

        source_hash = str(bundle.get("source_evidence_sha256") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ReplayEnvironmentError("Replay bundle has no valid source evidence SHA-256")
        source_path = evidence_path or bundle.get("source_evidence_path")
        if not source_path:
            raise ReplayEnvironmentError("Supply the original evidence path with --evidence")

        recipe = RecipeDAG.model_validate(bundle.get("recipe_dag"))
        computed_recipe_hash = recipe.compute_recipe_hash()
        if computed_recipe_hash != bundle.get("recipe_hash"):
            raise ReplayEnvironmentError("Recipe content does not match the recorded recipe hash")
        ordered_nodes = DAGPlanner.validate_and_sort(recipe)
        TaintEngine.apply_taint_and_validate(recipe, ordered_nodes)

        capture = EvidenceReader().open_video(source_path, source_hash)
        source_frames: List[np.ndarray] = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                source_frames.append(frame)
        finally:
            capture.release()
        if not source_frames:
            raise ReplayEnvironmentError("Verified source video decoded no frames")

        expected_outputs = bundle.get("expected_node_outputs") or {}
        frame_outputs: Dict[str, List[np.ndarray]] = {"SOURCE_EVIDENCE": source_frames}
        node_hashes: Dict[str, str] = {"SOURCE_EVIDENCE": source_hash}
        node_verdicts = []
        has_failure = False
        has_design_limit = False

        for node in ordered_nodes:
            node_hash = node.compute_node_hash(node_hashes)
            node_hashes[node.node_id] = node_hash
            expected = expected_outputs.get(node.node_id) or {}
            if node.determinism_class == DeterminismClass.D2:
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": ReplayVerdict.NOT_REPRODUCIBLE_BY_DESIGN.value,
                    "reason": "D2 operations are intentionally not re-executed during verification",
                })
                has_design_limit = True
                continue

            if not expected:
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": "FAIL",
                    "reason": "Bundle has no expected output record for this node",
                })
                has_failure = True
                continue
            if expected.get("node_hash") != node_hash:
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": "FAIL",
                    "reason": "Recipe node hash differs from the recorded node hash",
                })
                has_failure = True
                continue

            if (
                node.model_weights_sha256 or node.operation in registry._model_weights_hashes
            ) and not registry.verify_model_weights(
                node.operation, node.model_weights_sha256 or ""
            ):
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": "FAIL",
                    "reason": "Required model weights are not registered with the recorded SHA-256",
                })
                has_failure = True
                continue

            parent_ids = node.inputs
            if any(parent_id not in frame_outputs for parent_id in parent_ids):
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": ReplayVerdict.NOT_REPRODUCIBLE_BY_DESIGN.value,
                    "reason": "An input node was not reproducible by design",
                })
                has_design_limit = True
                continue

            operation = registry.get(node.operation)
            operation.validate_params(node.params)
            inputs = frame_outputs[parent_ids[0]]
            replayed_frames = operation.execute(inputs, node.params, seed=node.seed)
            if not replayed_frames:
                node_verdicts.append({
                    "node_id": node.node_id,
                    "operation": node.operation,
                    "verdict": "FAIL",
                    "reason": "Operation returned no frames",
                })
                has_failure = True
                continue

            frame_outputs[node.node_id] = replayed_frames
            actual_pixel_hash = hash_decoded_frame(replayed_frames[-1])
            try:
                artifact_bytes = base64.b64decode(expected["frame_png_b64"], validate=True)
                expected_artifact_hash = hashlib.sha256(artifact_bytes).hexdigest()
                if expected_artifact_hash != expected.get("artifact_sha256"):
                    raise ValueError("Embedded expected artifact SHA-256 does not match")
                expected_frame = cv2.imdecode(
                    np.frombuffer(artifact_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if expected_frame is None:
                    raise ValueError("Embedded expected frame cannot be decoded")
                expected_pixel_hash = hash_decoded_frame(expected_frame)
                if expected_pixel_hash != expected.get("pixel_sha256"):
                    raise ValueError("Expected frame pixel SHA-256 does not match")
                compared = cls.compare_frames(
                    [expected_frame], [replayed_frames[-1]], node.determinism_class
                )
            except (KeyError, ValueError, TypeError) as exc:
                compared = {"verdict": "FAIL", "reason": f"Invalid expected output: {exc}"}

            node_verdict = {
                "node_id": node.node_id,
                "operation": node.operation,
                "node_hash": node_hash,
                "expected_pixel_sha256": expected.get("pixel_sha256"),
                "actual_pixel_sha256": actual_pixel_hash,
                **compared,
            }
            node_verdicts.append(node_verdict)
            if node_verdict["verdict"] == "FAIL":
                has_failure = True
            elif node_verdict["verdict"] == ReplayVerdict.NOT_REPRODUCIBLE_BY_DESIGN.value:
                has_design_limit = True

        return {
            "status": "FAIL" if has_failure else "PARTIAL" if has_design_limit else "PASS",
            "source_evidence_sha256": source_hash,
            "container_image_digest": current_image_id,
            "runtime_versions": cls.runtime_versions(),
            "node_verdicts": node_verdicts,
        }
