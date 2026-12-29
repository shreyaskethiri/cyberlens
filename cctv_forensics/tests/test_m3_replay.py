"""M3 replay CLI and bundle provenance regression tests."""

import os
import re
import subprocess
import sys
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import pytest

from cctv_forensics.m3_engine.replay import ReplayManager
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader
from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video


def test_replay_cli_help_is_available():
    env = os.environ.copy()
    env.setdefault("JWT_SECRET", "m3-replay-test-secret-value-32chars")
    result = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.replay", "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "--evidence" in result.stdout


def test_replay_bundle_uses_inspected_image_digest_and_runtime_versions(monkeypatch):
    real_image_id = "sha256:" + "a" * 64
    monkeypatch.setattr(
        ReplayManager,
        "inspect_image_digest",
        staticmethod(lambda _image_ref: real_image_id),
        raising=False,
    )
    recipe = RecipeDAG(
        recipe_id="REC-M3-TEST",
        case_id="CASE-M3-TEST",
        evidence_id="EVID-M3-TEST",
        name="M3 replay test",
        nodes=[RecipeNode(node_id="n1", operation="clahe_gamma")],
    )

    bundle = ReplayManager.generate_replay_bundle(recipe, "1" * 64)

    assert re.fullmatch(r"sha256:[0-9a-f]{64}", bundle["container_image_digest"])
    assert bundle["container_image_digest"] == real_image_id
    assert bundle["runtime_versions"]["python"]
    assert bundle["weights_sha256"] == {}


def _make_replay_bundle(video_path, monkeypatch, mock_image_digest=True):
    image_digest = "sha256:" + "b" * 64
    monkeypatch.delenv("CCTV_RUNTIME_IMAGE_DIGEST", raising=False)
    if mock_image_digest:
        monkeypatch.setattr(
            ReplayManager,
            "inspect_image_digest",
            staticmethod(lambda _image_ref: image_digest),
        )
    frames = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        capture.release()

    recipe = RecipeDAG(
        recipe_id="REC-M3-REPLAY",
        case_id="CASE-M3-REPLAY",
        evidence_id="EVID-M3-REPLAY",
        name="M3 replay fixture",
        nodes=[
            RecipeNode(
                node_id="n1",
                operation="clahe_gamma",
                params={"clip_limit": 2.0, "gamma": 1.0},
            )
        ],
    )
    output_frames = registry.get("clahe_gamma").execute(
        frames, recipe.nodes[0].params, seed=recipe.nodes[0].seed
    )
    ok, encoded = cv2.imencode(".png", output_frames[-1])
    assert ok
    artifact_bytes = encoded.tobytes()
    expected_outputs = {
        "n1": {
            "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "pixel_sha256": hash_decoded_frame(output_frames[-1]),
            "frame_png_b64": base64.b64encode(artifact_bytes).decode("ascii"),
        }
    }
    source_hash, _ = EvidenceReader.hash_file_dual(video_path)
    bundle = ReplayManager.generate_replay_bundle(
        recipe,
        source_hash,
        source_evidence_path=str(video_path),
        expected_node_outputs=expected_outputs,
    )
    return bundle, image_digest


def test_replay_runs_in_fresh_process_and_rejects_changed_expected_hash(
    test_video_path, monkeypatch, tmp_path
):
    bundle, image_digest = _make_replay_bundle(test_video_path, monkeypatch)
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", image_digest)
    monkeypatch.setenv("JWT_SECRET", "m3-replay-test-secret-value-32chars")

    valid = ReplayManager.replay_bundle(bundle)
    assert valid["status"] == "PASS"
    assert valid["node_verdicts"][0]["verdict"] == "IDENTICAL"

    mutated = copy.deepcopy(bundle)
    mutated["expected_node_outputs"]["n1"]["pixel_sha256"] = "f" * 64
    rejected = ReplayManager.replay_bundle(mutated)
    assert rejected["status"] == "FAIL"
    assert rejected["node_verdicts"][0]["verdict"] == "FAIL"

    bundle_file = tmp_path / "replay.json"
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.replay", str(bundle_file)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["node_verdicts"][0]["verdict"] == "IDENTICAL"


def test_replay_refuses_a_different_source_video(test_video_path, monkeypatch, tmp_path):
    bundle, image_digest = _make_replay_bundle(test_video_path, monkeypatch)
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", image_digest)
    other_video = tmp_path / "different-source.mp4"
    generate_synthetic_cctv_video(
        str(other_video), num_frames=20, fps=25, is_low_light=True
    )

    with pytest.raises(OSError, match="hash mismatch"):
        ReplayManager.replay_bundle(bundle, evidence_path=str(other_video))


def test_replay_package_rejects_modified_evidence_bytes(test_video_path, monkeypatch, tmp_path):
    bundle, image_digest = _make_replay_bundle(test_video_path, monkeypatch)
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", image_digest)
    modified = tmp_path / "modified-replay-evidence.mp4"
    modified.write_bytes(Path(test_video_path).read_bytes())
    data = bytearray(modified.read_bytes())
    data[len(data) // 2] ^= 0x01
    modified.write_bytes(data)

    with pytest.raises(OSError, match="hash mismatch"):
        ReplayManager.replay_bundle(bundle, evidence_path=str(modified))


@pytest.mark.integration
@pytest.mark.docker
def test_replay_bundle_matches_in_fresh_process_and_same_image_container(
    test_video_path, monkeypatch, tmp_path, request
):
    docker = shutil.which("docker")
    image_ref = os.getenv("CCTV_REPLAY_IMAGE_REF", "cctv-forensics:ci")
    if not docker:
        if request.config.getoption("--require-integration"):
            pytest.fail("REQUIRED replay integration service Docker executable unavailable")
        pytest.skip("Replay integration requires Docker")
    image_probe = subprocess.run(
        [docker, "image", "inspect", "--format", "{{.Id}}", image_ref],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if image_probe.returncode != 0:
        if request.config.getoption("--require-integration"):
            pytest.fail(f"REQUIRED replay image {image_ref!r} is unavailable: {image_probe.stderr.strip()}")
        pytest.skip(f"Replay image {image_ref!r} is unavailable")

    monkeypatch.delenv("CCTV_RUNTIME_IMAGE_DIGEST", raising=False)
    bundle, _ = _make_replay_bundle(
        test_video_path, monkeypatch, mock_image_digest=False
    )
    image_digest = image_probe.stdout.strip()
    assert bundle["container_image_digest"] == image_digest
    monkeypatch.delenv("CCTV_RUNTIME_IMAGE_DIGEST", raising=False)
    monkeypatch.setenv("JWT_SECRET", os.getenv("JWT_SECRET", "m3-test-secret-value-32chars"))

    bundle_file = tmp_path / "replay-bundle.json"
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")
    project_root = Path(__file__).resolve().parents[2]
    fresh_process = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.replay", str(bundle_file)],
        cwd=project_root,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert fresh_process.returncode == 0, fresh_process.stdout + fresh_process.stderr
    fresh_result = json.loads(fresh_process.stdout)
    assert fresh_result["status"] == "PASS"

    container_result = subprocess.run(
        [
            docker, "run", "--rm", "--network", "none",
            "--env", f"JWT_SECRET={os.environ['JWT_SECRET']}",
            "--env", f"CCTV_RUNTIME_IMAGE_DIGEST={image_digest}",
            "--mount", f"type=bind,src={bundle_file.resolve()},dst=/replay/bundle.json,readonly",
            "--mount", f"type=bind,src={Path(test_video_path).resolve()},dst=/replay/evidence.mp4,readonly",
            image_digest,
            "python", "-m", "cctv_forensics.replay",
            "/replay/bundle.json", "--evidence", "/replay/evidence.mp4",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert container_result.returncode == 0, container_result.stdout + container_result.stderr
    isolated_result = json.loads(container_result.stdout)
    assert isolated_result["container_image_digest"] == image_digest
    assert isolated_result["node_verdicts"] == fresh_result["node_verdicts"]
