"""Synthetic, disposable P6 development-bundle and denominator attacks."""

import copy
import hashlib
import json

import numpy as np
import pytest

from m4_standalone.geometry import Homography
from m4_standalone.renderer import render_reference
from m4_standalone.sequence import process_sequence
from reports.m4_standalone.p6_sequence_scorer import (
    save_development_bundle, score_eligible_coverage, score_saved_development_bundle,
)


@pytest.fixture(scope="module")
def synthetic_case():
    source = np.random.default_rng(6351).integers(0, 256, (64, 96), dtype=np.uint8)
    transforms = [np.eye(3), np.array([[1., 0., 3.], [0., 1., 2.], [0., 0., 1.]]),
                  np.array([[1., 0., -4.], [0., 1., 3.], [0., 0., 1.]])]
    frames = [render_reference(source, Homography(matrix, "source", "destination"),
                               source.shape).image for matrix in transforms]
    result = process_sequence(frames, ["s0", "s1", "s2"], [0., .04, .08],
                              nominal_interval=.04, infer_foreground=False)
    assert result.records[1]["action"] == "WARPED_ONCE"
    return frames, transforms, result


def _bundle(tmp_path, synthetic_case):
    frames, transforms, result = synthetic_case
    root = tmp_path / "synthetic development bundle"
    anchor = save_development_bundle(root, result, frames,
                                     [np.linalg.inv(matrix) for matrix in transforms])
    assert score_saved_development_bundle(root, anchor)["status"] == "SCORED_WITH_TRUTH_NOT_AN_ACCEPTANCE_VERDICT"
    return root, anchor


def _change_json(root, name, edit):
    path = root / name
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


@pytest.mark.parametrize("name", ["000001-source.npy", "000001-output.npy", "000001-valid.npy"])
def test_synthetic_original_anchor_rejects_changed_arrays(tmp_path, synthetic_case, name):
    root, anchor = _bundle(tmp_path, synthetic_case)
    path = root / name
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="hash or size mismatch"):
        score_saved_development_bundle(root, anchor)


@pytest.mark.parametrize("edit", [
    lambda ledger: ledger["records"][1].__setitem__("frame_id", "redirected"),
    lambda ledger: ledger["records"][1].__setitem__("original_pts", 999.),
    lambda ledger: ledger["records"][1].__setitem__("scene_id", 999),
    lambda ledger: ledger["records"][1].__setitem__("reference_index", 1),
    lambda ledger: ledger["records"][1].__setitem__("estimated_reference_to_current", np.eye(3).tolist()),
    lambda ledger: ledger["records"][1].__setitem__("transform_current_to_reference", np.eye(3).tolist()),
])
def test_synthetic_original_anchor_rejects_changed_ledger(tmp_path, synthetic_case, edit):
    root, anchor = _bundle(tmp_path, synthetic_case)
    _change_json(root, "ledger.json", edit)
    with pytest.raises(ValueError, match="hash or size mismatch"):
        score_saved_development_bundle(root, anchor)


def test_synthetic_original_anchor_rejects_changed_truth(tmp_path, synthetic_case):
    root, anchor = _bundle(tmp_path, synthetic_case)
    _change_json(root, "truth.json", lambda truth: truth[1].__setitem__(0, [1., 0., 0.]))
    with pytest.raises(ValueError, match="hash or size mismatch"):
        score_saved_development_bundle(root, anchor)


def test_synthetic_recomputed_manifest_and_consistent_truth_result_cannot_reuse_anchor(tmp_path, synthetic_case):
    root, anchor = _bundle(tmp_path, synthetic_case)
    identity = np.eye(3).tolist()
    _change_json(root, "truth.json", lambda truth: truth.__setitem__(1, identity))
    _change_json(root, "ledger.json", lambda ledger: (
        ledger["records"][1].__setitem__("transform_current_to_reference", identity),
        ledger["records"][1].__setitem__("estimated_reference_to_current", identity)))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("truth.json", "ledger.json"):
        data = (root / name).read_bytes()
        manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() != anchor
    with pytest.raises(ValueError, match="external manifest hash mismatch"):
        score_saved_development_bundle(root, anchor)


def test_synthetic_bundle_file_set_and_external_anchor_fail_closed(tmp_path, synthetic_case):
    root, anchor = _bundle(tmp_path, synthetic_case)
    with pytest.raises(ValueError, match="external manifest hash mismatch"):
        score_saved_development_bundle(root, "0" * 64)
    extra = root / "extra.npy"
    extra.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="file set mismatch"):
        score_saved_development_bundle(root, anchor)
    extra.unlink()
    (root / "000001-output.npy").unlink()
    with pytest.raises(ValueError, match="file set mismatch"):
        score_saved_development_bundle(root, anchor)


def test_synthetic_independent_eligibility_excludes_references_and_rejections(synthetic_case):
    _, _, result = synthetic_case
    ids, pts = ["s0", "s1", "s2"], [0., .04, .08]
    def score_coverage(eligible):
        return score_eligible_coverage(result, eligible, ids, pts)
    score = score_coverage([False, True, True])
    assert score["truth_eligible_non_reference"] == 2
    assert score["reference_frames_excluded"] == 1
    assert score["accepted_eligible_non_reference"] == 2
    assert score["coverage"] == 1
    split = copy.deepcopy(result)
    split.records[1]["reference_index"] = 1
    split.records[1]["reference_frame_id"] = "s1"
    score = score_eligible_coverage(split, [False, True, True], ids, pts)
    assert score["truth_eligible_non_reference"] == 2
    assert score["accepted_eligible_non_reference"] == 1
    assert score["coverage"] == .5  # Unnecessary reference reset is not success.
    with pytest.raises(ValueError, match="eligibility count mismatch"):
        score_coverage([False, True])
    with pytest.raises(ValueError, match="booleans"):
        score_coverage([False, 1, True])
    assert score_coverage([False, False, False])["status"] == "NOT_EVALUABLE"
    with pytest.raises(ValueError, match="identity or PTS mismatch"):
        score_eligible_coverage(result, [False, True, True], ["s0", "wrong", "s2"], pts)
    with pytest.raises(ValueError, match="identity or PTS mismatch"):
        score_eligible_coverage(result, [False, True, True], ids, [0., .05, .08])
    with pytest.raises(ValueError, match="unique and nonempty"):
        score_eligible_coverage(result, [False, True, True], ["s0", "s0", "s2"], pts)
    with pytest.raises(ValueError, match="finite and increasing"):
        score_eligible_coverage(result, [False, True, True], ids, [0., .08, .04])
    with pytest.raises(ValueError, match="finite and increasing"):
        score_eligible_coverage(result, [False, True, True], ids, [0., None, .08])
    rejected = copy.deepcopy(result)
    rejected.records[1]["action"] = "NO_WARP_EXCLUDE_FUSION"
    rejected.records[2]["action"] = "NO_WARP_EXCLUDE_FUSION"
    score = score_eligible_coverage(rejected, [False, True, True], ids, pts)
    assert score["coverage"] == 0 and score["rejected_eligible_non_reference"] == 2
