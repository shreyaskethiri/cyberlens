"""Synthetic/disposable P3 safety and end-to-end smoke tests; no Songdo reads."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from m4_standalone.songdo_protocol import (canonical, digest, read_expected, require_protected,
    runtime, safe_path, verify_sources, write_new)
from m4_standalone.songdo_runner import _output_path, register_images, score_saved


@pytest.mark.parametrize("path", ["../outside", "/outside", "C:/outside", "folder\\file", "file:stream"])
def test_synthetic_path_escapes_rejected_before_read(tmp_path, path):
    with pytest.raises(ValueError):
        safe_path(tmp_path, path)


def test_synthetic_expected_file_hash_size_and_no_overwrite(tmp_path):
    p = tmp_path/"safe.json"
    write_new(p, {"test": "synthetic", "z": 0})
    raw = p.read_bytes()
    meta = {"size_bytes": len(raw), "sha256": digest(raw)}
    assert read_expected(tmp_path, p.name, meta) == raw
    with pytest.raises(FileExistsError):
        write_new(p, {"overwrite": True})
    with pytest.raises(ValueError):
        read_expected(tmp_path, p.name, {**meta, "size_bytes": len(raw)+1})
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        read_expected(tmp_path, p.name, meta)


def test_synthetic_wrong_dataset_root_rejected(tmp_path):
    (tmp_path/"data/songdo").mkdir(parents=True)
    with pytest.raises(ValueError, match="protected ProgramData"):
        require_protected(tmp_path/"data/songdo")


def test_synthetic_reports_output_boundary(tmp_path):
    allowed = tmp_path/"reports/m4_standalone/run"
    assert _output_path(tmp_path, allowed) == allowed
    for p in (tmp_path, tmp_path/"reports/m4_standalone", tmp_path/"dataset/write"):
        with pytest.raises(ValueError):
            _output_path(tmp_path, p)


def test_synthetic_source_and_protocol_drift(tmp_path):
    (tmp_path/"example.py").write_bytes(b"value = 1\n")
    protocol = {"purpose": "synthetic"}
    state = {"protocol_sha256": digest(canonical(protocol)), "runtime": runtime(),
             "files": {"example.py": {"sha256": digest(b"value = 1\n")}}}
    verify_sources(tmp_path, state, protocol)
    with pytest.raises(ValueError, match="protocol"):
        verify_sources(tmp_path, state, {"purpose": "modified"})
    (tmp_path/"example.py").write_bytes(b"value = 2\n")
    with pytest.raises(ValueError, match="source/configuration drift"):
        verify_sources(tmp_path, state, protocol)


def test_synthetic_unexpected_runtime_source_rejected(tmp_path):
    (tmp_path/"example.py").write_bytes(b"pass\n")
    protocol = {"purpose": "synthetic"}
    state = {"protocol_sha256": digest(canonical(protocol)), "runtime": runtime(),
             "files": {"example.py": {"sha256": digest(b"pass\n")}}}
    (tmp_path/"injected.py").write_bytes(b"pass\n")
    with pytest.raises(ValueError, match="file set changed"):
        verify_sources(tmp_path, state, protocol)


def test_synthetic_canonical_order_deterministic():
    assert canonical({"b": .5, "a": 1}) == canonical({"a": 1, "b": .5})
    with pytest.raises(ValueError):
        canonical({"x": float("nan")})


def test_synthetic_image_pipeline_no_gcp_input_and_no_orb_fallback():
    assert list(inspect.signature(register_images).parameters) == ["source", "reference", "seed"]
    image = np.zeros((64, 64), dtype=np.uint8)
    row = register_images(image, image, seed=123)
    assert row["detector"] == "sift"
    assert row["matrix"] is None
    assert row["accepted_estimate"] is False
    assert row["failure_codes"] == ["MATCHING_NO_FEATURES"]


def test_synthetic_full_image_pipeline_known_translation():
    import cv2
    rng = np.random.default_rng(435)
    image = rng.integers(0, 256, (180, 220), dtype=np.uint8)
    destination = cv2.warpAffine(image, np.float64([[1, 0, 5], [0, 1, 3]]), (220, 180))
    row = register_images(image, destination, seed=123)
    assert row["estimate_status"] == "ESTIMATED"
    h = np.array(row["matrix"])
    h /= h[2, 2]
    assert h[:2, 2] == pytest.approx([5, 3], abs=.1)
    assert row["reliability"] == "RELIABLE"


def test_synthetic_scoring_rejects_wrong_estimate_pair(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        score_saved({"pair_id": "expected"}, {"pair_id": "other"}, tmp_path)


def test_synthetic_symlink_rejection_when_supported(tmp_path):
    p = tmp_path/"file.txt"
    p.write_text("synthetic")
    link = tmp_path/"redirect.txt"
    try:
        link.symlink_to(p)
    except OSError as exc:
        pytest.skip("symlink creation unavailable in normal token: " + str(exc.winerror))
    with pytest.raises(ValueError, match="reparse"):
        safe_path(tmp_path, link.name)
