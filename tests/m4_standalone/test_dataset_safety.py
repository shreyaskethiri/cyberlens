"""Synthetic tests for the standalone M4 dataset write boundary."""

import hashlib
from pathlib import Path

import pytest

import m4_standalone.benchmark_runner as benchmark_runner
import m4_standalone.dataset_safety as safety_module
from m4_standalone.dataset_safety import (
    DatasetPolicyError,
    create_dataset_inventory,
    ensure_output_outside_dataset,
    open_experiment_output,
    verify_dataset_for_run,
    verify_dataset_inventory,
    verify_sha256sums,
)
from m4_standalone.benchmark_runner import run_songdo_benchmark


def test_synthetic_dataset_write_inside_source_is_prevented(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    target = dataset / "experiment" / "result.bin"
    with pytest.raises(DatasetPolicyError, match="outside the source dataset"):
        open_experiment_output(dataset, target)
    assert not target.exists()


def test_synthetic_output_outside_source_is_allowed(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    output = tmp_path / "m4-output" / "result.bin"
    with open_experiment_output(dataset, output) as stream:
        stream.write(b"synthetic output")
    assert output.read_bytes() == b"synthetic output"


def test_synthetic_existing_symlink_into_source_is_rejected(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    link = tmp_path / "redirect"
    try:
        link.symlink_to(dataset, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable in this environment")
    with pytest.raises(DatasetPolicyError):
        ensure_output_outside_dataset(dataset, link / "forbidden.bin")


def test_synthetic_sha256_manifest_detects_match_and_tamper(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    payload = dataset / "sample.dat"
    payload.write_bytes(b"synthetic baseline")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    sums = dataset / "SHA256SUMS"
    sums.write_text(f"{digest}  sample.dat\n", encoding="utf-8")
    assert verify_sha256sums(dataset)[0]["matches"] is True
    payload.write_bytes(b"synthetic changed")
    assert verify_sha256sums(dataset)[0]["matches"] is False


def test_synthetic_sha256_manifest_rejects_path_traversal(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    (dataset / "SHA256SUMS").write_text(f"{'0' * 64}  ../outside\n", encoding="utf-8")
    with pytest.raises(DatasetPolicyError, match="invalid checksum entry"):
        verify_sha256sums(dataset)


def test_synthetic_run_preflight_fails_closed_on_changed_dataset_file(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    payload = dataset / "sample.dat"
    payload.write_bytes(b"synthetic original")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (dataset / "SHA256SUMS").write_text(f"{digest}  sample.dat\n", encoding="utf-8")
    assert len(verify_dataset_for_run(dataset)) == 1
    payload.write_bytes(b"synthetic modified")
    with pytest.raises(DatasetPolicyError, match="dataset checksum mismatch"):
        verify_dataset_for_run(dataset)


def test_synthetic_full_inventory_records_and_verifies_every_file(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    (dataset / "nested").mkdir()
    (dataset / "alpha.bin").write_bytes(b"synthetic alpha")
    (dataset / "nested" / "beta.bin").write_bytes(b"synthetic beta")
    manifest = tmp_path / "inventory.json"
    result = create_dataset_inventory(dataset, manifest)
    assert result["file_count"] == 2
    assert result["excluded_paths"] == []
    assert verify_dataset_inventory(dataset, manifest) == {"file_count": 2, "verified": True}


def test_synthetic_full_inventory_fails_for_added_file_and_never_overwrites(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    (dataset / "alpha.bin").write_bytes(b"synthetic alpha")
    manifest = tmp_path / "inventory.json"
    create_dataset_inventory(dataset, manifest)
    with pytest.raises(FileExistsError):
        create_dataset_inventory(dataset, manifest)
    (dataset / "extra.bin").write_bytes(b"synthetic extra")
    with pytest.raises(DatasetPolicyError, match="file set differs"):
        verify_dataset_inventory(dataset, manifest)


def test_synthetic_songdo_run_defaults_to_full_inventory(tmp_path, monkeypatch):
    project = tmp_path / "project"
    dataset = project / "m4_datasets" / "tools" / "stabilo-benchmark" / "data" / "songdo"
    dataset.mkdir(parents=True)
    (dataset / "frame.bin").write_bytes(b"synthetic frame")
    report_dir = project / "reports" / "m4_standalone"
    report_dir.mkdir(parents=True)
    manifest = report_dir / "songdo_sha256_inventory.json"
    create_dataset_inventory(dataset, manifest)
    monkeypatch.setattr(safety_module, "__file__", str(project / "m4_standalone" / "dataset_safety.py"))
    assert verify_dataset_for_run(dataset) == {"file_count": 1, "verified": True}


def test_synthetic_songdo_benchmark_preflights_full_inventory_before_callback(tmp_path, monkeypatch):
    project = tmp_path / "project"
    dataset = project / "protected" / "M4" / "data" / "songdo"
    dataset.mkdir(parents=True)
    monkeypatch.setattr(benchmark_runner, "PROTECTED_SONGDO_ROOT", dataset)
    payload = dataset / "frame.bin"
    payload.write_bytes(b"synthetic frame")
    report_dir = project / "reports" / "m4_standalone"
    report_dir.mkdir(parents=True)
    manifest = report_dir / "songdo_sha256_inventory.json"
    create_dataset_inventory(dataset, manifest)
    monkeypatch.setattr(safety_module, "__file__", str(project / "m4_standalone" / "dataset_safety.py"))

    events = []
    original_verify = safety_module.verify_dataset_for_run

    def record_preflight(root):
        events.append("preflight-start")
        result = original_verify(root)
        events.append("preflight-complete")
        return result

    monkeypatch.setattr("m4_standalone.benchmark_runner.verify_dataset_for_run", record_preflight)

    def benchmark(root):
        events.append("benchmark-entered")
        return (root / "frame.bin").read_bytes()

    assert run_songdo_benchmark(dataset, benchmark) == b"synthetic frame"
    assert events == ["preflight-start", "preflight-complete", "benchmark-entered"]


def test_synthetic_songdo_benchmark_does_not_enter_callback_when_preflight_fails(tmp_path, monkeypatch):
    project = tmp_path / "project"
    dataset = project / "protected" / "M4" / "data" / "songdo"
    dataset.mkdir(parents=True)
    monkeypatch.setattr(benchmark_runner, "PROTECTED_SONGDO_ROOT", dataset)
    (dataset / "frame.bin").write_bytes(b"synthetic original")
    report_dir = project / "reports" / "m4_standalone"
    report_dir.mkdir(parents=True)
    manifest = report_dir / "songdo_sha256_inventory.json"
    create_dataset_inventory(dataset, manifest)
    monkeypatch.setattr(safety_module, "__file__", str(project / "m4_standalone" / "dataset_safety.py"))
    (dataset / "frame.bin").write_bytes(b"synthetic altered")
    entered = False

    def benchmark(_root):
        nonlocal entered
        entered = True

    with pytest.raises(DatasetPolicyError, match="inventory mismatch"):
        run_songdo_benchmark(dataset, benchmark)
    assert entered is False


def test_synthetic_songdo_benchmark_rejects_noncanonical_root_before_callback(tmp_path):
    dataset = tmp_path / "not-songdo"
    dataset.mkdir()
    entered = False

    def benchmark(_root):
        nonlocal entered
        entered = True

    with pytest.raises(DatasetPolicyError, match="canonical data/songdo"):
        run_songdo_benchmark(dataset, benchmark)
    assert entered is False


def test_synthetic_songdo_benchmark_rejects_original_source_even_when_canonical(tmp_path, monkeypatch):
    project = tmp_path / "project"
    protected = project / "protected" / "M4" / "data" / "songdo"
    original = project / "m4_datasets" / "tools" / "stabilo-benchmark" / "data" / "songdo"
    protected.mkdir(parents=True)
    original.mkdir(parents=True)
    monkeypatch.setattr(benchmark_runner, "PROTECTED_SONGDO_ROOT", protected)
    entered = False

    def benchmark(_root):
        nonlocal entered
        entered = True

    with pytest.raises(DatasetPolicyError, match="protected ProgramData copy"):
        run_songdo_benchmark(original, benchmark)
    assert entered is False


def test_synthetic_full_inventory_rejects_exclusions(tmp_path):
    dataset = tmp_path / "synthetic-source"
    dataset.mkdir()
    (dataset / "sample.bin").write_bytes(b"synthetic sample")
    manifest = tmp_path / "inventory.json"
    create_dataset_inventory(dataset, manifest)
    content = __import__("json").loads(manifest.read_text(encoding="utf-8"))
    content["excluded_paths"] = ["sample.bin"]
    manifest.write_text(__import__("json").dumps(content), encoding="utf-8")
    with pytest.raises(DatasetPolicyError, match="exclusions are not permitted"):
        verify_dataset_inventory(dataset, manifest)
