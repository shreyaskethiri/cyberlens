"""Synthetic-only tests for frozen P2.5 protocol construction and scoring."""

import json

import numpy as np
import pytest

from m4_standalone.evaluation import (
    EvaluationProtocolError,
    _aggregate,
    build_protocol_manifest,
    evaluate_case,
    load_protocol_manifest,
    main,
    materialize_case,
    _primary_result_line,
    _array_sha256,
    _make_case,
    write_protocol_manifest,
)
from m4_standalone.synthetic import SUPPORTED_TRANSFORMS


def test_synthetic_unit_protocol_freezes_case_hashes_without_running_estimators():
    manifest = build_protocol_manifest(seeds=(51,), conditions=("clean", "jpeg_q85"))
    assert manifest["purpose"] == "synthetic_unit_test_only"
    assert manifest["case_plan"]["case_count"] == 4
    assert manifest["case_plan"]["transform_family_counts_per_condition"] == {
        kind: int(kind in SUPPORTED_TRANSFORMS[:2]) for kind in SUPPORTED_TRANSFORMS
    }
    for row in manifest["cases"]:
        case, source, destination = materialize_case(row)
        assert source.shape == destination.shape == (*row["image_size_hw"], 3)
        assert case.ground_truth.source_space == "source"
        assert case.ground_truth.destination_space == "destination"
        assert row["source_image_sha256"]
        assert row["destination_image_sha256"]


def test_synthetic_protocol_materialization_rejects_modified_frozen_image_hash():
    manifest = build_protocol_manifest(seeds=(52,), conditions=("clean",))
    row = dict(manifest["cases"][0])
    row["destination_image_sha256"] = "0" * 64
    with pytest.raises(EvaluationProtocolError, match="destination image bytes differ"):
        materialize_case(row)


def test_synthetic_protocol_manifest_is_no_overwrite_and_digest_checked(tmp_path):
    path = tmp_path / "protocol.json"
    unit_manifest = build_protocol_manifest(seeds=(53,), conditions=("clean",))
    write_protocol_manifest(path, manifest=unit_manifest)
    with pytest.raises(EvaluationProtocolError, match="refusing to overwrite"):
        write_protocol_manifest(path, manifest=unit_manifest)
    with pytest.raises(EvaluationProtocolError, match="unit-test protocol"):
        load_protocol_manifest(path, verify_code_hashes=False)
    altered = json.loads(path.read_text(encoding="utf-8"))
    altered["cases"][0]["seed"] += 1
    path.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(EvaluationProtocolError, match="digest mismatch"):
        load_protocol_manifest(path, verify_code_hashes=False)


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_synthetic_end_to_end_case_reports_ground_truth_corner_error(detector):
    case, source, destination = materialize_case(
        build_protocol_manifest(seeds=(54,), conditions=("clean",))["cases"][0]
    )
    row = evaluate_case(case, source, destination, detector=detector, usac_seed=1081)
    assert row["detector"] == detector
    assert row["transform_direction"] == "forward_source_to_destination"
    assert row["coordinate_convention"] == "m4_integer_pixel_centers_y_down_v1"
    assert row["identity_baseline_corner_rms_px"] > 0.0
    assert row["feature_counts"]["source"] > 0
    assert row["feature_counts"]["destination"] > 0
    if row["corner_rms_px"] is not None:
        assert row["corner_rms_px"] >= 0.0
        assert row["estimate_status"] == "ESTIMATED"
        assert row["reliability_status"] in {"RELIABLE", "UNRELIABLE"}
        assert len(row["estimated_homography_matrix_float64_hex"]) == 3


def test_synthetic_evaluation_case_texture_and_observation_conditions_are_reproducible():
    first = _make_case(71, "projective", "noisy_sigma4")
    second = _make_case(71, "projective", "noisy_sigma4")
    _, source_a, destination_a = first
    _, source_b, destination_b = second
    assert _array_sha256(source_a) == _array_sha256(source_b)
    assert _array_sha256(destination_a) == _array_sha256(destination_b)
    clean_case, clean_source, clean_destination = _make_case(71, "projective", "clean")
    assert _array_sha256(source_a) != _array_sha256(clean_source)
    assert _array_sha256(destination_a) != _array_sha256(clean_destination)
    assert clean_case.ground_truth.source_space == "source"
    assert clean_case.ground_truth.destination_space == "destination"


def test_synthetic_aggregation_counts_missing_and_unreliable_cases_without_zero_error():
    rows = [
        {
            "detector": "sift", "condition": "clean", "corner_rms_px": 0.02,
            "reliability_status": "RELIABLE", "operational_failure": False,
            "accuracy_failure_over_1px": False, "strictly_better_than_identity": True,
            "usable_pipeline_better_than_identity": True,
        },
        {
            "detector": "sift", "condition": "clean", "corner_rms_px": None,
            "reliability_status": "UNRELIABLE", "operational_failure": True,
            "accuracy_failure_over_1px": True, "strictly_better_than_identity": False,
            "usable_pipeline_better_than_identity": False,
        },
    ]
    summary = _aggregate(rows, "sift", "clean")
    assert summary["attempted_pairs"] == 2
    assert summary["estimated_pairs"] == 1
    assert summary["missing_estimates"] == 1
    assert summary["median_corner_rms_px_estimates"] == 0.02
    assert summary["operational_failures_unreliable_or_over_1px_or_missing"] == 1
    assert summary["estimated_cases_not_better_than_identity"] == 0
    assert summary["all_estimated_cases_strictly_better_than_identity"]
    assert summary["operational_failure_rate"] == 0.5
    assert summary["approved_failure_rate_over_1px_or_missing"] == 0.5
    assert summary["p95_corner_rms_px_estimates"] == pytest.approx(0.02)
    assert not summary["condition_pass"]


def test_synthetic_final_cli_reports_primary_and_secondary_summary_without_stale_key(monkeypatch, capsys):
    monkeypatch.setattr(
        "m4_standalone.evaluation.run_final_evaluation",
        lambda *args, **kwargs: {
            "run_status": "COMPLETE",
            "overall_primary_acceptance_pass": True,
            "secondary_orb_diagnostic_conditions_meeting_same_metrics": 1,
            "secondary_orb_diagnostic_condition_count": 3,
        },
    )
    code = main([
        "run-final",
        "--protocol", "reports/m4_standalone/fake-protocol.json",
        "--results", "reports/m4_standalone/fake-results.jsonl",
        "--summary-json", "reports/m4_standalone/fake-summary.json",
        "--summary-md", "reports/m4_standalone/fake-summary.md",
        "--attempt-marker", "reports/m4_standalone/fake-marker.json",
    ])
    captured = capsys.readouterr()
    assert code == 0
    assert "PRIMARY_SIFT_ACCEPTANCE_PASS=True" in captured.out
    assert "ORB_DIAGNOSTIC_METRICS_PASS=1/3" in captured.out


def test_synthetic_summary_markdown_primary_result_uses_current_summary_schema():
    assert _primary_result_line({"overall_primary_acceptance_pass": True}).startswith(
        "**Primary SIFT acceptance result:** PASS"
    )
    assert _primary_result_line({"overall_primary_acceptance_pass": False}).startswith(
        "**Primary SIFT acceptance result:** NO-GO"
    )


def test_synthetic_miniature_run_final_writes_all_outputs_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    """Exercise the actual run-final artifact path with disposable unit seeds."""
    import hashlib
    import m4_standalone.evaluation as evaluation

    protocol = build_protocol_manifest(seeds=(201,), conditions=("clean", "noisy_sigma4", "jpeg_q85"))
    protocol_path = tmp_path / "mini-protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    paths = {
        "results_jsonl_path": tmp_path / "mini-results.jsonl",
        "summary_json_path": tmp_path / "mini-summary.json",
        "summary_markdown_path": tmp_path / "mini-summary.md",
        "attempt_marker_path": tmp_path / "mini-attempt.json",
    }
    monkeypatch.setattr(evaluation, "_assert_reports_path", lambda _path: None)
    monkeypatch.setattr(evaluation, "load_protocol_manifest", lambda _path: protocol)
    argv = [
        "run-final", "--protocol", str(protocol_path),
        "--results", str(paths["results_jsonl_path"]),
        "--summary-json", str(paths["summary_json_path"]),
        "--summary-md", str(paths["summary_markdown_path"]),
        "--attempt-marker", str(paths["attempt_marker_path"]),
    ]
    result_code = main(argv)
    first_output = capsys.readouterr().out
    summary = json.loads(paths["summary_json_path"].read_text(encoding="utf-8"))
    assert result_code == (0 if summary["overall_primary_acceptance_pass"] else 2)
    assert "RUN_STATUS=COMPLETE" in first_output
    assert paths["attempt_marker_path"].is_file()
    assert len(paths["results_jsonl_path"].read_text(encoding="utf-8").splitlines()) == 1 + 2 * len(protocol["cases"])
    assert "Primary SIFT acceptance result" in paths["summary_markdown_path"].read_text(encoding="utf-8")
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}

    rerun_code = main(argv)
    rerun_capture = capsys.readouterr()
    rerun_output = rerun_capture.out + rerun_capture.err
    assert rerun_code == 64
    assert "refusing to overwrite or rerun" in rerun_output
    assert before == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}


def test_synthetic_run_final_cli_rejects_missing_summary_fields_without_crashing(tmp_path, monkeypatch, capsys):
    import m4_standalone.evaluation as evaluation

    monkeypatch.setattr(evaluation, "_assert_reports_path", lambda _path: None)
    monkeypatch.setattr(evaluation, "run_final_evaluation", lambda *_args, **_kwargs: {})
    code = main([
        "run-final", "--protocol", str(tmp_path / "unused.json"),
        "--results", str(tmp_path / "results.jsonl"),
        "--summary-json", str(tmp_path / "summary.json"),
        "--summary-md", str(tmp_path / "summary.md"),
        "--attempt-marker", str(tmp_path / "marker.json"),
    ])
    captured = capsys.readouterr()
    assert code == 64
    assert "missing or has invalid field: run_status" in captured.err
