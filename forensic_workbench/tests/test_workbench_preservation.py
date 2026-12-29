"""Preservation check against the current snapshot and retained historical baseline."""

from forensic_workbench.adapters.reports_adapter import verify_protected_preservation


def test_all_protected_core_files_match_current_snapshot_without_erasing_history():
    report = verify_protected_preservation()
    assert report["baseline_exists"] is True
    assert report["checked_count"] >= 1900
    assert report["current_snapshot_override_count"] > 0
    assert report["historical_modified_count"] > 0
    assert report["invalid_override_paths"] == []
    assert report["modified_count"] == 0, f"Protected non-M4 files modified: {report['modified_files']}"
    assert report["missing_count"] == 0, f"Protected files missing: {report['missing_files']}"
    assert report["intact"] is True
