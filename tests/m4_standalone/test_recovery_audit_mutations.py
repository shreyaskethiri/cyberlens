"""Disposable synthetic ledgers prove independent audits reject changed bytes."""
import hashlib
import json

import pytest

from reports.m4_standalone import audit_p4_v2_direct, audit_p5_v2_direct, audit_p6_saved_geometry


@pytest.mark.parametrize("module,folder", [
    (audit_p4_v2_direct, "P4_REACCEPTANCE_FINAL_v2"),
    (audit_p5_v2_direct, "P5_RECOVERY_FINAL_v2"),
    (audit_p6_saved_geometry, "P6_RECOVERY_FINAL_v2"),
])
def test_synthetic_recovery_audit_rejects_mutated_ledger(tmp_path, monkeypatch, module, folder):
    result = tmp_path / folder
    result.mkdir()
    original = b"{}\n"
    (result / "SUMMARY.json").write_text(json.dumps({"rows_sha256": hashlib.sha256(original).hexdigest()}))
    (result / "rows.jsonl").write_bytes(original)
    (result / "rows.jsonl").write_bytes(b'{"changed":true}\n')
    monkeypatch.setattr(module, "R", tmp_path)
    with pytest.raises(ValueError, match="ledger hash"):
        module.main()
