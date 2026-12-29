"""Synthetic end-to-end manual M4 -> M5 -> M6 derivative continuity."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from forensic_workbench.adapters import full_video_adapter, m5_m9_adapter
from forensic_workbench.adapters.media_proxy import sha256_file


def test_synthetic_m4_m5_m6_uses_each_verified_lossless_parent(tmp_path, monkeypatch):
    source = tmp_path / "synthetic_h264.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "lavfi",
        "-i", "testsrc2=size=160x128:rate=12:duration=0.5", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True, capture_output=True, timeout=60)
    source_hash = sha256_file(source)
    monkeypatch.setenv("TSA_PROVIDER", "SIMULATED")
    monkeypatch.setattr(full_video_adapter, "_JOBS", tmp_path / "full_video_jobs")
    full_video_adapter._JOBS.mkdir()
    monkeypatch.setattr(m5_m9_adapter, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(m5_m9_adapter, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(
        intake_module, "create_lossless_working_copy",
        lambda path, evidence_id, **kwargs: create_lossless_working_copy(
            path, evidence_id, output_dir=tmp_path / "working", **kwargs,
        ),
    )
    plan = {"mode": "manual", "preset_name": "Synthetic Chain", "planned_steps": [
        {"module": "M4", "operation": "m4_stabilize", "params": {"playback_codec": "h264"}},
        {"module": "M5", "operation": "gamma", "params": {"gamma": 1.25, "luminance_only": True}},
        {"module": "M6", "operation": "edge_aware_sharpen", "params": {"amount": 0.4}},
    ]}
    result = m5_m9_adapter._execute_preprocess_plan({}, source, plan)

    assert result["eligible_for_detection"] is True
    assert [step["module"] for step in result["applied_operations"]] == ["M4", "M5", "M6"]
    assert result["skipped_operations"] == []
    assert result["frame_mapping_available"] is True
    assert sha256_file(source) == source_hash

    m4_job_dirs = [path for path in full_video_adapter._JOBS.iterdir() if path.is_dir()]
    assert len(m4_job_dirs) == 1
    m4_status = json.loads((m4_job_dirs[0] / "status.json").read_text(encoding="utf-8"))
    assert m4_status["status"] == "COMPLETE"
    m4_lossless = m4_job_dirs[0] / "derived" / "processing_lossless_ffv1.mkv"
    assert sha256_file(m4_lossless) == m4_status["lossless_sha256"]

    prep_roots = [path for path in (tmp_path / "artifacts").iterdir() if path.is_dir()]
    assert len(prep_roots) == 1
    m5_dir = prep_roots[0] / "stage_1_m5"
    m6_dir = prep_roots[0] / "stage_2_m6"
    m5_manifest = json.loads((m5_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
    m6_manifest = json.loads((m6_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m5_manifest["source_evidence"]["sha256_before"] == sha256_file(m4_lossless)
    m5_lossless = next(m5_dir.glob("*.mkv"))
    assert m6_manifest["input"]["sha256_before"] == sha256_file(m5_lossless)
    m6_lossless = next(m6_dir.glob("*.mkv"))
    assert any(a["path"] == str(m6_lossless) and a["usable_as_input"] for a in result["artifacts"])
