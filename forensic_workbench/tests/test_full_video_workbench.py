"""Actual local workbench job runs every frame through M1/M2/M3/M4."""

import json
from concurrent.futures import Future
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from forensic_workbench.adapters import m1_adapter  # establish isolated workbench defaults
from cctv_forensics.m1_ingest import intake as intake_module
from cctv_forensics.m1_ingest.normalizer import create_lossless_working_copy
from forensic_workbench.adapters import full_video_adapter as jobs
from forensic_workbench.adapters.media_proxy import sha256_file


@pytest.mark.parametrize("source_codec,playback_codec", [("libx264", "h264"), ("libx265", "h265")],
                         ids=["synthetic-h264", "synthetic-h265"])
def test_synthetic_workbench_complete_video_job(tmp_path, monkeypatch, source_codec, playback_codec):
    source = tmp_path / "synthetic_input.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=160x128:rate=12:duration=0.5", "-an",
        "-c:v", source_codec, "-pix_fmt", "yuv420p", "-y", str(source),
    ], check=True, capture_output=True, timeout=60)
    original = sha256_file(source)
    monkeypatch.setenv("TSA_PROVIDER", "SIMULATED")
    monkeypatch.setattr(jobs, "_JOBS", tmp_path / "full_video_jobs")
    jobs._JOBS.mkdir()
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(intake_module, "create_lossless_working_copy",
                        lambda path, evidence_id, **kwargs: create_lossless_working_copy(
                            path, evidence_id, output_dir=tmp_path / "working", **kwargs))

    started = jobs.start_full_video_job(source, original, codec=playback_codec,
                                        clahe_gamma=playback_codec == "h264",
                                        subject_roi=[20, 20, 64, 48])
    for _ in range(120):
        result = jobs.get_full_video_job(started["job_id"])
        if result["status"] in {"COMPLETE", "FAILED", "INTERRUPTED"}:
            break
        time.sleep(.25)
    assert result["status"] == "COMPLETE", result
    assert result["frame_count"] == 6
    assert result["verification"]["status"] == "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
    assert result["timestamp_verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert result["subject_lock"]["accepted_count"] >= 1
    assert result["subject_lock_lossless_url"].endswith("subject_locked_ffv1.mkv")
    assert result["interlace"]["mode"] == "PROGRESSIVE_UNCHANGED"
    assert result["stage_elapsed_seconds"]["frame_processing"] >= 0
    assert result["common_valid_crop"]["policy"] == "LARGEST_FULLY_VALID_RECTANGLE_NO_ZOOM"
    assert 0 <= result["common_valid_crop"]["retained_fraction"] <= 1
    frame, mask_png = jobs.inspect_full_video_frame(started["job_id"], 0)
    assert frame["index"] == 0 and mask_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert jobs.list_full_video_jobs()[0]["job_id"] == started["job_id"]
    with pytest.raises(ValueError, match="valid frame index"):
        jobs.inspect_full_video_frame(started["job_id"], 999)
    assert Path(tmp_path / "full_video_jobs" / started["job_id"] / "derived" / result["playback_file"]).is_file()
    # The manual M4 stage must consume the verified FFV1 derivative, never
    # mistake the viewing MP4 URL for a local path or silently use the source.
    from forensic_workbench.adapters import m5_m9_adapter
    monkeypatch.setattr(m5_m9_adapter, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(m5_m9_adapter, "ARTIFACTS_DIR", tmp_path / "preprocess_artifacts")
    monkeypatch.setattr(jobs, "start_full_video_job", lambda *_a, **_k: started)
    chained = m5_m9_adapter._execute_preprocess_plan(
        {}, source,
        {"planned_steps": [{"module": "M4", "operation": "m4_stabilize", "params": {"playback_codec": playback_codec}}],
         "meta": SimpleNamespace(frame_count=6)},
    )
    lossless = tmp_path / "full_video_jobs" / started["job_id"] / "derived" / "processing_lossless_ffv1.mkv"
    assert chained["eligible_for_detection"] is True
    assert any(a["path"] == str(lossless) and a["usable_as_input"] is True for a in chained["artifacts"])
    assert sha256_file(lossless) == result["lossless_sha256"]
    assert sha256_file(source) == original


def test_workbench_job_rejects_changed_source_before_queuing(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_JOBS", tmp_path / "jobs")
    jobs._JOBS.mkdir()
    source = tmp_path / "synthetic.mp4"
    source.write_bytes(b"not a real mp4")
    with pytest.raises(ValueError, match="changed"):
        jobs.start_full_video_job(source, "0" * 64, codec="h264", clahe_gamma=False)
    assert list(jobs._JOBS.iterdir()) == []


def test_interrupted_job_is_not_reported_running_after_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_JOBS", tmp_path)
    job_id = "b" * 32
    directory = tmp_path / job_id
    directory.mkdir()
    jobs._write_status(directory, {"job_id": job_id, "status": "RUNNING"})
    assert jobs.get_full_video_job(job_id)["status"] == "INTERRUPTED"


def test_queued_job_cancellation_retains_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_JOBS", tmp_path)
    monkeypatch.setattr(jobs, "_FUTURES", {})
    monkeypatch.setattr(jobs, "_CANCEL", {})
    job_id = "d" * 32
    directory = tmp_path / job_id
    directory.mkdir()
    jobs._write_status(directory, {"job_id": job_id, "status": "QUEUED"})
    future = Future()
    event = threading.Event()
    jobs._FUTURES[job_id] = future
    jobs._CANCEL[job_id] = event
    result = jobs.cancel_full_video_job(job_id)
    assert result["status"] == "CANCELLED"
    assert event.is_set() and future.cancelled()
    assert directory.is_dir()
    assert jobs.get_full_video_job(job_id)["status"] == "CANCELLED"


def test_transient_windows_status_replacement_read_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_JOBS", tmp_path)
    job_id = "c" * 32
    directory = tmp_path / job_id
    directory.mkdir()
    jobs._write_status(directory, {"job_id": job_id, "status": "FAILED"})
    original = Path.read_text
    reads = 0

    def intermittent_read(path, *args, **kwargs):
        nonlocal reads
        if path == directory / "status.json" and reads == 0:
            reads += 1
            raise PermissionError("synthetic atomic replacement race")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", intermittent_read)
    assert jobs.get_full_video_job(job_id)["status"] == "FAILED"
    assert reads == 1


def test_synthetic_transient_windows_status_write_is_retried(tmp_path, monkeypatch):
    original = Path.replace
    attempts = 0

    def intermittent_replace(path, target):
        nonlocal attempts
        if path.name.startswith("status.") and attempts == 0:
            attempts += 1
            raise PermissionError("synthetic Windows sharing conflict")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", intermittent_replace)
    jobs._write_status(tmp_path, {"status": "RUNNING"})
    assert attempts == 1
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "RUNNING"


def test_full_video_http_routes_use_imported_evidence_identity(monkeypatch, tmp_path):
    from forensic_workbench.backend import main
    from forensic_workbench.tests.test_workbench_backend import client

    source = tmp_path / "synthetic_import.mp4"
    source.write_bytes(b"synthetic fixture")
    digest = sha256_file(source)
    monkeypatch.setattr(main, "get_evidence", lambda session, evidence: {
        "source_path": str(source), "sha256": digest,
    } if (session, evidence) == ("session", "evidence") else (_ for _ in ()).throw(KeyError("unknown")))
    observed = {}

    def fake_start(path, expected, *, codec, clahe_gamma, infer_foreground, osd_roi,
                   allow_high_bit_depth_downconversion, subject_roi,
                   lens_calibration, rolling_shutter_calibration, interlace_mode,
                   interpolated_view_filter):
        observed.update(path=path, expected=expected, codec=codec, clahe_gamma=clahe_gamma,
                        infer_foreground=infer_foreground, osd_roi=osd_roi,
                        allow_high_bit_depth_downconversion=allow_high_bit_depth_downconversion,
                        subject_roi=subject_roi, lens_calibration=lens_calibration,
                        rolling_shutter_calibration=rolling_shutter_calibration,
                        interlace_mode=interlace_mode,
                        interpolated_view_filter=interpolated_view_filter)
        return {"job_id": "a" * 32, "status": "QUEUED"}

    monkeypatch.setattr(main, "start_full_video_job", fake_start)
    monkeypatch.setattr(main, "get_full_video_job", lambda job_id: {
        "job_id": job_id, "status": "RUNNING",
    })
    monkeypatch.setattr(main, "cancel_full_video_job", lambda job_id: {
        "job_id": job_id, "status": "CANCEL_REQUESTED",
    })
    monkeypatch.setattr(main, "list_full_video_jobs", lambda: [
        {"job_id": "a" * 32, "status": "COMPLETE"},
    ])
    monkeypatch.setattr(main, "inspect_full_video_frame", lambda job_id, index: (
        {"index": index, "action": "WARPED_ONCE"}, b"\x89PNG\r\n\x1a\n",
    ))
    response = client.post("/api/workbench/m4/full-video/jobs", json={
        "session_id": "session", "evidence_id": "evidence",
        "playback_codec": "h265", "clahe_gamma": True,
    })
    assert response.status_code == 200
    assert observed == {"path": source, "expected": digest,
                        "codec": "h265", "clahe_gamma": True,
                        "infer_foreground": False, "osd_roi": None,
                        "allow_high_bit_depth_downconversion": False,
                        "subject_roi": None, "lens_calibration": None,
                        "rolling_shutter_calibration": None, "interlace_mode": "auto",
                        "interpolated_view_filter": None}
    assert client.get("/api/workbench/m4/full-video/jobs/" + "a" * 32).json()["status"] == "RUNNING"
    assert client.post("/api/workbench/m4/full-video/jobs/" + "a" * 32 + "/cancel").json()["status"] == "CANCEL_REQUESTED"
    assert client.get("/api/workbench/m4/full-video/jobs").json()["jobs"][0]["status"] == "COMPLETE"
    frame_url = "/api/workbench/m4/full-video/jobs/" + "a" * 32 + "/frames/0"
    assert client.get(frame_url).json()["frame"]["action"] == "WARPED_ONCE"
    assert client.get(frame_url + "/mask.png").headers["content-type"] == "image/png"
    denied = client.post("/api/workbench/m4/full-video/jobs", json={
        "session_id": "session", "evidence_id": "other", "playback_codec": "h264",
    })
    assert denied.status_code == 400
