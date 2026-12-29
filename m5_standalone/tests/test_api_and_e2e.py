"""FastAPI standalone API & built React frontend static serving integration tests."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from m5_standalone.api.app import app
from m5_standalone.video.io import StreamingVideoWriter


def _build_temp_mp4(path: Path, frames: int = 8) -> Path:
    w = StreamingVideoWriter(path, format_kind="h264_mp4", width=96, height=64, fps=10.0, bit_depth=8)
    for i in range(frames):
        arr = np.full((64, 96, 3), 24 + i * 2, dtype=np.uint8)
        arr[15:45, 25:70] = 65
        w.write_frame(arr, pts_us=i * 100_000)
    w.close()
    return path


def test_api_full_lifecycle_preview_analyze_job_range_stream_and_ui(tmp_path: Path):
    client = TestClient(app)

    # 1. Health & UI root serving
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["operation_count"] >= 44

    root = client.get("/")
    assert root.status_code == 200
    assert "M5 Photometric Restoration" in root.text

    # 2. Operations, Presets, Models
    assert client.get("/api/operations").status_code == 200
    assert len(client.get("/api/presets").json()["presets"]) >= 7
    models_resp = client.get("/api/models").json()
    assert len(models_resp["models"]) == 6
    assert client.post("/api/models/zerodce_pp/verify").json()["verified"] is True

    # 3. Upload MP4 footage
    mp4_path = _build_temp_mp4(tmp_path / "api_clip.mp4", frames=8)
    with open(mp4_path, "rb") as fp:
        up = client.post("/api/videos/upload", files={"file": ("api_clip.mp4", fp, "video/mp4")})
    assert up.status_code == 200
    vid = up.json()["video_id"]

    # 4. Byte-range HTTP 206 stream & frame PNG
    rng_resp = client.get(f"/api/videos/{vid}/stream", headers={"Range": "bytes=0-1023"})
    assert rng_resp.status_code == 206
    assert "bytes 0-" in rng_resp.headers["content-range"]
    assert client.get(f"/api/videos/{vid}/frame/0").headers["content-type"] == "image/png"

    # 5. Auto-Analyze + Preview with Zero-DCE++ & ROI
    an = client.post(f"/api/videos/{vid}/analyze", json={"max_samples": 4, "allow_ai_recommendation": True})
    assert an.status_code == 200
    assert len(an.json()["recommendations"]["recommended_steps"]) >= 1

    prev = client.post(
        f"/api/videos/{vid}/preview",
        json={
            "frame_index": 2,
            "roi": [16, 12, 48, 36],
            "recipe": {
                "recipe_id": "test_ai_roi",
                "name": "AI ROI",
                "steps": [
                    {
                        "step_id": "s1",
                        "operation": "ai_lowlight_zerodce",
                        "enabled": True,
                        "params": {"strength": 0.9, "runtime": "openvino", "device": "cpu"},
                    }
                ],
            },
        },
    )
    assert prev.status_code == 200
    pdata = prev.json()
    assert pdata["effective_tier"] == "lead"
    assert client.get(pdata["enhanced_image_url"]).status_code == 200

    # 6. Background Job Execution + Manifest + Frame Ledger Download
    job = client.post(
        "/api/jobs",
        json={
            "video_id": vid,
            "mode": "range_process",
            "start_frame": 0,
            "end_frame": 4,
            "export_formats": ["h264_mp4"],
            "export_png_frames": True,
            "recipe": {
                "recipe_id": "ev_range",
                "name": "Evidentiary Range",
                "steps": [
                    {"step_id": "s1", "operation": "gamma", "enabled": True, "params": {"gamma": 1.45}},
                ],
            },
        },
    )
    assert job.status_code == 200
    jid = job.json()["job_id"]

    final_job = None
    for _ in range(40):
        jr = client.get(f"/api/jobs/{jid}").json()
        if jr["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            final_job = jr
            break
        time.sleep(0.15)
    assert final_job is not None and final_job["status"] == "COMPLETED"
    assert client.get(f"/api/jobs/{jid}/manifest").json()["authority_mode"] == "STANDALONE_DEVELOPMENT"
    assert client.get(f"/api/jobs/{jid}/download/frame_ledger.jsonl").status_code == 200
    assert client.get(f"/api/jobs/{jid}/download-png-zip").headers["content-type"] == "application/zip"
    assert client.get(f"/api/jobs/{jid}/stream", headers={"Range": "bytes=0-511"}).status_code == 206
