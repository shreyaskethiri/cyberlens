"""FastAPI Backend & E2E API tests for Standalone M6 (TestClient on port 8776 app)."""

from __future__ import annotations

from pathlib import Path
import time
import cv2
from fastapi.testclient import TestClient
import numpy as np

from m6_standalone.api.app import app
from m6_standalone.video.io import StreamingVideoWriter


client = TestClient(app)


def _create_sample_mp4(path: Path) -> Path:
    wr = StreamingVideoWriter(path, format_kind="h264_mp4", width=160, height=120, fps=25.0, bit_depth=8)
    for i in range(8):
        img = np.full((120, 160, 3), 200, dtype=np.uint8)
        cv2.putText(img, f"M6-{i:02d}", (18 + (i % 3), 72), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)
        wr.write_frame(cv2.GaussianBlur(img, (0, 0), 1.2))
    wr.close()
    return path


def test_api_health_operations_and_models():
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["module"] == "M6_DETAIL_RESTORATION"
    assert h["operations_count"] == 30
    assert h["models_count"] == 10

    ops = client.get("/api/operations").json()
    assert len(ops["operations"]) == 30
    assert len(ops["presets"]) >= 8

    models = client.get("/api/models").json()
    assert len(models["models"]) == 10
    assert all(m["verification"]["verified"] for m in models["models"])


def test_api_media_blur_psf_preview_multiframe_and_jobs_e2e(tmp_path: Path):
    vid = _create_sample_mp4(tmp_path / "m6_e2e_test.mp4")

    # 1. Open local clip + byte-range stream + single frame decode
    op = client.post("/api/media/open", json={"path": str(vid)}).json()
    mid = op["media_id"]
    assert op["metadata"]["frame_count"] == 8

    rng_resp = client.get(f"/api/media/{mid}/stream", headers={"Range": "bytes=0-1023"})
    assert rng_resp.status_code == 206
    assert "Content-Range" in rng_resp.headers

    fr_resp = client.get(f"/api/media/{mid}/frame/3")
    assert fr_resp.status_code == 200
    assert fr_resp.headers["X-Frame-Index"] == "3"

    # 2. Degradation analyzer + Blur & PSF visualize
    an = client.post("/api/analyze", json={"media_id": mid, "max_samples": 4}).json()
    assert "summary" in an and "recommendations" in an

    bl = client.post("/api/blur/estimate", json={"media_id": mid, "frame_index": 2}).json()
    assert bl["psf_visualization"]["psf_png_b64"].startswith("data:image/png;base64,")
    assert bl["psf_visualization"]["mtf_png_b64"].startswith("data:image/png;base64,")

    psf_vis = client.post("/api/psf/visualize", json={"blur_type": "motion", "kernel_size": 9, "motion_length": 7.0, "motion_angle_deg": 45.0}).json()
    assert psf_vis["kernel_size"][0] >= 9 and psf_vis["kernel_size"][0] == psf_vis["kernel_size"][1]

    # 3. Single frame preview (matching source_frame_index == 2) & 2x upscale
    pv = client.post(
        "/api/preview/frame",
        json={
            "media_id": mid,
            "frame_index": 2,
            "steps": [
                {"operation": "h26x_deblock", "params": {"strength": 0.5}},
                {"operation": "upscale_bicubic", "params": {"scale_factor": 2}},
            ],
        },
    ).json()
    assert pv["source_frame_index"] == 2
    assert pv["output_width"] == 320 and pv["output_height"] == 240
    assert pv["effective_tier"] == "evidentiary"

    # 4. Multi-frame lab endpoint
    mf = client.post(
        "/api/multiframe/inspect",
        json={"media_id": mid, "frame_index": 3, "window_radius": 2, "mode": "multiframe_sr", "scale_factor": 2},
    ).json()
    assert mf["source_frame_index"] == 3
    assert "support_map_png_b64" in mf and len(mf["contributors"]) >= 2

    # 5. Async Job submit -> poll -> manifest + artifact fetch
    jb = client.post(
        "/api/jobs",
        json={
            "media_id": mid,
            "execution_mode": "range_process",
            "start_frame": 0,
            "end_frame": 4,
            "export_formats": ["h264_mp4"],
            "steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.6}}],
        },
    ).json()
    jid = jb["job_id"]
    for _ in range(40):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.25)
    assert st["status"] == "COMPLETED"
    assert len(st["artifacts"]) >= 1
    man_resp = client.get(f"/api/jobs/{jid}/artifacts/manifest.json")
    assert man_resp.status_code == 200
    assert man_resp.json()["module"] == "M6_DETAIL_RESTORATION"
