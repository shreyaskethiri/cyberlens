from __future__ import annotations

from pathlib import Path
import time
from fastapi.testclient import TestClient
import pytest

from m7_standalone.api.app import app
from m7_standalone.core.validation import compute_file_sha256
from m7_standalone.integration import M7DetectionConfig, M7FrameInput, M7StandaloneAdapter, M7StreamInput
from m7_standalone.video.io import decode_single_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
LOREX_MP4 = REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4"


def test_m7_adapter_contract_frame_and_stream(tmp_path: Path) -> None:
    if not LOREX_MP4.is_file():
        pytest.skip("Lorex video missing")
    adapter = M7StandaloneAdapter()
    caps = adapter.get_capabilities()
    assert caps["module"] == "M7_OBJECT_DETECTION_AND_TRACKING"
    assert "yolox_s" in caps["models"]

    arr, pts_us, meta = decode_single_frame(LOREX_MP4, 120)
    res_f = adapter.analyze_frame(
        M7FrameInput(frame=arr, frame_index=120, pts_us=pts_us, bit_depth=meta.bit_depth),
        M7DetectionConfig(model_id="yolox_s", runtime="onnxruntime", conf_threshold=0.25),
    )
    assert len(res_f.detections) >= 1

    before_sha = compute_file_sha256(LOREX_MP4)
    res_v = adapter.process_video_stream(
        M7StreamInput(
            source_path=str(LOREX_MP4),
            output_dir=str(tmp_path / "m7_stream_out"),
            start_frame=115,
            end_frame=125,
            export_formats=["h264_mp4"],
        ),
        M7DetectionConfig(model_id="yolox_nano", runtime="openvino", tracker_type="bytetrack", motion_method="mog2"),
    )
    after_sha = compute_file_sha256(LOREX_MP4)
    assert before_sha == after_sha
    assert res_v.manifest["source_evidence"]["source_unmodified"] is True
    assert res_v.manifest["frame_coverage"]["examined_frame_count"] == 11
    assert any(a["role"] == "ANNOTATED_H264_MP4" and a["size_bytes"] > 1000 for a in res_v.artifacts)


def test_m7_fastapi_e2e_workflow(tmp_path: Path) -> None:
    if not LOREX_MP4.is_file():
        pytest.skip("Lorex video missing")
    client = TestClient(app)

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["models_verified"] == 4

    r_c = client.get("/api/capabilities")
    assert r_c.status_code == 200
    assert len(r_c.json()["presets"]) >= 4

    r_reg = client.post("/api/media/register-path", json={"path": str(LOREX_MP4), "label": "lorex_test"})
    assert r_reg.status_code == 200
    mid = r_reg.json()["media_id"]

    r_fr = client.get(f"/api/media/{mid}/frame/120?format=png")
    assert r_fr.status_code == 200 and r_fr.headers["content-type"].startswith("image/png")

    r_an = client.post(
        "/api/analyze/frame",
        json={"media_id": mid, "frame_index": 120, "config": {"model_id": "yolox_s", "runtime": "onnxruntime", "conf_threshold": 0.25}},
    )
    assert r_an.status_code == 200
    assert len(r_an.json()["detections"]) >= 1

    # Submit short real video job (frames 115..124) with H.264 output
    r_sub = client.post(
        "/api/jobs/submit",
        json={
            "media_id": mid,
            "start_frame": 115,
            "end_frame": 124,
            "export_formats": ["h264_mp4"],
            "config": {"model_id": "yolox_nano", "runtime": "openvino", "tracker_type": "bytetrack", "motion_method": "frame_diff"},
        },
    )
    assert r_sub.status_code == 200
    jid = r_sub.json()["job_id"]

    status = None
    for _ in range(120):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            status = st
            break
        time.sleep(0.25)
    assert status is not None and status["status"] == "completed", f"Job failed: {status}"

    res = client.get(f"/api/jobs/{jid}/result").json()
    assert res["coverage"]["examined_frame_count"] == 10
    assert res["manifest"]["source_evidence"]["source_unmodified"] is True

    mp4_art = next(a for a in res["artifacts"] if a["role"] == "ANNOTATED_H264_MP4")
    fname = Path(mp4_art["path"]).name
    r_rng = client.get(f"/api/jobs/{jid}/artifacts/{fname}", headers={"Range": "bytes=0-1023"})
    assert r_rng.status_code in (200, 206)
    assert len(r_rng.content) > 0
