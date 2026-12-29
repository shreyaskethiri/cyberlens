from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import time
import av
import cv2
from fastapi.testclient import TestClient
import numpy as np

from m8_standalone.api.app import app
from m8_standalone.core.validation import compute_file_sha256


def _write_synthetic_alpr_mp4(path: Path, plate_text: str = "KA09Z4812", num_frames: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    with av.open(str(path), mode="w", format="mp4") as cont:
        st = cont.add_stream("libx264", rate=Fraction(15, 1))
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        st.time_base = Fraction(1, 15000)
        for fi in range(num_frames):
            img = np.full((h, w, 3), 115, dtype=np.uint8)
            # Car rear + sharp license plate cleanly centered
            dx = fi * 4
            cv2.rectangle(img, (150 + dx, 80), (480 + dx, 290), (50, 55, 62), -1)
            cv2.rectangle(img, (150 + dx, 80), (480 + dx, 290), (160, 160, 165), 2)
            px1, py1, px2, py2 = 225 + dx, 200, 415 + dx, 252
            cv2.rectangle(img, (px1, py1), (px2, py2), (240, 240, 240), -1)
            cv2.rectangle(img, (px1, py1), (px2, py2), (25, 25, 25), 2)
            cv2.putText(img, plate_text, (px1 + 10, py2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (20, 20, 20), 2, cv2.LINE_AA)
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            vf.pts = fi * 1000
            vf.time_base = Fraction(1, 15000)
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return path


def test_m8_fastapi_complete_workflow(tmp_path: Path) -> None:
    vid = _write_synthetic_alpr_mp4(tmp_path / "alpr_test.mp4", "KA09Z4812", num_frames=6)
    sha_orig = compute_file_sha256(vid)
    client = TestClient(app)

    assert client.get("/api/health").json()["models_verified"] == 6
    assert len(client.get("/api/capabilities").json()["presets"]) >= 4

    r_reg = client.post("/api/media/register-path", json={"path": str(vid), "label": "synthetic_ka09"})
    assert r_reg.status_code == 200
    mid = r_reg.json()["media_id"]

    # Frame analysis with dual OCR + restoration comparison
    r_f = client.post(
        "/api/analyze/frame",
        json={
            "media_id": mid,
            "frame_index": 2,
            "config": {"detector_id": "yolov9_t384_plate", "detector_runtime": "onnxruntime", "ocr_engine": "ppocr_v4_rec", "use_dual_ocr": True},
        },
    )
    assert r_f.status_code == 200
    obs_list = r_f.json()["observations"]
    assert len(obs_list) >= 1
    assert "KA09Z4812" in obs_list[0]["candidates"][0]["text"]

    # Submit async multi-frame burst job
    r_sub = client.post(
        "/api/jobs/submit",
        json={
            "media_id": mid,
            "start_frame": 0,
            "end_frame": 5,
            "export_formats": ["h264_mp4"],
            "config": {"detector_id": "yolov9_t384_plate", "ocr_engine": "ppocr_v4_rec", "enable_multiframe_fusion": True},
        },
    )
    assert r_sub.status_code == 200
    jid = r_sub.json()["job_id"]

    st = None
    for _ in range(120):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.25)
    assert st and st["status"] == "completed", f"Job failed: {st}"

    res = client.get(f"/api/jobs/{jid}/result").json()
    assert res["manifest"]["source_evidence"]["source_unmodified"] is True
    assert compute_file_sha256(vid) == sha_orig
    assert len(res["observations"]) >= 1
    obs = res["observations"][0]
    assert obs["candidates"][0]["text"] == "KA09Z4812"

    # Separate non-destructive operator confirmation review
    r_rev = client.post(
        f"/api/jobs/{jid}/review",
        json={
            "plate_observation_id": obs["plate_observation_id"],
            "edited_text": "KA09Z4812",
            "review_note": "Verified visually against clear single-frame crop.",
            "human_confirmed": True,
        },
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["observation"]["operator_review"]["human_confirmed"] is True

    # Verify HTTP Range artifact streaming
    mp4_art = next(a for a in res["artifacts"] if a["role"] == "ANNOTATED_H264_MP4")
    r_rng = client.get(f"/api/jobs/{jid}/artifacts/{Path(mp4_art['path']).name}", headers={"Range": "bytes=0-1023"})
    assert r_rng.status_code in (200, 206)
