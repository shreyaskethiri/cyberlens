"""M9 Full Video H.264/H.265 Pipeline, FastAPI Endpoints, CLI & M9StandaloneAdapter E2E Tests."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import av
from fastapi.testclient import TestClient
import numpy as np

from m9_standalone.api.app import app
from m9_standalone.cli import main as m9_cli_main
from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.core.validation import compute_file_sha256
from m9_standalone.integration import (
    M9FaceInput,
    M9RestorationConfig,
    M9StandaloneAdapter,
    M9StreamInput,
)
from m9_standalone.video.io import iter_decoded_frames, probe_video
from m9_standalone.video.processor import process_video_face_pipeline
from m9_standalone.video.samples import _draw_synthetic_face, ensure_sample_videos


def _write_h265_test_clip(path: Path, frames_bgr) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    with av.open(str(path), mode="w", format="mp4") as container:
        st = container.add_stream("libx265", rate=Fraction(12, 1))
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        st.options = {"crf": "20", "preset": "ultrafast", "x265-params": "log-level=error"}
        st.time_base = Fraction(1, 1000)
        for i, fr in enumerate(frames_bgr):
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            vf.pts = i * 83
            vf.time_base = Fraction(1, 1000)
            for p in st.encode(vf):
                container.mux(p)
        for p in st.encode():
            container.mux(p)
    return path


def test_h264_and_h265_pipeline_source_immutability_and_outputs(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    src_h264 = samples["cctv_face_normal"]
    meta_src = probe_video(src_h264)
    src_frames = [fr for _, _, fr in iter_decoded_frames(src_h264, meta_src, start_frame=0, end_frame=4)]
    src_h265 = _write_h265_test_clip(tmp_path / "h265_test.mp4", src_frames)

    sha_before_265 = compute_file_sha256(src_h265)
    out_dir = tmp_path / "pipeline_out"
    progress_updates = []
    res = process_video_face_pipeline(
        job_id="test_h265_e2e",
        input_path=src_h265,
        output_dir=out_dir,
        config=M9AnalysisConfig(
            restoration_mode="conservative",
            enable_multiframe_fusion=True,
            enable_temporal_smoothing=True,
            sample_stride=1,
        ),
        export_formats=["h264_mp4", "h265_mp4"],
        progress_cb=progress_updates.append,
    )
    assert any(update.get("stage") == "detection_alignment" and update.get("frames_done") == 5 and update.get("frames_total") == 5 for update in progress_updates)
    assert progress_updates[-1]["frames_done"] == progress_updates[-1]["frames_total"] == 5
    assert compute_file_sha256(src_h265) == sha_before_265
    assert res["manifest"]["source_evidence"]["source_unmodified"] is True
    assert res["manifest"]["biometric_identity_enabled"] is False
    assert len(res["observations"]) >= 1
    assert "multiframe_fused" in res["observations"][0]["alternatives"]
    assert (out_dir / "m9_manifest.json").is_file()
    assert (out_dir / "m9_frame_ledger.jsonl").is_file()
    assert (out_dir / "m9_observations.csv").is_file()
    assert (out_dir / "m9_annotated_h264_mp4.mp4").is_file()
    assert (out_dir / "m9_annotated_h265_mp4.mp4").is_file()


def test_m9_standalone_adapter_and_cli(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    adapter = M9StandaloneAdapter()
    caps = adapter.get_capabilities()
    assert caps["biometric_identity_enabled"] is False

    meta = probe_video(samples["cctv_face_normal"])
    fr0 = [fr for _, _, fr in iter_decoded_frames(samples["cctv_face_normal"], meta, start_frame=0, end_frame=0)][0]
    res_f = adapter.enhance_face(M9FaceInput(frame=fr0), M9RestorationConfig(restoration_mode="conservative"))
    assert len(res_f.observations) >= 1
    assert res_f.biometric_identity_enabled is False

    res_s = adapter.restore_stream(
        M9StreamInput(source_path=str(samples["cctv_face_normal"]), output_dir=str(tmp_path / "adapter_out"), start_frame=0, end_frame=3),
        M9RestorationConfig(restoration_mode="conservative"),
    )
    assert res_s.manifest["source_evidence"]["source_unmodified"] is True

    assert m9_cli_main(["verify-models", "--no-hash"]) == 0
    assert m9_cli_main(["runtime-status"]) == 0
    assert m9_cli_main(["probe", "--input", str(samples["cctv_face_normal"])]) == 0


def test_fastapi_endpoints_end_to_end():
    client = TestClient(app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["biometric_identity_enabled"] is False

    r_s = client.get("/api/samples")
    assert r_s.status_code == 200
    assert len(r_s.json()["samples"]) >= 4

    r_load = client.post("/api/samples/cctv_face_normal/load")
    assert r_load.status_code == 200
    vid = r_load.json()["video_id"]

    r_det = client.post("/api/video/detect-frame", json={"video_id": vid, "frame_index": 0, "detector_id": "yunet_2023mar"})
    assert r_det.status_code == 200
    assert len(r_det.json()["detections"]) >= 1

    r_rest = client.post("/api/face/restore-frame", json={"video_id": vid, "frame_index": 0, "config": {"restoration_mode": "conservative"}})
    assert r_rest.status_code == 200
    obs = r_rest.json()["observations"][0]
    assert "conservative" in obs["alternatives"]
    assert obs["alternatives"]["conservative"]["image_b64"].startswith("data:image/png;base64,")

    r_burst = client.post("/api/face/multiframe-burst", json={"video_id": vid, "frame_indices": [0, 1, 2, 3, 5, 6]})
    assert r_burst.status_code == 200
    assert len(r_burst.json()["observations"]) == 1
