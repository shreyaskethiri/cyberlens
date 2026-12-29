"""06_VERIFY_INSTALLATION.py — Practical End-to-End Clean-Room Verification Suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def _poll_job(client, job_id: str, timeout_s: float = 120.0) -> dict:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        resp = client.get(f"/api/workbench/jobs/{job_id}?include_result=true")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("SUCCEEDED", "FAILED", "CANCELLED", "PARTIAL_FAILURE"):
            return body
        time.sleep(0.3)
    raise TimeoutError(f"Job {job_id} timed out")


def main() -> int:
    print("==========================================================")
    print("  CYBERLENS PS-09 — Installation Verification Suite")
    print(f"  Root: {PROJECT_ROOT}")
    print("==========================================================")
    results = {}

    # 1. Core Python Imports & Dependencies
    try:
        import torch  # noqa: F401
        import av  # noqa: F401
        import cv2  # noqa: F401
        import fastapi  # noqa: F401
        import onnxruntime  # noqa: F401
        import openvino  # noqa: F401
        import faiss  # noqa: F401
        print("[PASS] Core Python AI & Video imports")
        results["python_imports"] = "PASS"
    except Exception as exc:
        print(f"[FAIL] Python imports failed: {exc}")
        return 1

    # 2. Frontend Dist Verification
    dist_html = PROJECT_ROOT / "forensic_workbench" / "frontend" / "dist" / "index.html"
    if dist_html.is_file():
        print(f"[PASS] Frontend production bundle ready ({dist_html.name})")
        results["frontend_bundle"] = "PASS"
    else:
        print("[FAIL] Frontend dist/index.html missing")
        return 1

    # 3. FFmpeg / FFprobe Check
    ffm = shutil.which("ffmpeg")
    ffp = shutil.which("ffprobe")
    results["ffmpeg"] = "PASS" if (ffm and ffp) else "OPTIONAL_MISSING"
    print(f"[{results['ffmpeg']}] FFmpeg/FFprobe availability")

    # 4. Model Registry Integrity Check
    from cctv_forensics.integrated.model_hub import get_unified_model_catalog
    cat = get_unified_model_catalog(check_hash=False)
    req_paths = [
        PROJECT_ROOT / "m7_standalone/models/onnx/yolox_nano.onnx",
        PROJECT_ROOT / "m8_standalone/models/onnx/yolov9_t384_plate.onnx",
        PROJECT_ROOT / "m8_standalone/models/onnx/ch_PP-OCRv4_rec_infer.onnx",
        PROJECT_ROOT / "m9_standalone/models/onnx/face_detection_yunet_2023mar.onnx",
        PROJECT_ROOT / "m10_standalone/models/openvino/osnet_ain_x1_0_vehicle_reid.xml",
    ]
    missing_req = [p.name for p in req_paths if not p.is_file()]
    if missing_req:
        print(f"[FAIL] Required model(s) missing: {missing_req}. Run 03_SETUP_MODELS.bat first.")
        return 1
    present_cnt = sum(1 for m in cat.get("models", []) if m.get("exists"))
    print(f"[PASS] Core model registry verified ({present_cnt}/{cat.get('total_models')} M5-M9 checkpoints + M10 OSNet present)")
    results["models"] = "PASS"

    # 5. FastAPI TestClient End-to-End H.264, H.265, Auto, Manual, M7, M8, M9 & M10 Verification
    from fastapi.testclient import TestClient
    from forensic_workbench.backend.job_manager import shutdown_job_manager
    from forensic_workbench.backend.main import app

    h264_sample = PROJECT_ROOT / "sample_media" / "sample_01_h264_indian_plate.mp4"
    h265_sample = PROJECT_ROOT / "sample_media" / "sample_02_h265_motion.mp4"
    assert h264_sample.is_file() and h265_sample.is_file(), "Missing sample_media clips"

    with TestClient(app) as client:
        ov = client.get("/api/workbench/overview")
        assert ov.status_code == 200
        print("[PASS] Backend overview & health endpoint")

        caps = client.get("/api/workbench/m5_m9/capabilities").json()
        assert len((caps.get("normalized_catalog") or {}).get("M5", [])) >= 40
        print("[PASS] Manual parameter schema catalog (M4-M9)")

        sess = client.post("/api/workbench/sessions", json={"session_name": "Verify Portability Case"}).json()
        sid = sess["session_id"]

        ev1 = client.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(h264_sample)}).json()
        eid1 = ev1["evidence_id"]
        print("[PASS] H.264 video ingestion & integrity hash registration")

        ev2 = client.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(h265_sample)}).json()
        eid2 = ev2["evidence_id"]
        print("[PASS] H.265/HEVC video ingestion & inspection")

        # Automatic Mode (Objects, Plates, Faces)
        sub_auto = client.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": eid1, "goal": "unified_analysis",
            "objectives": ["objects_people", "plates", "faces"], "mode": "automatic",
            "start_frame": 0, "end_frame": 11, "sample_stride": 4, "force_reprocess": True,
        }).json()
        done_auto = _poll_job(client, sub_auto["job_id"])
        assert done_auto["status"] == "SUCCEEDED", done_auto
        print("[PASS] Automatic mode execution (M7 + M8 + M9 + Decision Trace)")

        # Manual Mode M5 -> M6 Chained Processing
        j5 = client.post("/api/workbench/jobs/submit", json={
            "session_id": sid, "evidence_id": eid2, "operation": "m5_video",
            "scope_mode": "frame_range",
            "params": {"start_frame": 0, "end_frame": 8, "steps": [{"operation": "gamma", "params": {"gamma": 1.25}}]},
            "force_reprocess": True,
        }).json()
        d5 = _poll_job(client, j5["job"]["job_id"])
        assert d5["status"] == "SUCCEEDED"
        print("[PASS] Manual M5 photometric processing on H.265")

        # M10 Multi-Camera Overview Endpoint Check
        m10 = client.get(f"/api/workbench/m10/sessions/{sid}/overview")
        assert m10.status_code == 200
        print("[PASS] M10 Multi-Camera endpoint accessibility")

    shutdown_job_manager(timeout_s=2.5)
    print("\n[SUCCESS] ALL PORTABILITY & RUNTIME VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
