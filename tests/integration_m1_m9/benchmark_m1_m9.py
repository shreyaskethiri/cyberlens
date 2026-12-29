"""Reproducible M1-M9 End-to-End Performance Benchmark & Genuine Demo Artifact Generator."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import time

os.environ.setdefault("JWT_SECRET", "benchmark-only-secret-for-cctv-forensics-0001")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("ALLOW_HS256_JWT", "true")
os.environ.setdefault("ALLOW_DETERMINISTIC_SIGNER_FALLBACK", "true")

import av
import cv2
import numpy as np
import psutil
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cctv_forensics.database.models import Base
from cctv_forensics.integrated import (
    IntegratedWorkflowConfig,
    WorkflowId,
    execute_integrated_workflow,
    ingest_and_register_once,
    unload_all_model_caches,
)
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.shared.config import settings


def _make_demo_clip(path: Path, *, codec: str = "libx264", num_frames: int = 8) -> Path:
    w, h = 480, 320
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="mp4") as cont:
        st = cont.add_stream(codec, rate=25)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        st.options = (
            {"crf": "18", "preset": "fast", "x265-params": "pools=none:frame-threads=1:log-level=error"}
            if codec == "libx265"
            else {"crf": "18", "preset": "fast"}
        )
        canvas = np.zeros((h + 40, w + 40, 3), dtype=np.uint8)
        rng = np.random.default_rng(2026)
        canvas[:, :] = (28, 34, 42)
        for _ in range(120):
            x, y = int(rng.integers(10, w + 30)), int(rng.integers(10, h + 30))
            cv2.circle(canvas, (x, y), int(rng.integers(3, 12)), tuple(int(c) for c in rng.integers(70, 225, size=3)), -1)
        # Synthetic vehicle + readable plate + face-like region
        cv2.rectangle(canvas, (150, 160), (380, 295), (60, 100, 180), -1)
        cv2.rectangle(canvas, (205, 245), (325, 278), (242, 242, 242), -1)
        cv2.putText(canvas, "MH12DE1433", (212, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.ellipse(canvas, (95, 110), (26, 32), 0, 0, 360, (175, 195, 220), -1)
        cv2.circle(canvas, (85, 102), 3, (25, 25, 25), -1)
        cv2.circle(canvas, (105, 102), 3, (25, 25, 25), -1)
        cv2.line(canvas, (86, 124), (104, 124), (35, 35, 35), 2)

        for i in range(num_frames):
            ox, oy = 8 + (i % 4) * 2, 8 + (i % 2) * 2
            fr = canvas[oy : oy + h, ox : ox + w].copy()
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return path


def main() -> None:
    out_root = Path(__file__).resolve().parents[2] / "reports" / "m1_m9_demo_outputs"
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        settings.WORKING_DIR = tmp / "working"
        settings.EVIDENCE_DIR = tmp / "evidence"
        settings.STAGING_DIR = tmp / "staging"
        settings.ARTIFACTS_DIR = tmp / "artifacts"

        src_264 = _make_demo_clip(out_root / "demo_input_h264.mp4", codec="libx264", num_frames=6)
        src_265 = _make_demo_clip(out_root / "demo_input_h265.mp4", codec="libx265", num_frames=5)

        eng = create_engine(f"sqlite:///{tmp / 'bench.db'}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(eng)
        db = sessionmaker(bind=eng, autocommit=False, autoflush=False)()
        worm = LocalSimulatedWORM(evidence_dir=tmp / "worm")
        signer = ForensicSigner()

        t_in0 = time.perf_counter()
        ev_264 = ingest_and_register_once(db, case_id="BENCH-CASE-01", evidence_id="BENCH-H264", source_path=src_264, worm_storage=worm, signer=signer)
        intake_264_ms = round((time.perf_counter() - t_in0) * 1000.0, 2)

        ev_265 = ingest_and_register_once(db, case_id="BENCH-CASE-02", evidence_id="BENCH-H265", source_path=src_265, worm_storage=worm, signer=signer)

        runs = [
            ("workflow_a_restoration", ev_264, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_A_RESTORATION, start_frame=0, end_frame=5, m6_enable_multiframe=True)),
            ("workflow_b_object_investigation", ev_264, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_B_OBJECT_INVESTIGATION, start_frame=0, end_frame=5)),
            ("workflow_c_restored_objects", ev_264, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_C_RESTORED_OBJECTS, start_frame=0, end_frame=4, m5_allow_lead=True, m5_preset_or_ops=[{"operation": "ai_lowlight_zerodce", "params": {"strength": 0.7}}])),
            ("workflow_d_plate_alpr", ev_264, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_D_PLATE_ALPR, start_frame=0, end_frame=3, enable_m4=True, enable_m5=True, m8_manual_roi_xyxy=[200.0, 240.0, 330.0, 282.0])),
            ("workflow_e_facial_restoration", ev_264, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_E_FACIAL_RESTORATION, start_frame=0, end_frame=3, m9_manual_roi_xyxy=[65.0, 75.0, 125.0, 145.0])),
            ("workflow_f_multiframe_h265", ev_265, IntegratedWorkflowConfig(workflow=WorkflowId.WORKFLOW_F_MULTIFRAME_RECON, start_frame=0, end_frame=3, m6_enable_multiframe=True, m8_manual_roi_xyxy=[200.0, 240.0, 330.0, 282.0], m9_enable_multiframe=True, export_formats=["h264_mp4", "h265_mp4"])),
        ]

        benchmarks = []
        peak_rss = 0.0
        for label, ev_ref, cfg in runs:
            res = execute_integrated_workflow(db, ev_ref, cfg, out_root / "runs")
            peak_rss = max(peak_rss, res.peak_rss_mb)
            # Copy primary mp4/manifest cleanly
            benchmarks.append({
                "workflow_label": label,
                "workflow_id": res.workflow,
                "frames_processed": res.frames_processed,
                "stages_executed": res.stages_executed,
                "effective_tier": res.effective_tier,
                "timings_ms": res.timings_ms,
                "peak_rss_mb": res.peak_rss_mb,
                "biometric_identity_enabled": res.biometric_identity_enabled,
                "source_unmodified": res.source_unmodified,
            })

        unload_stats = unload_all_model_caches()
        db.close()
        eng.dispose()

        summary = {
            "intake_h264_ms": intake_264_ms,
            "peak_rss_before_unload_mb": peak_rss,
            "unload_stats": unload_stats,
            "benchmarks": benchmarks,
        }
        (out_root / "benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
