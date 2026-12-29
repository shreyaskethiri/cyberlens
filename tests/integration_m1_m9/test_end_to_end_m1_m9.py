"""Comprehensive M1-M9 Integration, Defect Verification, Workflows A-F & API Test Suite."""

from __future__ import annotations

import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

os.environ.setdefault("JWT_SECRET", "test-only-secret-for-cctv-forensics-0001")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("ALLOW_HS256_JWT", "true")
os.environ.setdefault("ALLOW_DETERMINISTIC_SIGNER_FALLBACK", "true")

from cctv_forensics.database.models import Base, DerivedArtifact, EvidenceManifest
from cctv_forensics.integrated import (
    IntegratedWorkflowConfig,
    WorkflowId,
    escalate_tier,
    execute_integrated_workflow,
    get_unified_model_catalog,
    ingest_and_register_once,
    project_bbox_inverse_homography,
    unload_all_model_caches,
)
from cctv_forensics.integrated.foundation import decode_working_frames, load_shared_evidence_ref
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from cctv_forensics.shared.crypto import hash_file_dual_streaming


def _make_textured_clip(path: Path, *, codec: str = "libx264", num_frames: int = 8, w: int = 320, h: int = 240, shift_per_frame: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="mp4") as cont:
        st = cont.add_stream(codec, rate=25)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        if codec == "libx265":
            st.options = {"crf": "18", "preset": "fast", "x265-params": "pools=none:frame-threads=1:log-level=error"}
        else:
            st.options = {"crf": "18", "preset": "fast"}

        # Base rich textured scene so SIFT/ORB matches reliably and M5/M6/M7/M8/M9 have real pixels
        canvas = np.zeros((h + 40, w + 40, 3), dtype=np.uint8)
        rng = np.random.default_rng(1234)
        canvas[:, :] = (32, 38, 44)
        for _ in range(90):
            x, y = int(rng.integers(10, w + 30)), int(rng.integers(10, h + 30))
            rad = int(rng.integers(3, 10))
            col = tuple(int(c) for c in rng.integers(80, 230, size=3))
            cv2.circle(canvas, (x, y), rad, col, -1)
        # Simulated vehicle body + clear plate rectangle in center-bottom
        cv2.rectangle(canvas, (90, 120), (260, 220), (50, 90, 160), -1)
        cv2.rectangle(canvas, (130, 185), (225, 212), (240, 240, 240), -1)
        cv2.putText(canvas, "MH12AB1234", (134, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 2, cv2.LINE_AA)
        # Simulated dark oval face-like region near top-left
        cv2.ellipse(canvas, (70, 80), (22, 28), 0, 0, 360, (175, 195, 220), -1)
        cv2.circle(canvas, (62, 74), 3, (30, 30, 30), -1)
        cv2.circle(canvas, (78, 74), 3, (30, 30, 30), -1)
        cv2.line(canvas, (63, 92), (77, 92), (40, 40, 40), 2)

        for i in range(num_frames):
            ox = 10 + (i % 3) * shift_per_frame
            oy = 10 + (i % 2) * shift_per_frame
            fr = canvas[oy : oy + h, ox : ox + w].copy()
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return path


def _make_session(tmp_path: Path):
    db_path = tmp_path / "m1_m9_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)()


def test_integrated_evidence_reuse_and_working_copy_fail_closed(tmp_path: Path, monkeypatch):
    """A DB row is not a trust verdict, and derived bytes must match intake metadata."""
    from cctv_forensics.shared.config import settings

    monkeypatch.setattr(settings, "WORKING_DIR", tmp_path / "working")
    monkeypatch.setattr(settings, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(settings, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", tmp_path / "artifacts")
    source = _make_textured_clip(tmp_path / "source.mp4", num_frames=3)
    original_sha, _ = hash_file_dual_streaming(source)
    db = _make_session(tmp_path)
    try:
        ref = ingest_and_register_once(
            db, case_id="CASE-REF-01", evidence_id="EV-REF-01", source_path=source,
            worm_storage=LocalSimulatedWORM(evidence_dir=tmp_path / "worm"), signer=ForensicSigner(),
        )
        assert ref.custody_verdict == "UNVERIFIED"
        assert decode_working_frames(ref, end_frame=0)
        with pytest.raises(ValueError, match="different case"):
            ingest_and_register_once(
                db, case_id="CASE-REF-OTHER", evidence_id="EV-REF-01", source_path=source,
            )

        replacement = tmp_path / "different.mp4"
        replacement.write_bytes(source.read_bytes() + b"different-evidence")
        with pytest.raises(ValueError, match="different source"):
            ingest_and_register_once(
                db, case_id="CASE-REF-01", evidence_id="EV-REF-01", source_path=replacement,
            )

        working_copy = Path(ref.working_copy_path)
        with working_copy.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            last = stream.read(1)
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([last[0] ^ 0x01]))
        with pytest.raises(ValueError, match="Working copy"):
            load_shared_evidence_ref(db, "EV-REF-01")
        with pytest.raises(ValueError, match="Working copy"):
            decode_working_frames(ref, end_frame=0)

        with working_copy.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(last)
        stored_source = Path(ref.source_path)
        stored_source.chmod(0o600)
        with stored_source.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stored_last = stream.read(1)
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([stored_last[0] ^ 0x01]))
        with pytest.raises(ValueError, match="Stored source"):
            load_shared_evidence_ref(db, "EV-REF-01")
        with stored_source.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(stored_last)

        manifest_row = db.query(EvidenceManifest).filter(EvidenceManifest.evidence_id == "EV-REF-01").one()
        manifest_row.snapshot_metadata_json = "{}"
        db.commit()
        with pytest.raises(ValueError, match="working-copy metadata"):
            load_shared_evidence_ref(db, "EV-REF-01")
        assert hash_file_dual_streaming(source)[0] == original_sha
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Stage 3 Fixed Defect Verification
# ---------------------------------------------------------------------------

def test_stage3_fixes_m5_m7_m8():
    # 1. M5: 3-channel IR/monochrome frame remains strictly neutral R==G==B in AI RGB runner + presets use tile_size
    import m5_standalone.inference.runners as m5_run
    from m5_standalone.core.types import FrameFormatInfo

    gray = np.full((64, 64, 3), 80, dtype=np.uint8)
    gray[16:48, 16:48] = 140
    fmt_ir = FrameFormatInfo(bit_depth=8, color_space="BGR", width=64, height=64, is_ir_suspected=True, is_monochrome=True)
    rgb01, was_gray = m5_run._frame_to_ai_rgb01(gray, fmt_ir)
    assert was_gray is True
    # Simulated neural runner tries to add chroma tilt
    tinted_ai = rgb01.copy()
    tinted_ai[:, :, 0] = np.clip(tinted_ai[:, :, 0] + 0.25, 0.0, 1.0)
    tinted_ai[:, :, 2] = np.clip(tinted_ai[:, :, 2] - 0.15, 0.0, 1.0)
    restored = m5_run._ai_rgb01_to_frame(tinted_ai, gray, fmt_ir, was_gray, strength=1.0)
    assert restored.shape == (64, 64, 3)
    assert np.array_equal(restored[:, :, 0], restored[:, :, 1])
    assert np.array_equal(restored[:, :, 1], restored[:, :, 2])

    presets = json.loads((Path(__file__).resolve().parents[2] / "m5_standalone" / "configs" / "presets.json").read_text(encoding="utf-8"))
    for p in presets:
        for s in p.get("steps", []):
            if s.get("operation") == "clahe":
                assert "tile_size" in s.get("params", {})
                assert "tile_grid" not in s.get("params", {})

    # 2. M7: MotionAndFlowAnalyzer full homography compensation reduces static scene diff under camera pan/tilt
    from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer

    base = np.zeros((160, 200, 3), dtype=np.uint8)
    cv2.rectangle(base, (40, 30), (140, 110), (200, 200, 200), -1)
    cv2.circle(base, (90, 70), 18, (80, 160, 220), -1)
    dx, dy = 8.0, 5.0
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
    shifted = cv2.warpPerspective(base, M, (200, 160))

    comp = MotionAndFlowAnalyzer(motion_method="frame_diff", flow_method="none")
    comp.process_frame(base, 0, 0)
    res_comp = comp.process_frame(shifted, 1, 40000, m4_transform={"homography_3x3": M.tolist()})
    assert len(res_comp["motion_regions"]) == 0  # Exact camera motion compensated cleanly

    # 3. M8: Upstream M4/M5/M6 provenance propagation into M8PlateObservation.provenance
    from m8_standalone.integration.adapter import M8PlateInput, M8RecognitionConfig, M8StandaloneAdapter

    crop = np.full((60, 180, 3), 240, dtype=np.uint8)
    cv2.putText(crop, "DL01CA1234", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    res8 = M8StandaloneAdapter().recognize_plate_crop(
        M8PlateInput(
            crop_bgr=crop,
            frame_index=0,
            m4_transform={"dx": 2.0, "dy": -1.0, "confidence": 0.99},
            m5_applied=True,
            m6_applied=True,
            m6_consistency_verdict="CONSISTENT",
            upstream_step_ids=["m4_stabilize_static", "m5:gamma"],
        ),
        M8RecognitionConfig(restoration_mode="conservative", include_tesseract_baseline=False),
    )
    assert len(res8.observations) == 1
    prov = res8.observations[0].provenance
    assert prov["m5_applied"] is True
    assert prov["m6_applied"] is True
    assert prov["m6_consistency_verdict"] == "CONSISTENT"
    assert prov["m4_transform"]["dx"] == 2.0
    assert "m4_stabilize_static" in prov["upstream_step_ids"]


# ---------------------------------------------------------------------------
# Unified Model Hub & Coordinate Projection Contracts
# ---------------------------------------------------------------------------

def test_model_hub_and_coordinate_inversion():
    cat = get_unified_model_catalog(check_hash=True)
    assert cat["total_models"] == 30
    assert cat["by_module"]["M8"] == 6
    assert cat["all_files_present"] is True
    assert sum(1 for m in cat["models"] if m["verified"]) == 30
    assert set(["M5", "M6", "M7", "M8", "M9"]).issubset(set(cat["by_module"].keys()))
    assert all(m.get("is_biometric_identity") is False for m in cat["models"])
    assert IntegratedWorkflowConfig().m8_detector_id == "yolov9_t384_plate"
    assert IntegratedWorkflowConfig(m8_detector_id="yolov9_s608_plate").m8_detector_id == "yolov9_s608_plate"
    with pytest.raises(ValueError):
        IntegratedWorkflowConfig(m8_detector_id="unknown_detector")

    un = unload_all_model_caches()
    assert "rss_after_mb" in un and un["rss_after_mb"] > 0

    # Coordinate projection: shifted by (+10, +5) and scaled by 2x -> inverse maps back near original
    H_inv = [[1.0, 0.0, -10.0], [0.0, 1.0, -5.0], [0.0, 0.0, 1.0]]
    orig_box = project_bbox_inverse_homography([100.0, 80.0, 180.0, 140.0], H_inv, scale_factor=2.0, frame_wh=(320, 240))
    assert orig_box == [40.0, 35.0, 80.0, 65.0]
    assert escalate_tier("evidentiary", "lead") == "lead"
    assert escalate_tier("lead", "evidentiary") == "lead"


# ---------------------------------------------------------------------------
# Import-Once + Workflows A-F End-to-End Integration (H.264 & H.265)
# ---------------------------------------------------------------------------

def test_workflows_a_through_f_end_to_end(tmp_path: Path, monkeypatch):
    from cctv_forensics.shared.config import settings

    monkeypatch.setattr(settings, "WORKING_DIR", tmp_path / "working")
    monkeypatch.setattr(settings, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(settings, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", tmp_path / "artifacts")
    h264_src = _make_textured_clip(tmp_path / "src_h264.mp4", codec="libx264", num_frames=6)
    h265_src = _make_textured_clip(tmp_path / "src_h265.mp4", codec="libx265", num_frames=5)
    sha264_before, _ = hash_file_dual_streaming(h264_src)
    sha265_before, _ = hash_file_dual_streaming(h265_src)

    db = _make_session(tmp_path)
    try:
        worm = LocalSimulatedWORM(evidence_dir=tmp_path / "worm")
        signer = ForensicSigner()

        # Single import reused across Workflows A-E (second call reuses DB row!)
        ev_h264 = ingest_and_register_once(
            db, case_id="CASE-INT-01", evidence_id="EV-H264-01", source_path=h264_src, worm_storage=worm, signer=signer
        )
        ev_h264_again = ingest_and_register_once(
            db, case_id="CASE-INT-01", evidence_id="EV-H264-01", source_path=h264_src, worm_storage=worm, signer=signer
        )
        assert ev_h264.source_sha256 == ev_h264_again.source_sha256 == sha264_before

        # Workflow A: M1-M3 -> M4 -> M5 -> M6 -> Export (Evidentiary)
        res_a = execute_integrated_workflow(
            db,
            ev_h264,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_A_RESTORATION,
                start_frame=0,
                end_frame=4,
                m6_enable_multiframe=True,
                export_formats=["h264_mp4"],
            ),
            tmp_path / "runs_a",
        )
        assert res_a.stages_executed == ["M1", "M2", "M3", "M4", "M5", "M6"]
        assert res_a.effective_tier == "evidentiary"
        assert res_a.m6_summary["m4_transforms_consumed"] is True
        assert res_a.source_unmodified is True
        assert len(res_a.transforms) == 5

        # Workflow B: M1-M3 -> M7 on original footage
        res_b = execute_integrated_workflow(
            db,
            ev_h264,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_B_OBJECT_INVESTIGATION,
                start_frame=0,
                end_frame=3,
            ),
            tmp_path / "runs_b",
        )
        assert res_b.stages_executed == ["M1", "M2", "M3", "M7"]
        assert res_b.m7_summary is not None

        # Workflow C: M5 (LEAD) -> M6 -> M7 (inherits LEAD provenance & runs comparison)
        res_c = execute_integrated_workflow(
            db,
            ev_h264,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_C_RESTORED_OBJECTS,
                start_frame=0,
                end_frame=2,
                m5_allow_lead=True,
                m5_preset_or_ops=[{"operation": "ai_lowlight_retinexformer", "params": {"strength": 0.6}}],
            ),
            tmp_path / "runs_c",
        )
        assert "M5" in res_c.stages_executed and "M6" in res_c.stages_executed and "M7" in res_c.stages_executed
        assert res_c.effective_tier == "lead"
        assert res_c.m7_summary["source_artifact_tier"] == "lead"
        assert any(a.watermarked for a in res_c.artifacts if a.format_kind == "video/mp4")

        # Workflow D: M4 + M5 -> M8 ALPR with manual plate ROI + coordinate projection
        res_d = execute_integrated_workflow(
            db,
            ev_h264,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_D_PLATE_ALPR,
                start_frame=0,
                end_frame=3,
                enable_m4=True,
                enable_m5=True,
                m8_manual_roi_xyxy=[115.0, 170.0, 220.0, 205.0],
                m8_restoration_mode="conservative",
            ),
            tmp_path / "runs_d",
        )
        assert "M8" in res_d.stages_executed
        assert len(res_d.m8_results) >= 1
        obs0 = res_d.m8_results[0]
        assert obs0["provenance"]["m5_applied"] is True
        assert "source_frame_bbox_xyxy" in obs0

        # Workflow E: M9 Facial Region Restoration (zero biometrics enforced)
        res_e = execute_integrated_workflow(
            db,
            ev_h264,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_E_FACIAL_RESTORATION,
                start_frame=0,
                end_frame=2,
                m9_manual_roi_xyxy=[35.0, 40.0, 88.0, 102.0],
                m9_restoration_mode="conservative",
            ),
            tmp_path / "runs_e",
        )
        assert res_e.biometric_identity_enabled is False
        assert "M9" in res_e.stages_executed
        assert len(res_e.m9_results) >= 1

        # Workflow F: H.265 Input -> M4 -> M5 -> M6 Multi-Frame -> M8/M9 Multi-Frame + H.265 Export + Cache Unload
        ev_h265 = ingest_and_register_once(
            db, case_id="CASE-INT-02", evidence_id="EV-H265-01", source_path=h265_src, worm_storage=worm, signer=signer
        )
        res_f = execute_integrated_workflow(
            db,
            ev_h265,
            IntegratedWorkflowConfig(
                workflow=WorkflowId.WORKFLOW_F_MULTIFRAME_RECON,
                start_frame=0,
                end_frame=3,
                m6_enable_multiframe=True,
                m8_manual_roi_xyxy=[115.0, 170.0, 220.0, 205.0],
                m9_enable_multiframe=True,
                export_formats=["h264_mp4", "h265_mp4"],
                unload_after_stage=True,
            ),
            tmp_path / "runs_f",
        )
        assert set(["M4", "M5", "M6", "M8", "M9"]).issubset(set(res_f.stages_executed))
        assert res_f.m6_summary["multiframe_used"] is True
        assert any("h265_mp4" in a.role for a in res_f.artifacts)
        assert db.query(DerivedArtifact).count() >= 5

        sha264_after, _ = hash_file_dual_streaming(h264_src)
        sha265_after, _ = hash_file_dual_streaming(h265_src)
        assert sha264_before == sha264_after
        assert sha265_before == sha265_after
    finally:
        db.close()


# ---------------------------------------------------------------------------
# FastAPI Core + Workbench Integrated Route Verification
# ---------------------------------------------------------------------------

def test_integrated_fastapi_and_workbench_routes(tmp_path: Path, monkeypatch):
    from cctv_forensics.api.app import app as core_app
    from cctv_forensics.api.auth import create_access_token
    from cctv_forensics.shared.config import settings
    from forensic_workbench.backend.config import WORKSPACE_DIR
    from forensic_workbench.backend.main import app as wb_app

    monkeypatch.setattr(settings, "WORKING_DIR", tmp_path / "wb_working")
    monkeypatch.setattr(settings, "EVIDENCE_DIR", tmp_path / "wb_evidence")
    monkeypatch.setattr(settings, "STAGING_DIR", tmp_path / "wb_staging")
    monkeypatch.setattr(settings, "ARTIFACTS_DIR", tmp_path / "wb_artifacts")
    state_file = WORKSPACE_DIR / "workbench_state.json"
    orig_state_bytes = state_file.read_bytes() if state_file.is_file() else None

    clip = _make_textured_clip(tmp_path / "api_clip.mp4", codec="libx264", num_frames=4)
    token = create_access_token(
        user_id="int_tester",
        name="Integrated Tester",
        roles=["Acquirer", "Analyst", "Reviewer", "Administrator"],
    )
    hdrs = {"Authorization": f"Bearer {token}"}

    try:
        with TestClient(core_app) as c_core:
            r_models = c_core.get("/api/v1/integrated/models", headers=hdrs)
            assert r_models.status_code == 200
            assert r_models.json()["total_models"] >= 29

        with TestClient(wb_app) as c_wb:
            assert c_wb.get("/api/workbench/m5_m9/capabilities").status_code == 200
            s_resp = c_wb.post("/api/workbench/sessions", json={"session_name": "Integrated Test Sess"})
            assert s_resp.status_code == 200
            sid = s_resp.json()["session_id"]

            imp_resp = c_wb.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(clip)})
            assert imp_resp.status_code == 200
            ev_id = imp_resp.json()["evidence_id"]

            an_resp = c_wb.post("/api/workbench/m5/analyze", json={"session_id": sid, "evidence_id": ev_id, "allow_ai": False})
            assert an_resp.status_code == 200

            pv_resp = c_wb.post("/api/workbench/m5/preview", json={"session_id": sid, "evidence_id": ev_id, "frame_index": 0})
            assert pv_resp.status_code == 200
            assert pv_resp.json()["effective_tier"] == "evidentiary"

            m6_resp = c_wb.post("/api/workbench/m6/preview", json={"session_id": sid, "evidence_id": ev_id, "frame_index": 0})
            assert m6_resp.status_code == 200

            wf_resp = c_wb.post(
                "/api/workbench/workflows/run",
                json={
                    "session_id": sid,
                    "evidence_id": ev_id,
                    "workflow": "workflow_a_restoration",
                    "start_frame": 0,
                    "end_frame": 2,
                    "enable_m4": True,
                    "enable_m5": True,
                    "enable_m6": True,
                },
            )
            assert wf_resp.status_code == 200
            wf_data = wf_resp.json()
            assert wf_data["status"] == "completed"
            assert wf_data["source_unmodified"] is True
            assert wf_data["manifest_url"] is not None
    finally:
        if orig_state_bytes is not None:
            state_file.write_bytes(orig_state_bytes)
        elif state_file.exists():
            state_file.unlink()
