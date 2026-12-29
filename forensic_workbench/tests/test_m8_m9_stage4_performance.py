"""Stage 4 Tests: M4 Signature Fix, Sparse Pass-2 Seek Parity, Adaptive Quiet Schedule, and OCR Early-Stop."""

from __future__ import annotations

import atexit
from fractions import Fraction
import os
from pathlib import Path
import time
from typing import Any, Dict, List

import av
import cv2
import numpy as np
from fastapi.testclient import TestClient
from forensic_workbench.tests.hevc_fixture import encode_hevc_fixed_rate_fixture

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("JWT_SECRET", os.environ.get("JWT_SECRET", "ephemeral-local-test-secret-key-minimum-32ch"))
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

from forensic_workbench.adapters.goal_adaptive_engine import (  # noqa: E402
    _check_m4_motion_reliability,
    _evaluate_plate_tracks_two_phase,
    _probe_stream_header_metadata,
    _revisit_source_frames,
    _revisit_source_frames_sparse,
)
from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402
from forensic_workbench.backend.main import app  # noqa: E402
from m8_standalone.core.types import M8AnalysisConfig  # noqa: E402
from m8_standalone.detection.detector import M8PlateDetector  # noqa: E402
from m8_standalone.frame_selection.quality import assess_plate_crop_quality  # noqa: E402
from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify  # noqa: E402
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite  # noqa: E402
from m8_standalone.video.io import _pts_to_us  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CLIENT = TestClient(app)
atexit.register(CLIENT.close)


def _encode_mp4(
    path: Path,
    frames: List[np.ndarray],
    *,
    fps: int = 20,
    codec: str = "libx264",
    pts_us_list: List[int] | None = None,
    keyint: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    w -= w % 2
    h -= h % 2
    if codec == "libx265":
        if pts_us_list is not None:
            raise ValueError("The synthetic HEVC fixture supports fixed-rate PTS only")
        encode_hevc_fixed_rate_fixture(path, frames, fps=fps, keyint=keyint)
        return
    c = av.open(str(path), mode="w")
    try:
        st = c.add_stream(codec, rate=fps)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        if keyint is not None:
            if codec == "libx265":
                st.options = {"x265-params": f"keyint={keyint}:min-keyint={keyint}:scenecut=0:log-level=error"}
            else:
                st.options = {"g": str(keyint), "keyint_min": str(keyint), "sc_threshold": "0"}
        elif codec == "libx265":
            st.options = {"x265-params": "log-level=error"}
        if pts_us_list is not None:
            st.time_base = Fraction(1, 1_000_000)
            st.codec_context.time_base = Fraction(1, 1_000_000)
        for i, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[:h, :w]), format="bgr24")
            if pts_us_list is not None:
                vf.pts = pts_us_list[i]
                vf.time_base = Fraction(1, 1_000_000)
            else:
                vf.pts = i
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    finally:
        c.close()


def _wait_goal_job(job_id: str, timeout_s: float = 180.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        st = CLIENT.get(f"/api/workbench/goals/jobs/{job_id}?include_result=true").json()
        if st["state"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED", "PARTIAL_FAILURE"):
            return st
        time.sleep(0.20)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s")


def _load_assets():
    face_vid = ROOT / "storage" / "test_media_authorized" / "20728367-hd_1080_1920_60fps.mp4"
    face_torso = None
    with av.open(str(face_vid)) as c:
        for idx, fr in enumerate(c.decode(video=0)):
            if idx == 90:
                img = cv2.cvtColor(np.array(fr.to_image()), cv2.COLOR_RGB2BGR)
                face_torso = cv2.resize(img[420:960, 420:780], (280, 400))
                break
    assert face_torso is not None
    hsrp = cv2.resize(
        cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg")),
        (460, 220),
    )
    return face_torso, hsrp


def test_stage4_m4_motion_reliability_valid_and_rejected_cases():
    """Verify fixed M4 detect_features/match_features/estimate_homography contract on valid & rejected pairs."""
    img = cv2.resize(
        cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg")),
        (640, 360),
    )
    shifted = cv2.warpAffine(img, np.float32([[1, 0, 8], [0, 1, 4]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
    bright_cut = np.clip(img.astype(np.int32) + 85, 0, 255).astype(np.uint8)
    heavy_blur = cv2.GaussianBlur(img, (51, 51), 18.0)

    r_stable = _check_m4_motion_reliability(img, img.copy())
    r_valid = _check_m4_motion_reliability(img, shifted)
    r_cut = _check_m4_motion_reliability(img, bright_cut)
    r_blur = _check_m4_motion_reliability(img, heavy_blur)

    for res in (r_stable, r_valid, r_cut, r_blur):
        assert res["action"] != "WITHHELD_M4_ERROR", f"Unexpected M4 contract error: {res}"

    assert r_stable["reliable"] is True and r_stable["action"] == "IDENTITY_STABLE"
    assert r_valid["reliable"] is True and r_valid["action"] == "M4_MOTION_VERIFIED"
    assert r_valid["inliers"] >= 8 and r_valid["reproj_error_px"] <= 3.5
    assert r_cut["reliable"] is False and r_cut["action"] == "WITHHELD_SCENE_BOUNDARY"
    assert r_blur["reliable"] is False and r_blur["action"] == "WITHHELD_INSUFFICIENT_MATCHES"


def test_stage4_pass2_sparse_seek_h264_h265_vfr_keyframe_and_fallback(tmp_path: Path):
    """Verify Pass-2 sparse keyframe seek matches sequential pixel/PTS bytes exactly across H.264, H.265, and VFR."""
    frames = []
    for i in range(90):
        fr = np.full((240, 320, 3), 28, dtype=np.uint8)
        cv2.putText(fr, f"F{i:03d}", (42, 132), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (240, (i * 9) % 255, (255 - i * 4) % 255), 3)
        frames.append(fr)

    vfr_pts: List[int] = []
    t_cur = 0
    for i in range(90):
        vfr_pts.append(t_cur)
        t_cur += 22_000 if (i % 3 == 0) else (65_000 if (i % 5 == 0) else 33_000)

    p_h264 = tmp_path / "gop_h264.mp4"
    p_h265 = tmp_path / "gop_h265.mp4"
    p_vfr = tmp_path / "gop_vfr.mp4"
    _encode_mp4(p_h264, frames, codec="libx264", keyint=25)
    _encode_mp4(p_h265, frames, codec="libx265", keyint=25)
    _encode_mp4(p_vfr, frames, codec="libx264", pts_us_list=vfr_pts, keyint=25)

    targets = [4, 24, 25, 26, 74, 75, 76]
    for path in (p_h264, p_h265, p_vfr):
        meta, _ = _probe_stream_header_metadata(path)
        pts_map: Dict[int, Any] = {}
        kfs = []
        with av.open(str(path), mode="r") as c:
            tb = Fraction(meta.time_base_num, max(1, meta.time_base_den))
            for i, fr in enumerate(c.decode(video=0)):
                pu = _pts_to_us(fr.pts, tb)
                pts_map[i] = pu
                if getattr(fr, "key_frame", False):
                    kfs.append((i, fr.pts, pu))
        seq_out, seq_dec = _revisit_source_frames(path, meta, targets)
        sp_out, sp_stats = _revisit_source_frames_sparse(
            path, meta, targets, pass1_frame_pts_us=pts_map, pass1_keyframes=kfs,
        )
        assert sorted(sp_out.keys()) == sorted(targets)
        assert sp_stats["fallback_used"] is False
        assert sp_stats["seek_attempts"] >= 1
        assert sp_stats["total_decodes"] < seq_dec
        for fi in targets:
            assert sp_out[fi][0] == seq_out[fi][0] == pts_map[fi]
            assert np.array_equal(sp_out[fi][1], seq_out[fi][1])

        # Verify automatic sequential fallback when keyframe index is unavailable
        fb_out, fb_stats = _revisit_source_frames_sparse(
            path, meta, [5, 25], pass1_frame_pts_us=pts_map, pass1_keyframes=[],
        )
        assert fb_stats["fallback_used"] is True
        assert "MISSING_KEYFRAME_INDEX" in fb_stats["fallback_reasons"]
        assert np.array_equal(fb_out[25][1], seq_out[25][1])


def test_stage4_adaptive_schedule_early_empty_late_h264_and_h265(tmp_path: Path):
    """Verify adaptive quiet-interval schedule skips quiet middle while retaining early & late targets in H.264 and H.265."""
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage4_EarlyEmptyLate"}).json()
    sid = sess["session_id"]
    face_torso, hsrp = _load_assets()

    frames: List[np.ndarray] = []
    for i in range(136):
        fr = np.full((540, 960, 3), 48, dtype=np.uint8)
        if 0 <= i <= 11 or 120 <= i <= 135:
            fr[40:440, 40:320] = face_torso
            fr[200:420, 420:880] = hsrp
        frames.append(fr)

    for cdc_lbl, cdc_name in [("h264", "libx264"), ("h265", "libx265")]:
        vid = tmp_path / f"early_empty_late_{cdc_lbl}.mp4"
        _encode_mp4(vid, frames, codec=cdc_name, fps=20)
        sha_b = sha256_file(vid)
        ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sid, "file_path": str(vid)}).json()

        # Run Stage 3 full-search baseline vs Stage 4 adaptive optimized
        sub_base = CLIENT.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
            "settings": {"adaptive_quiet_schedule": False, "pass2_sparse_seek": False, "ocr_early_stop": False},
            "force_reprocess": True,
        }).json()
        st_base = _wait_goal_job(sub_base["job_id"])
        assert st_base["state"] == "SUCCEEDED"

        sub_opt = CLIENT.post("/api/workbench/goals/submit", json={
            "session_id": sid, "evidence_id": ev["evidence_id"],
            "goal": "find_faces_and_plates",
            "force_reprocess": True,
        }).json()
        st_opt = _wait_goal_job(sub_opt["job_id"])
        assert st_opt["state"] == "SUCCEEDED"

        pb = st_base["result"]["payload"]
        po = st_opt["result"]["payload"]
        assert po["source_integrity"]["source_unmodified"] is True
        assert sha256_file(vid) == sha_b

        # Verify Stage 4 reduced M7/M8/M9 work across quiet middle while screening 100% of decoded frames
        adm = po["shared_execution"]["adaptive_schedule"]
        assert adm["enabled"] is True
        assert adm["frames_decoded"] == 136
        assert adm["frames_screened_cheaply"] == 136
        assert adm["skipped_quiet_m7_count"] >= 60
        assert len(adm["skipped_quiet_intervals_m8"]) >= 1
        assert po["shared_execution"]["m7_inference"]["total_actual_m7_calls"] < pb["shared_execution"]["m7_inference"]["total_actual_m7_calls"]

        # Verify BOTH early and late genuine targets were preserved cleanly
        obs_m8_opt = po["m8_result"]["observations"]
        obs_m9_opt = po["m9_result"]["observations"]
        assert len(obs_m8_opt) >= 2 and any("DL7CQ1939" in (t.get("top_candidate_text") or "") for t in obs_m8_opt)
        assert any(t["best_source_frame_index"] <= 20 for t in obs_m8_opt)
        assert any(t["best_source_frame_index"] >= 115 for t in obs_m8_opt)
        assert po["m9_result"]["goal_outcome"] == "DETECTED_USABLE_FACES"
        assert any(t["best_source_frame_index"] <= 20 for t in obs_m9_opt)
        assert any(t["best_source_frame_index"] >= 115 for t in obs_m9_opt)


def test_stage4_ocr_early_stop_skips_redundant_retries_and_reopens_contradiction(tmp_path: Path):
    """Verify OCR early-stop reduces redundant Phase-2 calls while reopening on material contradiction or uncertain track."""
    hsrp = cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg"))
    cars59 = cv2.imread(str(ROOT / "forensic_workbench" / "workspace" / "uploads" / "e6c7b782_Cars59.png"))
    det = M8PlateDetector()
    suite = M8OcrEngineSuite()

    # Build a synthetic degraded HSRP crop with slight blur trigger so Stage 3 triggers Phase-2 plan,
    # and a distinct conflicting frame view for a second track to test contradiction reopen.
    recs1, _ = det.detect_plates_in_frame(hsrp, M8AnalysisConfig(), frame_index=0)
    assert recs1
    x1, y1, x2, y2 = [int(v) for v in recs1[0].bbox_xyxy]
    raw1 = hsrp[max(0, y1 - 2):min(hsrp.shape[0], y2 + 2), max(0, x1 - 4):min(hsrp.shape[1], x2 + 4)]
    rect1, rr1 = detect_plate_quad_and_rectify(raw1, apply_homography=True)
    q1 = assess_plate_crop_quality(raw1)
    # Copy & adjust to simulate minor trigger requiring Phase-2 check (width trigger or blur) so plan runs
    recs1[0].raw_score = 0.50

    recs2, _ = det.detect_plates_in_frame(cars59, M8AnalysisConfig(), frame_index=10)
    assert recs2
    cx1, cy1, cx2, cy2 = [int(v) for v in recs2[0].bbox_xyxy]
    raw2 = cars59[max(0, cy1 - 2):min(cars59.shape[0], cy2 + 2), max(0, cx1 - 4):min(cars59.shape[1], cx2 + 4)]
    rect2, rr2 = detect_plate_quad_and_rectify(raw2, apply_homography=True)
    # Give f5 slightly blurred HSRP (triggers Phase-2 distinct-view check) and f12 strong Cars59 view with >= comparable score
    blur_raw1 = cv2.GaussianBlur(raw1, (5, 5), 1.3)
    rect_b1, rr_b1 = detect_plate_quad_and_rectify(blur_raw1, apply_homography=True)
    q_b1 = assess_plate_crop_quality(blur_raw1)
    q2 = assess_plate_crop_quality(raw2).model_copy(update={"composite_rank_score": float(q_b1.composite_rank_score) - 0.005, "usability_verdict": "GOOD"})

    dets_by_track = {
        "track_early": [
            {
                "frame_index": 2, "pts_us": 1000, "detection": recs1[0],
                "raw_crop": raw1, "tight_crop": raw1, "padded_crop": raw1,
                "rect_crop": rect1, "rect_res": rr1, "quality": q1,
            },
        ],
        "track_contradict": [
            {
                "frame_index": 5, "pts_us": 2000, "detection": recs1[0],
                "raw_crop": blur_raw1, "tight_crop": blur_raw1, "padded_crop": blur_raw1,
                "rect_crop": rect_b1, "rect_res": rr_b1, "quality": q_b1,
            },
            {
                "frame_index": 12, "pts_us": 5000, "detection": recs2[0],
                "raw_crop": raw2, "tight_crop": raw2, "padded_crop": raw2,
                "rect_crop": rect2, "rect_res": rr2, "quality": q2,
            },
        ],
    }

    res_no_es = _evaluate_plate_tracks_two_phase(
        dets_by_track=dets_by_track, ocr_calls_budget=40, frame_w=960, frame_h=540, total_frames_hint=20,
        primary_ocr="ppocr_v4_rec", secondary_ocr="parseq_base", use_conditional_second_ocr=True,
        enable_double_line_split=True, allowed_formats=["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"],
        allow_ai_lead_crop=False, suite=suite, detector_runtime="onnxruntime", source_sha256="abc",
        crops_dir=tmp_path / "no_es", m4_motion_events=[], cancel_check=None, ocr_early_stop=False,
    )
    res_es = _evaluate_plate_tracks_two_phase(
        dets_by_track=dets_by_track, ocr_calls_budget=40, frame_w=960, frame_h=540, total_frames_hint=20,
        primary_ocr="ppocr_v4_rec", secondary_ocr="parseq_base", use_conditional_second_ocr=True,
        enable_double_line_split=True, allowed_formats=["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"],
        allow_ai_lead_crop=False, suite=suite, detector_runtime="onnxruntime", source_sha256="abc",
        crops_dir=tmp_path / "yes_es", m4_motion_events=[], cancel_check=None, ocr_early_stop=True,
    )

    assert res_es["ocr_calls_total"] <= res_no_es["ocr_calls_total"]
    aud_es = res_es["timeline_budget_audit"]
    assert aud_es["early_stopped_tracks"] >= 1
    tr_early = next(t for t in res_es["track_results"] if t["local_plate_track_id"] == "track_early")
    assert tr_early["top_candidate_text"] == "DL7CQ1939"
    assert tr_early["status"] == "READ_CONFIDENT_CANDIDATE"
    assert len(tr_early["ocr_attempts"]) == 1
    assert any(rd.get("outcome") in ("skipped_sufficient_evidence", "skipped_unnecessary") for rd in tr_early["selective_decisions"]["retry_decisions"])
    tr_con = next(t for t in res_es["track_results"] if t["local_plate_track_id"] == "track_contradict")
    assert len(tr_con["ocr_attempts"]) >= 2
