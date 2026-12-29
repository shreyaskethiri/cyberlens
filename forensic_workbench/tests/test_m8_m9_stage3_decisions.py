"""Stage 3 Tests: Hypothesis Scoring, Two-Phase OCR Budget, Failure-Responsive Retries, and M8/M9 False Positive Filtering."""

from __future__ import annotations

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

from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402
from forensic_workbench.backend.main import app  # noqa: E402
from m8_standalone.core.types import CharProbabilityInfo, EngineReadRecord, M8AnalysisConfig, PlateQualityMetrics  # noqa: E402
from m8_standalone.detection.detector import M8PlateDetector  # noqa: E402
from m8_standalone.frame_selection.quality import assess_plate_crop_quality  # noqa: E402
from m8_standalone.recognition.grammar import solve_plate_hypotheses  # noqa: E402
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite  # noqa: E402
from m8_standalone.validation.status_gate import determine_plate_status_and_classification  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CLIENT = TestClient(app)


def _encode_mp4(path: Path, frames: List[np.ndarray], *, fps: int = 12, codec: str = "libx264") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    w -= w % 2
    h -= h % 2
    if codec == "libx265":
        encode_hevc_fixed_rate_fixture(path, frames, fps=fps)
        return
    c = av.open(str(path), mode="w")
    try:
        st = c.add_stream(codec, rate=fps)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        for i, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[:h, :w]), format="bgr24")
            vf.pts = i
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    finally:
        c.close()


def _wait_goal_job(job_id: str, timeout_s: float = 150.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        st = CLIENT.get(f"/api/workbench/goals/jobs/{job_id}?include_result=true").json()
        if st["state"] in ("SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED", "PARTIAL_FAILURE"):
            return st
        time.sleep(0.25)
    raise AssertionError(f"Job {job_id} timed out")


def test_stage3_hypothesis_scoring_semantics_exact_ambiguous_partial_and_non_indian():
    """Verify solve_plate_hypotheses preserves per-hypothesis OCR evidence and margin without grammar saturation."""
    # 1. Known real HSRP DL7CQ1939: strongly supported exact read must NOT collapse to margin < 0.06
    hsrp_img = cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg"))
    det = M8PlateDetector()
    suite = M8OcrEngineSuite()
    recs, _ = det.detect_plates_in_frame(hsrp_img, M8AnalysisConfig(), frame_index=0)
    assert recs
    x1, y1, x2, y2 = [int(v) for v in recs[0].bbox_xyxy]
    crop = hsrp_img[max(0, y1):y2, max(0, x1):x2]
    q = assess_plate_crop_quality(crop)
    er = suite.run_single_engine(crop, "ppocr_v4_rec", runtime="onnxruntime", temperature=1.15)
    gram_hsrp = solve_plate_hypotheses(er.per_char, enable_grammar=True)
    gate_hsrp = determine_plate_status_and_classification(
        quality=q,
        hypotheses=gram_hsrp["hypotheses"],
        engine_reads={"ppocr_v4_rec": er},
        winning_route="original_crop",
        used_neural_ocr=True,
        used_ai_restoration=False,
    )
    assert gram_hsrp["hypotheses"][0].text == "DL7CQ1939"
    assert gram_hsrp["hypotheses"][0].calibrated_confidence >= 0.90
    assert (gram_hsrp["hypotheses"][0].calibrated_confidence - gram_hsrp["hypotheses"][1].calibrated_confidence) >= 0.06
    assert gate_hsrp["status"] == "READ_CONFIDENT_CANDIDATE"

    # 2. Plausible close alternative (comparable OCR evidence): stays READ_AMBIGUOUS / READ_PARTIAL
    q_good = PlateQualityMetrics(
        width_px=240, height_px=64, laplacian_sharpness=250.0, motion_blur_score=0.0, dynamic_range=0.6,
        contrast_std=0.18, noise_sigma=0.01, exposure_mean=0.5, underexposed_fraction=0.0, glare_fraction=0.0,
        perspective_skew_deg=0.0, char_height_est_px=22.0, usability_verdict="GOOD", composite_rank_score=0.9,
    )
    amb_chars = [
        CharProbabilityInfo(pos=i, char=ch, display_char=ch, raw_prob=0.97, calibrated_prob=0.95, top2_char="A", top2_prob=0.01, margin=0.94, is_uncertain=False, alternatives=[(ch, 0.95)])
        for i, ch in enumerate("DL7CQ1939")
    ]
    amb_chars[4] = CharProbabilityInfo(
        pos=4, char="Q", display_char="?", raw_prob=0.51, calibrated_prob=0.49,
        top2_char="O", top2_prob=0.45, margin=0.04, is_uncertain=True,
        alternatives=[("Q", 0.49), ("O", 0.45)],
    )
    gram_amb = solve_plate_hypotheses(amb_chars, enable_grammar=True)
    assert "?" in gram_amb["hypotheses"][0].pattern_text_with_unknowns
    gate_amb = determine_plate_status_and_classification(
        quality=q_good, hypotheses=gram_amb["hypotheses"], engine_reads={},
        winning_route="original_crop", used_neural_ocr=True, used_ai_restoration=False,
    )
    assert gate_amb["status"] in ("READ_PARTIAL", "READ_AMBIGUOUS")

    # 3. Close OCR tie above single-char threshold (0.59 vs 0.41 -> small geom gap < 0.06, valid pattern never establishes certainty)
    tie_chars = [
        CharProbabilityInfo(pos=i, char=ch, display_char=ch, raw_prob=0.97, calibrated_prob=0.95, top2_char="A", top2_prob=0.01, margin=0.94, is_uncertain=False, alternatives=[(ch, 0.95)])
        for i, ch in enumerate("MH12DE1433")
    ]
    tie_chars[9] = CharProbabilityInfo(
        pos=9, char="3", display_char="3", raw_prob=0.58, calibrated_prob=0.58,
        top2_char="8", top2_prob=0.41, margin=0.17, is_uncertain=False,
        alternatives=[("3", 0.58), ("8", 0.41)],
    )
    gram_tie = solve_plate_hypotheses(tie_chars, enable_grammar=True)
    h0, h1 = gram_tie["hypotheses"][0], gram_tie["hypotheses"][1]
    assert h0.text == "MH12DE1433" and h1.text == "MH12DE1438"
    assert (h0.calibrated_confidence - h1.calibrated_confidence) < 0.06
    gate_tie = determine_plate_status_and_classification(
        quality=q_good, hypotheses=gram_tie["hypotheses"], engine_reads={},
        winning_route="original_crop", used_neural_ocr=True, used_ai_restoration=False,
    )
    assert gate_tie["status"] == "READ_AMBIGUOUS"

    # 4. Non-Indian synthetic string preserves exact text & NON_STANDARD classification
    syn_chars = [
        CharProbabilityInfo(pos=i, char=ch, display_char=ch, raw_prob=0.98, calibrated_prob=0.96, top2_char="Z", top2_prob=0.01, margin=0.95, is_uncertain=False, alternatives=[(ch, 0.96)])
        for i, ch in enumerate("ABC9988")
    ]
    gram_syn = solve_plate_hypotheses(syn_chars, enable_grammar=True)
    gate_syn = determine_plate_status_and_classification(
        quality=q_good, hypotheses=gram_syn["hypotheses"], engine_reads={},
        winning_route="original_crop", used_neural_ocr=True, used_ai_restoration=False,
    )
    assert gram_syn["hypotheses"][0].text == "ABC9988"
    assert gram_syn["hypotheses"][0].grammar_matched is False
    assert gate_syn["status"] == "NON_STANDARD"


def test_stage3_two_phase_ocr_budget_allocation_and_deferred_distinction(tmp_path: Path):
    """Verify two-phase OCR budget serves every track up to global cap & explicitly marks deferred tracks."""
    hsrp = cv2.resize(
        cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg")),
        (460, 220),
    )
    # Build 5 spatially separated track appearances across frames 0..49
    frames = []
    coords = [(40, 40), (460, 40), (40, 280), (460, 280), (250, 160)]
    for i in range(50):
        fr = np.full((540, 960, 3), 50, dtype=np.uint8)
        slot = i // 10
        x0, y0 = coords[slot]
        if i % 10 in (2, 3, 4, 5):
            fr[y0:y0 + 220, x0:x0 + 460] = hsrp
        frames.append(fr)

    vid = tmp_path / "five_tracks_budget.mp4"
    _encode_mp4(vid, frames, codec="libx264")
    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage3_Budget"}).json()
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sess["session_id"], "file_path": str(vid)}).json()

    # Budget = 5: all 5 tracks must receive at least their Phase-1 attempt!
    s_all = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sess["session_id"], "evidence_id": ev["evidence_id"],
        "goal": "find_plates", "settings": {"retry_budget_ocr_calls": 5}, "force_reprocess": True,
    }).json()
    st_all = _wait_goal_job(s_all["job_id"])
    assert st_all["state"] == "SUCCEEDED"
    p_all = st_all["result"]["payload"]
    aud_all = p_all["stage1_telemetry"]["timeline_budget_audit"]
    assert p_all["summary"]["total_plate_tracks"] >= 5
    assert aud_all["tracks_with_zero_ocr_budget_exhausted"] == 0
    assert all(t["ocr_attempted"] is True for t in p_all["observations"])

    # Tight budget = 3 (< 5 tracks): deterministic timeline spread & remaining marked OCR_NOT_ATTEMPTED_BUDGET
    s_tight = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sess["session_id"], "evidence_id": ev["evidence_id"],
        "goal": "find_plates", "settings": {"retry_budget_ocr_calls": 3}, "force_reprocess": True,
    }).json()
    st_tight = _wait_goal_job(s_tight["job_id"])
    assert st_tight["state"] == "SUCCEEDED"
    p_tight = st_tight["result"]["payload"]
    aud_tight = p_tight["stage1_telemetry"]["timeline_budget_audit"]
    assert p_tight["summary"]["ocr_inference_calls"] <= 3
    assert aud_tight["tracks_with_any_ocr"] == 3
    assert aud_tight["tracks_with_zero_ocr_budget_exhausted"] >= 2
    assert any(t["status"] == "OCR_NOT_ATTEMPTED_BUDGET" and t["ocr_attempted"] is False for t in p_tight["observations"])


def test_stage3_osd_suppression_preserves_plate_near_overlay_and_face_validity(tmp_path: Path):
    """Verify combined goal suppresses burnt-in HUD/timestamps while keeping edge stationary plates and real brief faces."""
    hsrp = cv2.resize(
        cv2.imread(str(ROOT / "storage" / "test_media_authorized" / "a7sp8ji_high-security-number-plates_625x300_12_October_18.jpg")),
        (360, 170),
    )
    face_vid = ROOT / "storage" / "test_media_authorized" / "20728367-hd_1080_1920_60fps.mp4"
    face_torso = None
    with av.open(str(face_vid)) as c:
        for idx, fr in enumerate(c.decode(video=0)):
            if idx == 90:
                img = cv2.cvtColor(np.array(fr.to_image()), cv2.COLOR_RGB2BGR)
                face_torso = cv2.resize(img[420:960, 420:780], (260, 380))
                break
    assert face_torso is not None

    # Create controlled 20-frame clip with:
    # - Burnt-in camera timestamp at bottom right + HUD banner at bottom left
    # - Real Indian plate placed near bottom-left edge (frames 4..19)
    # - Brief genuine face (frames 8..10) + high-frequency gray foliage pattern (frames 0..19)
    foliage = cv2.resize(
        cv2.imread(str(ROOT / "reports" / "PS09_STAGE_1_EVIDENCE" / "florida_spatial_track_0_original_crop.png")),
        (120, 140),
    )
    frames = []
    for i in range(20):
        fr = np.full((540, 960, 3), 48, dtype=np.uint8)
        # Stationary real plate near bottom edge
        if i >= 4:
            fr[340:510, 40:400] = hsrp
        # Genuine brief face in frames 8..10
        if 8 <= i <= 10:
            fr[40:420, 40:300] = face_torso
        # Overcast foliage box
        fr[80:220, 720:840] = foliage
        # Burnt-in camera HUD timestamp plate-shaped banner bottom-right
        cv2.rectangle(fr, (680, 470), (945, 520), (235, 235, 235), -1)
        cv2.rectangle(fr, (680, 470), (945, 520), (30, 30, 30), 2)
        cv2.putText(fr, "01042025082238AM", (686, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
        frames.append(fr)

    vid = tmp_path / "osd_edge_plate_and_brief_face_h265.mp4"
    _encode_mp4(vid, frames, codec="libx265")
    sha_before = sha256_file(vid)

    sess = CLIENT.post("/api/workbench/sessions", json={"session_name": "Stage3_FP_Filter"}).json()
    ev = CLIENT.post("/api/workbench/evidence/import", json={"session_id": sess["session_id"], "file_path": str(vid)}).json()
    sub = CLIENT.post("/api/workbench/goals/submit", json={
        "session_id": sess["session_id"], "evidence_id": ev["evidence_id"],
        "goal": "find_faces_and_plates", "force_reprocess": True,
    }).json()
    st = _wait_goal_job(sub["job_id"])
    assert st["state"] == "SUCCEEDED"
    pl = st["result"]["payload"]
    assert pl["source_integrity"]["source_unmodified"] is True
    assert sha256_file(vid) == sha_before

    m8 = pl["m8_result"]
    texts = [t.get("top_candidate_text", "") for t in m8["observations"]]
    assert any("DL7CQ1939" in x for x in texts), f"Genuine plate near bottom edge lost: {texts}"
    assert not any("01042025" in x or "AM" in x for x in texts), f"Timestamp leaked as plate: {texts}"
    assert any("skipped_unnecessary" == rd.get("outcome") for t in m8["observations"] for rd in (t["selective_decisions"].get("retry_decisions") or []))

    m9 = pl["m9_result"]
    assert m9["goal_outcome"] == "DETECTED_USABLE_FACES"
    assert any(t["typed_outcome"] == "DETECTED_USABLE_FACE" for t in m9["observations"])
