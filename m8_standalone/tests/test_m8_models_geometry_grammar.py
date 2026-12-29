from __future__ import annotations

import cv2
import numpy as np
import pytest

from m8_standalone.core.types import CharProbabilityInfo
from m8_standalone.frame_selection.quality import assess_plate_crop_quality
from m8_standalone.models.registry import get_model_catalog, get_model_spec
from m8_standalone.models.verifier import check_supporting_assets, verify_all_models
from m8_standalone.plate_geometry.rectifier import detect_plate_quad_and_rectify, split_double_line_plate
from m8_standalone.recognition.grammar import match_plate_format, solve_plate_hypotheses


def test_m8_models_and_assets_verified_permissive() -> None:
    cat = get_model_catalog()
    assert set(cat) == {"yolov9_t384_plate", "yolov9_s608_plate", "plate_rtdetr", "ppocr_v4_rec", "parseq_tiny", "parseq_base"}
    ver = verify_all_models()
    for mid, v in ver.items():
        assert v["verified"] is True, f"{mid} failed checksum: {v}"
        spec = get_model_spec(mid)
        if mid == "yolov9_s608_plate":
            assert spec.commercial_use_allowed is False
            assert spec.license == "UNVERIFIED_ASSET_LICENSE"
        else:
            assert spec.commercial_use_allowed is True
            assert "AGPL" not in spec.license.upper()
    assets = check_supporting_assets()
    assert assets["ppocr_v4_keys_present"] is True
    assert assets["parseq_charset_present"] is True


def test_indian_and_bharat_bh_grammar_validation() -> None:
    ok_std, fmt_std, st_std = match_plate_format("KA09AB1234")
    assert ok_std and fmt_std == "indian_standard" and st_std

    ok_bh, fmt_bh, _ = match_plate_format("22BH4567CD")
    assert ok_bh and fmt_bh == "bharat_bh"

    ok_bad_state, _, st_bad = match_plate_format("XX09AB1234")
    assert not st_bad and not ok_bad_state

    ok_nonstd, fmt_nonstd, _ = match_plate_format("INDVIP99")
    assert not ok_nonstd and fmt_nonstd == "non_standard_alphanumeric"


def test_grammar_influence_separation_and_unknown_masking() -> None:
    # Construct 'KA09081234' where pos 2 is 'O'/'0' ambiguous and pos 4 has low probability/margin ('O' vs '0')
    chars = list("KAO9AB1234")
    per_char = []
    for i, ch in enumerate(chars):
        if i == 2:
            # Visual OCR top-1 says 'O' with weak margin over '0' (index 2 in Indian standard must be digit '0'!)
            per_char.append(
                CharProbabilityInfo(
                    pos=i,
                    char="O",
                    display_char="?",
                    raw_prob=0.41,
                    calibrated_prob=0.41,
                    top2_char="0",
                    top2_prob=0.39,
                    margin=0.02,
                    is_uncertain=True,
                    alternatives=[("O", 0.41), ("0", 0.39)],
                )
            )
        else:
            per_char.append(
                CharProbabilityInfo(
                    pos=i,
                    char=ch,
                    display_char=ch,
                    raw_prob=0.95,
                    calibrated_prob=0.95,
                    top2_char="X",
                    top2_prob=0.02,
                    margin=0.93,
                    is_uncertain=False,
                    alternatives=[(ch, 0.95), ("X", 0.02)],
                )
            )

    res = solve_plate_hypotheses(per_char, enable_grammar=True, unknown_char_threshold=0.45, unknown_margin_threshold=0.15)
    assert res["unconstrained_text"] == "KAO9AB1234"
    assert "?" in res["partial_pattern"]
    assert res["hypotheses"][0].text == "KA09AB1234"
    gi = res["grammar_influence"]
    assert gi.differs_from_unconstrained is True
    assert 2 in gi.changed_positions


def test_homography_rectification_and_double_line_split() -> None:
    # Build skewed single-line plate & verify rectification + bypass on tiny crops
    src = np.full((64, 240, 3), 240, dtype=np.uint8)
    cv2.rectangle(src, (2, 2), (237, 61), (25, 25, 25), 2)
    cv2.putText(src, "TN09AB1234", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 3)
    src_pts = np.array([[0, 0], [239, 0], [239, 63], [0, 63]], dtype=np.float32)
    dst_pts = np.array([[14, 18], [248, 8], [236, 76], [8, 84]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    skewed = cv2.warpPerspective(src, M, (260, 96), borderValue=(80, 80, 80))

    rect, r_info = detect_plate_quad_and_rectify(skewed, interpolation="lanczos4", manual_corners_local=dst_pts.tolist())
    assert r_info.applied is True
    assert r_info.output_size_wh == (256, 64)
    assert rect.shape[:2] == (64, 256)

    tiny = np.zeros((8, 16, 3), dtype=np.uint8)
    _, r_tiny = detect_plate_quad_and_rectify(tiny)
    assert r_tiny.applied is False and "INSUFFICIENT_RESOLUTION" in (r_tiny.bypass_reason or "")

    # Double-line square plate split check
    dl = np.full((100, 140, 3), 240, dtype=np.uint8)
    cv2.putText(dl, "MH12", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 3)
    cv2.putText(dl, "DE1433", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 3)
    _, r_dl = detect_plate_quad_and_rectify(dl, force_layout="double_line")
    assert r_dl.layout_type == "double_line"
    t_row, b_row, strip = split_double_line_plate(dl)
    assert t_row.shape[0] > 20 and b_row.shape[0] > 20 and strip.shape == (64, 296, 3)


def test_readability_quality_gate_unreadable_honesty() -> None:
    blank = np.full((40, 120, 3), 255, dtype=np.uint8)  # severe blown glare
    q_glare = assess_plate_crop_quality(blank)
    assert q_glare.usability_verdict == "UNREADABLE"
    assert len(q_glare.rejection_reasons) >= 1

    good = np.full((64, 240, 3), 235, dtype=np.uint8)
    cv2.putText(good, "KA09Z4812", (15, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (20, 20, 20), 3)
    q_good = assess_plate_crop_quality(good)
    assert q_good.usability_verdict in ("GOOD", "USABLE_DEGRADED")
    assert q_good.composite_rank_score > q_glare.composite_rank_score
