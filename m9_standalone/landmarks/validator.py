"""Facial 5-Point Landmark Validation for Geometric Alignment Only (Zero Biometric Usage)."""

from __future__ import annotations

import math
from typing import Optional, Sequence
import numpy as np

from m9_standalone.core.types import FaceLandmarks5Pt


def validate_5pt_landmarks(
    right_eye: Sequence[float],
    left_eye: Sequence[float],
    nose_tip: Sequence[float],
    mouth_right: Sequence[float],
    mouth_left: Sequence[float],
    bbox_xyxy: Sequence[float],
) -> FaceLandmarks5Pt:
    """Assess geometric consistency of 5-point landmarks cleanly and reject implausible estimates."""
    re = [float(right_eye[0]), float(right_eye[1])]
    le = [float(left_eye[0]), float(left_eye[1])]
    ns = [float(nose_tip[0]), float(nose_tip[1])]
    mr = [float(mouth_right[0]), float(mouth_right[1])]
    ml = [float(mouth_left[0]), float(mouth_left[1])]

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    pts = [re, le, ns, mr, ml]
    in_bounds = all((x1 - 0.12 * bw <= px <= x2 + 0.12 * bw) and (y1 - 0.12 * bh <= py <= y2 + 0.12 * bh) for px, py in pts)

    dx_eye = le[0] - re[0]
    dy_eye = le[1] - re[1]
    inter_ocular = math.hypot(dx_eye, dy_eye)
    roll_deg = math.degrees(math.atan2(dy_eye, max(1e-4, abs(dx_eye))))

    eye_mid_y = 0.5 * (re[1] + le[1])
    mouth_mid_y = 0.5 * (mr[1] + ml[1])
    # Nose typically sits vertically between eye midpoint and mouth midpoint
    vertical_order_ok = (eye_mid_y - 0.05 * bh) <= ns[1] <= (mouth_mid_y + 0.05 * bh) and (mouth_mid_y > eye_mid_y)
    # Eyes roughly separated horizontally relative to face width
    eye_span_ratio = inter_ocular / bw
    mouth_span = math.hypot(ml[0] - mr[0], ml[1] - mr[1])

    # Estimate relative horizontal yaw asymmetry using nose offset vs eye span
    d_n_re = abs(ns[0] - re[0])
    d_n_le = abs(ns[0] - le[0])
    yaw_sym = min(d_n_re, d_n_le) / max(1e-3, max(d_n_re, d_n_le))

    rej = None
    rel = 1.0
    if not in_bounds:
        rej = "LANDMARKS_OUTSIDE_FACE_BOX"
        rel = 0.15
    elif eye_span_ratio < 0.12 or eye_span_ratio > 0.90:
        rej = f"IMPLAUSIBLE_EYE_SPAN_RATIO ({eye_span_ratio:.2f})"
        rel = 0.25
    elif not vertical_order_ok:
        rej = "INVERTED_EYE_NOSE_MOUTH_ORDER"
        rel = 0.20
    elif abs(roll_deg) > 65.0:
        rej = f"EXTREME_ROLL_ANGLE ({roll_deg:.1f} deg)"
        rel = 0.35
    else:
        rel = max(0.35, min(1.0, 0.55 + 0.25 * min(1.0, eye_span_ratio / 0.42) + 0.20 * yaw_sym))
        if mouth_span < 0.06 * bw:
            rel *= 0.8

    return FaceLandmarks5Pt(
        right_eye=[round(re[0], 2), round(re[1], 2)],
        left_eye=[round(le[0], 2), round(le[1], 2)],
        nose_tip=[round(ns[0], 2), round(ns[1], 2)],
        mouth_right=[round(mr[0], 2), round(mr[1], 2)],
        mouth_left=[round(ml[0], 2), round(ml[1], 2)],
        reliability_score=round(rel, 4),
        accepted=(rej is None and rel >= 0.40),
        rejection_reason=rej,
        inter_ocular_px=round(inter_ocular, 2),
        roll_deg=round(roll_deg, 2),
        yaw_symmetry_ratio=round(yaw_sym, 4),
    )


def parse_yunet_landmarks(row: np.ndarray, bbox_xyxy: Sequence[float]) -> Optional[FaceLandmarks5Pt]:
    """Parse YuNet `[x, y, w, h, re_x, re_y, le_x, le_y, nt_x, nt_y, rcm_x, rcm_y, lcm_x, lcm_y, score]`."""
    if len(row) < 14:
        return None
    return validate_5pt_landmarks(
        right_eye=(float(row[4]), float(row[5])),
        left_eye=(float(row[6]), float(row[7])),
        nose_tip=(float(row[8]), float(row[9])),
        mouth_right=(float(row[10]), float(row[11])),
        mouth_left=(float(row[12]), float(row[13])),
        bbox_xyxy=bbox_xyxy,
    )
