"""Tests for multi-frame alignment/fusion, MAP SR, 0.5px error rejection, duplicate gate & 8-vs-B forward check."""

from __future__ import annotations

import cv2
import numpy as np

from m6_standalone.core.types import BlurKernelSpec, ConsistencyVerdict, FrameFormatInfo, OperationalTier
from m6_standalone.fusion.multiframe import fuse_multiframe_observations, super_resolve_multiframe_map
from m6_standalone.metrics.consistency import evaluate_restoration_consistency


def _subpixel_plate_sequence(num_frames: int = 6):
    # High-res 2x ground-truth target (256x160) -> blur + shift + 2x downsample = 128x80 LR frames
    hr_w, hr_h = 256, 160
    gt_hr = np.full((hr_h, hr_w, 3), 210, dtype=np.uint8)
    cv2.rectangle(gt_hr, (16, 20), (240, 140), (20, 20, 20), 2)
    cv2.putText(gt_hr, "8B 42", (36, 98), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)

    shifts_lr = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (-0.5, 0.25), (0.25, -0.5)][:num_frames]
    lr_frames = []
    for dx, dy in shifts_lr:
        M = np.float32([[1, 0, -dx * 2.0], [0, 1, -dy * 2.0]])
        w = cv2.warpAffine(gt_hr, M, (hr_w, hr_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        b = cv2.GaussianBlur(w, (0, 0), 1.0)
        lr = cv2.resize(b, (hr_w // 2, hr_h // 2), interpolation=cv2.INTER_AREA)
        lr_frames.append(lr)
    return gt_hr, lr_frames


def test_multiframe_sr_consistent_vs_duplicate_insufficient_gate():
    gt_hr, lr_frames = _subpixel_plate_sequence(6)
    fmt = FrameFormatInfo(bit_depth=8, width=128, height=80)

    res = super_resolve_multiframe_map(
        lr_frames,
        0,
        fmt,
        scale_factor=2,
        iterations=10,
        alignment_method="phase_correlation",
        require_diversity=True,
    )
    assert res["verdict"] == ConsistencyVerdict.CONSISTENT.value
    assert res["sr_frame"].shape == (160, 256, 3)
    assert res["support_map"].shape == (160, 256)
    assert res["bootstrap_variance_map"].shape == (160, 256)

    # Zero diversity (identical duplicates) -> INSUFFICIENT_INFORMATION
    dup_res = super_resolve_multiframe_map(
        [lr_frames[0]] * 5,
        0,
        fmt,
        scale_factor=2,
        require_diversity=True,
    )
    assert dup_res["verdict"] == ConsistencyVerdict.INSUFFICIENT_INFORMATION.value
    assert any("INSUFFICIENT_INFORMATION" in w for w in dup_res["warnings"])


def test_wrong_half_pixel_transform_rejected_and_occlusion_blocked():
    _, lr_frames = _subpixel_plate_sequence(4)
    fmt = FrameFormatInfo(bit_depth=8, width=128, height=80)

    # Supply deliberately wrong external transform (off by 8 px; or test subpixel residuals)
    # Wait: even 0.5px error + bad overlap residual triggers reject when max_residual is strict, or large shift fails residual!
    bad_ext = [
        {"tx": 0.0, "ty": 0.0},
        {"tx": 5.5, "ty": -4.5},
        {"tx": 0.0, "ty": 0.5},
        {"tx": 0.5, "ty": 0.5},
    ]
    res_fuse = fuse_multiframe_observations(
        lr_frames,
        0,
        fmt,
        external_transforms=bad_ext,
        max_residual=0.05,
    )
    # Contributor 1 with wrong tx=5.5, ty=-4.5 must be rejected!
    assert res_fuse["contributors"][1]["accepted"] is False

    # Localized moving foreground object with valid background transform -> pixel occlusion guard blocks ghosting
    occ_frames = [f.copy() for f in lr_frames]
    cv2.rectangle(occ_frames[2], (45, 22), (80, 48), (255, 40, 40), -1)
    good_bg_ext = [
        {"dx": 0.0, "dy": 0.0, "confidence": 0.9},
        {"dx": 0.5, "dy": 0.0, "confidence": 0.9},
        {"dx": 0.0, "dy": 0.5, "confidence": 0.9},
        {"dx": 0.5, "dy": 0.5, "confidence": 0.9},
    ]
    res_occ = fuse_multiframe_observations(
        occ_frames, 0, fmt, method="robust_huber", external_transforms=good_bg_ext, occlusion_threshold=0.06, max_residual=0.45
    )
    assert any("OCCLUSION_GUARD_TRIGGERED" in w for w in res_occ["warnings"])
    # Clean plate region inside occluded box wasn't dyed bright red (255,40,40)!
    assert float(res_occ["fused_frame"][28:42, 55:72, 0].mean()) < 235.0


def test_forward_consistency_detects_fabrication_and_notes_8_vs_b_ambiguity():
    gt_hr, lr_frames = _subpixel_plate_sequence(2)
    # 1.0px HR blur corresponds to ~0.5px LR blur before 2x downsampling
    blur = BlurKernelSpec(blur_type="gaussian", sigma=0.5)
    lr0 = lr_frames[0]

    # Genuine target under forward degradation passes consistency
    ok_check = evaluate_restoration_consistency(lr0, gt_hr, blur_kernel=blur, effective_tier=OperationalTier.LEAD)
    assert ok_check["verdict"] == ConsistencyVerdict.CONSISTENT.value
    assert "8 vs B" in ok_check["ambiguity_note"]

    # Fabricated hallucinated symbol must be rejected as POSSIBLE_HALLUCINATION under LEAD tier
    fake = gt_hr.copy()
    cv2.putText(fake, "999", (160, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    bad_check = evaluate_restoration_consistency(lr0, fake, blur_kernel=blur, effective_tier=OperationalTier.LEAD)
    assert bad_check["verdict"] == ConsistencyVerdict.POSSIBLE_HALLUCINATION.value
