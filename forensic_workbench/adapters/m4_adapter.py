"""Isolated M4 Standalone Geometric Restoration Adapters (P1, P2, P3-ReadOnly, P4, P5, P6, P7)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from forensic_workbench.adapters.capabilities import _read_json_safe
from forensic_workbench.adapters.media_proxy import (
    build_mp4_from_frames,
    read_frames_bgr,
    save_png_artifact,
)
from forensic_workbench.backend.config import M4_REPORTS_DIR


def run_p1_reference_demo(
    *,
    tx: float = 12.0,
    ty: float = -6.0,
    angle_deg: float = 2.5,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    resize_factor: Optional[float] = None,
    use_synthetic: bool = True,
    synthetic_seed: int = 20261120,
    video_path: Optional[Path] = None,
    frame_index: int = 0,
) -> Dict[str, Any]:
    """Execute P1 geometry composition, reference renderer, and deterministic replay hash."""
    from m4_standalone.geometry import (
        center_aligned_resize,
        compose,
        identity_transform,
        invert,
        rotation,
        scale,
        translation,
    )
    from m4_standalone.renderer import render_reference
    from m4_standalone.replay import build_replay_record, record_sha256, replay_sha256
    from m4_standalone.synthetic import generate_synthetic_case

    syn_case_meta = None
    if use_synthetic or video_path is None:
        syn = generate_synthetic_case(
            seed=synthetic_seed,
            transform_kind="projective",
            image_shape=(180, 240),
            color_mode="rgb",
            noise_sigma=0.0,
            partial_overlap=False,
        )
        src_img = cv2.cvtColor(syn.source_image, cv2.COLOR_RGB2BGR)
        syn_dst_bgr = cv2.cvtColor(syn.destination_image, cv2.COLOR_RGB2BGR)
        syn_dst_info = save_png_artifact(syn_dst_bgr, "m4_p1_syn_gt")
        syn_case_meta = {
            "seed": synthetic_seed,
            "ground_truth_matrix": syn.ground_truth.matrix.tolist(),
            "ground_truth_dst": syn_dst_info,
            "metadata": dict(syn.metadata),
        }
        src_space = "frame:synthetic_src"
    else:
        frames, _ = read_frames_bgr(video_path, start_frame=frame_index, max_frames=1)
        src_img = frames[0]
        src_space = f"frame:imported_{frame_index}"

    h, w = src_img.shape[:2]
    center = (w / 2.0, h / 2.0)

    # Compose user-controlled forward transforms step by step so user can inspect individual & combined effects
    t_translate = translation(tx, ty, source_space=src_space, destination_space="space:translated")
    t_rotate = rotation(math.radians(angle_deg), source_space="space:translated", destination_space="space:rotated", center_xy=center)
    t_scale = scale(scale_x, scale_y, source_space="space:rotated", destination_space="space:scaled", center_xy=center)

    combined = compose(compose(t_translate, t_rotate), t_scale)
    if resize_factor and abs(resize_factor - 1.0) > 1e-6:
        t_resize = center_aligned_resize(resize_factor, resize_factor, source_space="space:scaled", destination_space="space:final_dst")
        combined = compose(combined, t_resize)
        dst_h = max(32, int(round(h * resize_factor)))
        dst_w = max(32, int(round(w * resize_factor)))
    else:
        dst_h, dst_w = h, w

    inv_h = invert(combined)
    rendered = render_reference(src_img, combined, (dst_h, dst_w), fill_value=(0, 0, 0))
    rendered_trans = render_reference(src_img, t_translate, (h, w), fill_value=(0, 0, 0))
    rendered_rot = render_reference(src_img, rotation(math.radians(angle_deg), source_space=src_space, destination_space="rot_only", center_xy=center), (h, w), fill_value=(0, 0, 0))
    rendered_scl = render_reference(src_img, scale(scale_x, scale_y, source_space=src_space, destination_space="scl_only", center_xy=center), (h, w), fill_value=(0, 0, 0))

    mask_vis = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
    mask_vis[rendered.valid_mask] = (34, 197, 94)      # BGR green valid domain
    mask_vis[~rendered.valid_mask] = (38, 38, 220)    # BGR red invalid border/horizon

    # Measure numerical round-trip on the 4 integer-center corners
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
    mapped = combined.map_points(corners)
    back = inv_h.map_points(mapped)
    round_trip_err = float(np.max(np.linalg.norm(back - corners, axis=1)))

    replay_ops = [
        {
            "type": "translation",
            "source_space": src_space,
            "destination_space": "space:translated",
            "parameters": {"tx": float(tx), "ty": float(ty)},
        },
        {
            "type": "rotation",
            "source_space": "space:translated",
            "destination_space": "space:rotated",
            "parameters": {"angle_radians": float(math.radians(angle_deg)), "center_xy": [center[0], center[1]]},
        },
        {
            "type": "scale",
            "source_space": "space:rotated",
            "destination_space": "space:scaled",
            "parameters": {"scale_x": float(scale_x), "scale_y": float(scale_y), "center_xy": [center[0], center[1]]},
        },
    ]
    if resize_factor and abs(resize_factor - 1.0) > 1e-6:
        replay_ops.append({
            "type": "center_aligned_resize",
            "source_space": "space:scaled",
            "destination_space": "space:final_dst",
            "parameters": {"scale_x": float(resize_factor), "scale_y": float(resize_factor)},
        })
    rec = build_replay_record(corners.tolist(), replay_ops)

    return {
        "demonstration_label": "USER-CONTROLLED GEOMETRY DEMONSTRATION (NOT ESTIMATED CAMERA MOTION)",
        "coordinate_convention": "Integer pixel centers: top-left=(0,0), x rightward, y downward; forward H_src_to_dst, backward inverse sampling.",
        "source_image": save_png_artifact(src_img, "m4_p1_source"),
        "rendered_combined": save_png_artifact(rendered.image, "m4_p1_combined"),
        "rendered_translated": save_png_artifact(rendered_trans.image, "m4_p1_trans"),
        "rendered_rotated": save_png_artifact(rendered_rot.image, "m4_p1_rot"),
        "rendered_scaled": save_png_artifact(rendered_scl.image, "m4_p1_scale"),
        "validity_mask_image": save_png_artifact(mask_vis, "m4_p1_mask"),
        "valid_fraction": round(float(np.mean(rendered.valid_mask)), 4),
        "invalid_pixels": int(np.sum(~rendered.valid_mask)),
        "forward_matrix": combined.matrix.tolist(),
        "inverse_matrix": inv_h.matrix.tolist(),
        "round_trip_max_error_px": round_trip_err,
        "replay_record_sha256": record_sha256(rec),
        "replay_result_sha256": replay_sha256(rec),
        "synthetic_case": syn_case_meta,
    }


def _draw_match_canvas(ref_bgr: np.ndarray, dst_bgr: np.ndarray, matches, inlier_mask: np.ndarray) -> np.ndarray:
    h1, w1 = ref_bgr.shape[:2]
    h2, w2 = dst_bgr.shape[:2]
    H = max(h1, h2)
    canvas = np.zeros((H, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = ref_bgr
    canvas[:h2, w1:w1 + w2] = dst_bgr
    max_draw = min(len(matches), 120)
    for i in range(max_draw):
        m = matches[i]
        p1 = (int(round(m.source_point_xy[0])), int(round(m.source_point_xy[1])))
        p2 = (int(round(m.destination_point_xy[0])) + w1, int(round(m.destination_point_xy[1])))
        is_inlier = bool(i < len(inlier_mask) and inlier_mask[i])
        color = (34, 197, 94) if is_inlier else (68, 68, 239)  # green inlier, red outlier (BGR)
        cv2.circle(canvas, p1, 3, color, -1)
        cv2.circle(canvas, p2, 3, color, -1)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
    return canvas


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _decompose_matrix_summary(H: np.ndarray) -> Dict[str, float]:
    H_norm = H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)
    tx = float(H_norm[0, 2])
    ty = float(H_norm[1, 2])
    angle_rad = float(math.atan2(H_norm[1, 0], H_norm[0, 0]))
    scale_x = float(math.hypot(H_norm[0, 0], H_norm[1, 0]))
    scale_y = float(math.hypot(H_norm[0, 1], H_norm[1, 1]))
    return {
        "tx_px": round(tx, 4),
        "ty_px": round(ty, 4),
        "rotation_deg": round(math.degrees(angle_rad), 4),
        "scale_x": round(scale_x, 5),
        "scale_y": round(scale_y, 5),
    }


def run_p2_registration_demo(
    *,
    use_synthetic: bool = True,
    synthetic_seed: int = 1001,
    synthetic_kind: str = "affine",
    synthetic_noise: float = 0.0,
    partial_overlap: bool = False,
    video_path: Optional[Path] = None,
    ref_frame_index: int = 0,
    target_frame_index: int = 1,
    detector: str = "sift",
    estimator: str = "RANSAC",
    ratio_threshold: float = 0.8,
    mutual_nearest: bool = False,
    reproj_threshold_px: float = 3.0,
) -> Dict[str, Any]:
    """Execute real M4 P2 feature detection, matching, RANSAC/USAC estimation, and alignment."""
    from m4_standalone.features import FeatureConfig, detect_features
    from m4_standalone.matching import MatchingConfig, match_features
    from m4_standalone.registration import RegistrationConfig, estimate_homography
    from m4_standalone.renderer import render_reference
    from m4_standalone.synthetic import generate_synthetic_case

    gt_matrix = None
    if use_synthetic or video_path is None:
        syn = generate_synthetic_case(
            seed=synthetic_seed,
            transform_kind=synthetic_kind,  # type: ignore[arg-type]
            image_shape=(180, 240),
            color_mode="rgb",
            noise_sigma=synthetic_noise,
            partial_overlap=partial_overlap,
        )
        src_rgb = syn.source_image
        dst_rgb = syn.destination_image
        src_bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
        dst_bgr = cv2.cvtColor(dst_rgb, cv2.COLOR_RGB2BGR)
        gt_matrix = syn.ground_truth
        input_label = f"SYNTHETIC_{synthetic_kind}_SEED_{synthetic_seed}"
    else:
        src_frames, _ = read_frames_bgr(video_path, start_frame=ref_frame_index, max_frames=1)
        dst_frames, _ = read_frames_bgr(video_path, start_frame=target_frame_index, max_frames=1)
        src_bgr = src_frames[0]
        dst_bgr = dst_frames[0]
        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
        dst_rgb = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2RGB)
        input_label = f"IMPORTED_VIDEO_F{ref_frame_index}_TO_F{target_frame_index}"

    f_cfg = FeatureConfig(detector=detector)  # type: ignore[arg-type]
    f_src = detect_features(src_rgb, coordinate_space="frame:source", config=f_cfg)
    f_dst = detect_features(dst_rgb, coordinate_space="frame:destination", config=f_cfg)

    m_cfg = MatchingConfig(ratio_threshold=ratio_threshold, mutual_nearest=mutual_nearest, minimum_matches=4)
    m_res = match_features(f_src, f_dst, config=m_cfg)

    method_norm = "USAC" if estimator.upper().startswith("USAC") else "RANSAC"
    r_cfg = RegistrationConfig(
        method=method_norm,  # type: ignore[arg-type]
        reprojection_threshold_px=reproj_threshold_px,
        confidence=0.995,
        max_iterations=2000,
        random_seed=42 if method_norm == "USAC" else None,
    )
    reg = estimate_homography(m_res, config=r_cfg)

    kp_src_vis = src_bgr.copy()
    for pt in f_src.keypoints_xy[:400]:
        cv2.circle(kp_src_vis, (int(round(pt[0])), int(round(pt[1]))), 2, (238, 211, 34), -1)
    kp_dst_vis = dst_bgr.copy()
    for pt in f_dst.keypoints_xy[:400]:
        cv2.circle(kp_dst_vis, (int(round(pt[0])), int(round(pt[1]))), 2, (238, 211, 34), -1)

    match_canvas = _draw_match_canvas(src_bgr, dst_bgr, m_res.matches, reg.inlier_mask)

    aligned_info = None
    diff_info = None
    geom_error_px = None
    identity_error_px = None
    decomp = None

    if reg.homography is not None:
        aligned = render_reference(src_bgr, reg.homography, dst_bgr.shape[:2])
        aligned_info = save_png_artifact(aligned.image, f"m4_p2_{detector}_aligned")
        diff_raw = cv2.absdiff(aligned.image, dst_bgr)
        diff_gray = np.clip(cv2.cvtColor(diff_raw, cv2.COLOR_BGR2GRAY).astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
        diff_heat = cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO)
        diff_info = save_png_artifact(diff_heat, f"m4_p2_{detector}_diff")
        decomp = _decompose_matrix_summary(reg.homography.matrix)

        if gt_matrix is not None:
            h, w = src_bgr.shape[:2]
            corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
            gt_pts = gt_matrix.map_points(corners)
            est_pts = reg.homography.map_points(corners)
            geom_error_px = float(np.sqrt(np.mean(np.sum((est_pts - gt_pts) ** 2, axis=1))))
            identity_error_px = float(np.sqrt(np.mean(np.sum((corners - gt_pts) ** 2, axis=1))))

    inlier_ratio = (reg.inlier_count / reg.match_count) if reg.match_count else 0.0
    detector_policy_status = (
        "ACCEPTED PRIMARY DETECTOR (P2.5 RETROSPECTIVE SCOPE)"
        if detector == "sift"
        else "DIAGNOSTIC ONLY — NOT ACCEPTED (ORB FAILED P2.5 CLEAN/NOISY GATES)"
    )

    return {
        "input_label": input_label,
        "detector": detector,
        "detector_policy_status": detector_policy_status,
        "estimator": estimator,
        "status": reg.status,
        "failure_code": reg.failure_code,
        "keypoints_source_count": int(f_src.count),
        "keypoints_destination_count": int(f_dst.count),
        "match_count": int(reg.match_count),
        "inlier_count": int(reg.inlier_count),
        "inlier_ratio": round(float(inlier_ratio), 4),
        "median_inlier_residual_px": reg.median_inlier_residual_px,
        "rmse_inlier_residual_px": reg.rmse_inlier_residual_px,
        "max_inlier_residual_px": reg.max_inlier_residual_px,
        "homography_matrix": reg.homography.matrix.tolist() if reg.homography is not None else None,
        "transform_decomposition": decomp,
        "ground_truth_available": gt_matrix is not None,
        "geometric_four_corner_rms_px": round(geom_error_px, 6) if geom_error_px is not None else None,
        "identity_baseline_rms_px": round(identity_error_px, 6) if identity_error_px is not None else None,
        "source_image": save_png_artifact(src_bgr, "m4_p2_src"),
        "target_image": save_png_artifact(dst_bgr, "m4_p2_dst"),
        "keypoints_source_image": save_png_artifact(kp_src_vis, "m4_p2_kp_src"),
        "keypoints_target_image": save_png_artifact(kp_dst_vis, "m4_p2_kp_dst"),
        "matches_visualization": save_png_artifact(match_canvas, f"m4_p2_{detector}_matches"),
        "aligned_image": aligned_info,
        "difference_image": diff_info,
    }


def get_p3_songdo_artifacts() -> Dict[str, Any]:
    """Read preserved Songdo P3_RUN_v1 artifacts read-only (never triggers new official evaluation)."""
    run_dir = M4_REPORTS_DIR / "P3_RUN_v1"
    summary = _read_json_safe(run_dir / "SUMMARY.json")
    rows: List[Dict[str, Any]] = []
    for idx in range(72):
        score = _read_json_safe(run_dir / f"{idx:03d}.score.json")
        est = _read_json_safe(run_dir / f"{idx:03d}.estimate.json")
        if score or est:
            metrics = score.get("metrics") or {}
            offsets = metrics.get("offsets") or score.get("offsets") or {}
            rows.append({
                "index": idx,
                "case_id": score.get("case_id") or est.get("case_id"),
                "pair_id": score.get("pair_id") or est.get("pair_id"),
                "offset_0_rmse_px": offsets.get("0.0", {}).get("rmse_px"),
                "offset_05_rmse_px": offsets.get("0.5", {}).get("rmse_px"),
                "identity_rmse_px": metrics.get("identity_rmse_px"),
                "offset_0_failed": bool(offsets.get("0.0", {}).get("accuracy_failure") or offsets.get("0.0", {}).get("operational_failure")),
                "provisional_reliability": score.get("reliability") or est.get("reliability_status") or est.get("status"),
                "inlier_count": est.get("inlier_count"),
                "match_count": est.get("match_count"),
            })
    failed_pairs = [
        {"pair": "2022-10-06_D1_PM1_B2/000241->000240", "offset_0": 0.20496095, "offset_05": 0.20495576, "identity": 0.13381164, "cause": "Individual identity regression (<1px bin)"},
        {"pair": "2022-10-06_D3_PM3_F2/000260->000259", "offset_0": 0.25010083, "offset_05": 0.25017725, "identity": 0.05530208, "cause": "Individual identity regression (<1px bin)"},
        {"pair": "2022-10-06_D7_PM5_P2/001201->001200", "offset_0": 0.07926602, "offset_05": 0.07926173, "identity": 0.02328087, "cause": "Individual identity regression (<1px bin)"},
        {"pair": "2022-10-06_D9_AM3_S2/000301->000300", "offset_0": 0.43611848, "offset_05": 0.43619276, "identity": 0.26774016, "cause": "Individual identity regression (<1px bin)"},
    ]
    return {
        "formal_verdict": summary.get("status", "NO-GO"),
        "summary": summary,
        "failed_pairs_4_of_72": failed_pairs,
        "pair_rows": rows,
        "limitations": [
            "Native Songdo 0.0 vs 0.5 pixel origin remains UNRESOLVED (convention uncertainty 0.00003790 px).",
            "4 of 72 pairs (5.56% > 2.00% limit) performed slightly worse than sub-pixel <1px identity baselines.",
            "Official P3 evaluation trigger is intentionally disabled in the workbench.",
        ],
    }


def run_p4_reliability_demo(
    *,
    use_synthetic: bool = True,
    synthetic_seed: int = 1001,
    synthetic_kind: str = "affine",
    video_path: Optional[Path] = None,
    ref_frame_index: int = 0,
    target_frame_index: int = 1,
    detector: str = "sift",
    force_wrong_estimate: bool = False,
) -> Dict[str, Any]:
    """Evaluate real P4 reliability diagnostics against the preserved P4 policy."""
    from m4_standalone.features import FeatureConfig, detect_features
    from m4_standalone.geometry import translation
    from m4_standalone.matching import MatchingConfig, match_features
    from m4_standalone.p4_reliability import ReliabilityPolicy, evaluate
    from m4_standalone.registration import RegistrationConfig, estimate_homography
    from m4_standalone.synthetic import generate_synthetic_case

    policy_json = _read_json_safe(M4_REPORTS_DIR / "P4_POLICY_v1.json")
    sel = policy_json.get("selected", {})
    policy = ReliabilityPolicy(
        minimum_correlation=float(sel.get("minimum_correlation", 0.75)),
        minimum_tile_fraction=float(sel.get("minimum_tile_fraction", 0.5)),
        minimum_overlap=float(sel.get("minimum_overlap", 0.25)),
        maximum_ambiguity=float(sel.get("maximum_ambiguity", 0.85)),
    )

    gt = None
    if use_synthetic or video_path is None:
        syn = generate_synthetic_case(seed=synthetic_seed, transform_kind=synthetic_kind, image_shape=(128, 160), color_mode="rgb")  # type: ignore[arg-type]
        src_rgb = syn.source_image
        dst_rgb = syn.destination_image
        src_bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
        dst_bgr = cv2.cvtColor(dst_rgb, cv2.COLOR_RGB2BGR)
        gt = syn.ground_truth
    else:
        src_f, _ = read_frames_bgr(video_path, start_frame=ref_frame_index, max_frames=1)
        dst_f, _ = read_frames_bgr(video_path, start_frame=target_frame_index, max_frames=1)
        src_bgr, dst_bgr = src_f[0], dst_f[0]
        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
        dst_rgb = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2RGB)

    effective_detector = "sift" if detector != "sift" else detector
    f_src = detect_features(src_rgb, coordinate_space="frame:source", config=FeatureConfig(detector=effective_detector))  # type: ignore[arg-type]
    f_dst = detect_features(dst_rgb, coordinate_space="frame:destination", config=FeatureConfig(detector=effective_detector))  # type: ignore[arg-type]
    m_res = match_features(f_src, f_dst, config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=False, minimum_matches=4))
    reg = estimate_homography(m_res, config=RegistrationConfig(method="RANSAC", reprojection_threshold_px=3.0, confidence=0.995, max_iterations=2000, random_seed=None))

    if force_wrong_estimate and reg.homography is not None:
        from dataclasses import replace
        wrong_h = translation(32.0, -24.0, source_space="frame:source", destination_space="frame:destination")
        reg = replace(reg, homography=wrong_h)

    decision = evaluate(
        reg,
        m_res,
        src_rgb,
        dst_rgb,
        source_space="frame:source",
        destination_space="frame:destination",
        policy=policy,
    )

    corner_err = None
    if gt is not None and reg.homography is not None:
        h, w = src_bgr.shape[:2]
        c = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
        corner_err = float(np.sqrt(np.mean(np.sum((reg.homography.map_points(c) - gt.map_points(c)) ** 2, axis=1))))

    raw_diag = decision.get("raw", {})
    cls_res = decision.get("classification", {})
    reason_codes = list(cls_res.get("reason_codes", []))
    decision_status = cls_res.get("decision", "UNRELIABLE")
    return {
        "decision_status": decision_status,
        "reliable": decision_status == "RELIABLE",
        "codes": reason_codes,
        "reasons": reason_codes,
        "raw_diagnostics": raw_diag,
        "ecc_roundoff_flag": bool(raw_diag.get("ecc_roundoff_normalized")),
        "policy_applied": {
            "minimum_correlation": policy.minimum_correlation,
            "minimum_tile_fraction": policy.minimum_tile_fraction,
            "minimum_overlap": policy.minimum_overlap,
            "maximum_ambiguity": policy.maximum_ambiguity,
            "source_policy": "reports/m4_standalone/P4_POLICY_v1.json",
        },
        "ground_truth_corner_rms_px": round(corner_err, 6) if corner_err is not None else None,
        "synthetic_wrong_estimate_injected": force_wrong_estimate,
        "source_image": save_png_artifact(src_bgr, "m4_p4_src"),
        "target_image": save_png_artifact(dst_bgr, "m4_p4_dst"),
        "preserved_v1_summary": _read_json_safe(M4_REPORTS_DIR / "P4_FINAL_v1" / "SUMMARY.json"),
    }


def run_p5_temporal_demo(
    video_path: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 24,
    osd_roi: Optional[List[int]] = None,
    duplicate_tolerance: int = 0,
    cut_mean_difference: float = 30.0,
    gap_factor: float = 1.5,
    moving_threshold: int = 50,
) -> Dict[str, Any]:
    """Run real M4 P5 OSD masking, moving-foreground inference, duplicate, gap, and cut detection."""
    from m4_standalone.temporal import analysis_mask, detect_events, infer_moving_masks, scene_ids_from_events

    frames, pts_ms = read_frames_bgr(video_path, start_frame=start_frame, max_frames=max_frames)
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    pts_sec = [p / 1000.0 for p in pts_ms]
    diffs = [pts_sec[i] - pts_sec[i - 1] for i in range(1, len(pts_sec)) if pts_sec[i] > pts_sec[i - 1]]
    nominal_interval = float(np.median(diffs)) if diffs else (1.0 / 25.0)
    pts_source = "container_pts_ms"
    if len(pts_sec) >= 2 and any(b <= a for a, b in zip(pts_sec, pts_sec[1:])):
        pts_sec = [i * nominal_interval for i in range(len(frames))]
        pts_source = "monotonic_frame_index_fallback"

    roi_tuple = tuple(osd_roi) if osd_roi and len(osd_roi) == 4 else None
    moving_mask_note = None
    try:
        moving_masks = infer_moving_masks(gray_frames, osd_roi=roi_tuple, threshold=moving_threshold)
    except ValueError as exc:
        moving_masks = None
        moving_mask_note = f"Moving-mask heuristic withheld ({exc}); running OSD-only background mask."

    events_raw = detect_events(
        gray_frames,
        pts_sec,
        nominal_interval=nominal_interval,
        osd_roi=roi_tuple,
        moving_masks=moving_masks,
        duplicate_tolerance=duplicate_tolerance,
        cut_mean_difference=cut_mean_difference,
        gap_factor=gap_factor,
    )
    scene_ids = list(scene_ids_from_events(len(gray_frames), events_raw))

    event_list = [_serialize_temporal(ev) for ev in events_raw]
    raw_dict = {
        "events": event_list,
        "event_count": len(event_list),
        "scene_ids": scene_ids,
        "pts_source": pts_source,
        "moving_mask_note": moving_mask_note,
    }

    mid_idx = len(frames) // 2
    base_fr = frames[mid_idx].copy()
    mask_mid = moving_masks[mid_idx] if moving_masks and mid_idx < len(moving_masks) else None
    incl_mask = analysis_mask(gray_frames[mid_idx].shape, osd_roi=roi_tuple, moving_mask=mask_mid)

    overlay = base_fr.copy()
    overlay[~incl_mask] = (0.35 * overlay[~incl_mask] + 0.65 * np.array([38, 38, 220])).astype(np.uint8)
    if roi_tuple:
        x0, y0, x1, y1 = roi_tuple
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 200, 255), 2)

    strip = []
    for idx, _fr in enumerate(frames):
        fg_frac = float(np.mean(moving_masks[idx])) if moving_masks and idx < len(moving_masks) else 0.0
        dt = (pts_sec[idx] - pts_sec[idx - 1]) if idx > 0 else nominal_interval
        strip.append({
            "frame_index": start_frame + idx,
            "pts_sec": round(pts_sec[idx], 5),
            "interval_sec": round(dt, 5),
            "moving_foreground_fraction": round(fg_frac, 4),
            "scene_id": scene_ids[idx],
        })

    return {
        "frames_analyzed": len(frames),
        "nominal_interval_sec": round(nominal_interval, 6),
        "osd_roi": list(roi_tuple) if roi_tuple else None,
        "sample_frame_index": start_frame + mid_idx,
        "sample_original": save_png_artifact(base_fr, "m4_p5_orig"),
        "sample_mask_overlay": save_png_artifact(overlay, "m4_p5_mask_overlay"),
        "included_region_fraction": round(float(np.mean(incl_mask)), 4),
        "events_report": raw_dict,
        "frame_strip": strip,
        "p5_disclosure": "Observed PTS gaps indicate timestamp spacing, not proven dropped sensor frames. Moving mask uses temporal median heuristic.",
    }


def _serialize_temporal(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _serialize_temporal(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_temporal(x) for x in obj]
    if hasattr(obj, "__dict__"):
        return {k: _serialize_temporal(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_p6_stabilization_demo(
    video_path: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 24,
    reference_index: int = 0,
    detector: str = "sift",
) -> Dict[str, Any]:
    """Execute real M4 P6 static-reference stabilization using P2 estimator + P4 policy + stabilize_static."""
    from m4_standalone.features import FeatureConfig, detect_features
    from m4_standalone.geometry import identity_transform
    from m4_standalone.matching import MatchingConfig, match_features
    from m4_standalone.p4_reliability import ReliabilityPolicy, evaluate
    from m4_standalone.registration import RegistrationConfig, estimate_homography
    from m4_standalone.stabilization import common_valid_crop, stabilize_static

    t0 = time.perf_counter()
    frames, _ = read_frames_bgr(video_path, start_frame=start_frame, max_frames=max_frames)
    ref_idx = min(max(0, reference_index), len(frames) - 1)
    ref_frame = frames[ref_idx]

    policy_json = _read_json_safe(M4_REPORTS_DIR / "P4_POLICY_v1.json")
    sel = policy_json.get("selected", {})
    policy = ReliabilityPolicy(
        minimum_correlation=float(sel.get("minimum_correlation", 0.75)),
        minimum_tile_fraction=float(sel.get("minimum_tile_fraction", 0.5)),
        minimum_overlap=float(sel.get("minimum_overlap", 0.25)),
        maximum_ambiguity=float(sel.get("maximum_ambiguity", 0.85)),
    )

    f_cfg = FeatureConfig(detector=detector)  # type: ignore[arg-type]
    ref_rgb = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2RGB)
    ref_space = f"frame:{ref_idx}"
    f_ref = detect_features(ref_rgb, coordinate_space=ref_space, config=f_cfg)

    transforms = []
    reliable_flags = []
    per_frame_meta = []

    for i, fr in enumerate(frames):
        if i == ref_idx:
            ident = identity_transform(ref_space)
            transforms.append(ident)
            reliable_flags.append(True)
            per_frame_meta.append({
                "frame_index": start_frame + i,
                "is_reference": True,
                "reliable": True,
                "action": "IDENTITY_REFERENCE",
                "reasons": [],
                "tx_px": 0.0,
                "ty_px": 0.0,
                "rotation_deg": 0.0,
                "matrix": ident.matrix.tolist(),
                "match_count": int(f_ref.count),
                "inlier_count": int(f_ref.count),
            })
            continue

        cur_rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        src_space = f"frame:{i}"
        f_cur = detect_features(cur_rgb, coordinate_space=src_space, config=f_cfg)
        m_res = match_features(f_cur, f_ref, config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=False, minimum_matches=4))
        reg = estimate_homography(
            m_res,
            config=RegistrationConfig(method="RANSAC", reprojection_threshold_px=3.0, confidence=0.995, max_iterations=2000, random_seed=None),
        )
        if detector == "sift":
            p4_dec = evaluate(
                reg,
                m_res,
                cur_rgb,
                ref_rgb,
                source_space=src_space,
                destination_space=ref_space,
                policy=policy,
            )
            cls_res = p4_dec.get("classification", {})
            reasons = list(cls_res.get("reason_codes", []))
            is_rel = (cls_res.get("decision") == "RELIABLE") and reg.homography is not None
        else:
            reasons = ["DIAGNOSTIC_ORB_NO_P4_POLICY_SCORE"]
            is_rel = reg.homography is not None and reg.inlier_count >= 8

        transforms.append(reg.homography)
        reliable_flags.append(is_rel)
        decomp = _decompose_matrix_summary(reg.homography.matrix) if reg.homography is not None else {"tx_px": 0.0, "ty_px": 0.0, "rotation_deg": 0.0}
        per_frame_meta.append({
            "frame_index": start_frame + i,
            "is_reference": False,
            "reliable": is_rel,
            "action": "STABILIZE_WARP" if is_rel else "NO_WARP_EXCLUDE_FUSION",
            "reasons": reasons,
            "codes": reasons,
            **decomp,
            "matrix": reg.homography.matrix.tolist() if reg.homography is not None else None,
            "match_count": int(reg.match_count),
            "inlier_count": int(reg.inlier_count),
        })

    stab_results = stabilize_static(frames, transforms, reliable_flags, reference_index=ref_idx)
    try:
        crop_box, lost_frac = common_valid_crop(stab_results)
        crop_info: Dict[str, Any] = {"box_xyxy": [int(v) for v in crop_box], "lost_fraction": round(float(lost_frac), 4)}
    except ValueError as exc:
        crop_info = {"box_xyxy": None, "lost_fraction": None, "note": str(exc)}

    stab_images = [r.image for r in stab_results]
    stab_mp4 = build_mp4_from_frames(stab_images, fps=25.0, prefix="m4_p6_stabilized")

    # Export side-by-side key representative frames (ref, worst/max motion, rejected if any)
    orig_sample = save_png_artifact(frames[min(len(frames) - 1, 1)], "m4_p6_orig_f1")
    stab_sample = save_png_artifact(stab_results[min(len(stab_results) - 1, 1)].image, "m4_p6_stab_f1")
    mask_f1 = np.zeros((frames[0].shape[0], frames[0].shape[1], 3), dtype=np.uint8)
    m_arr = stab_results[min(len(stab_results) - 1, 1)].valid_mask
    mask_f1[m_arr] = (34, 197, 94)
    mask_f1[~m_arr] = (38, 38, 220)
    mask_sample = save_png_artifact(mask_f1, "m4_p6_mask_f1")

    for i, r in enumerate(stab_results):
        per_frame_meta[i]["stabilize_action"] = r.action
        per_frame_meta[i]["valid_pixel_fraction"] = round(float(np.mean(r.valid_mask)), 4)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    accepted_count = sum(1 for row in per_frame_meta if row["reliable"])
    return _to_json_safe({
        "frames_total": len(frames),
        "accepted_count": accepted_count,
        "rejected_count": len(frames) - accepted_count,
        "detector": detector,
        "stabilized_video": stab_mp4,
        "sample_original": orig_sample,
        "sample_stabilized": stab_sample,
        "sample_mask": mask_sample,
        "common_valid_crop": crop_info,
        "trajectory": per_frame_meta,
        "duration_ms": round(elapsed_ms, 2),
        "scope_disclosure": "Executed on current video clip using standalone P2+P4+P6. Historical procedural metrics (0.15534 px / 97.62% jitter reduction) apply to the frozen P6 synthetic benchmark only.",
    })


def run_p7_interlace_demo(
    video_path: Path,
    *,
    frame_index: int = 0,
    declared_order: str = "tff",
) -> Dict[str, Any]:
    """Run real M4 P7 field separation (exact row copying) and comb energy scoring."""
    from m4_standalone.interlace import comb_score, separate_fields

    frames, _ = read_frames_bgr(video_path, start_frame=frame_index, max_frames=1)
    fr = frames[0]
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    score = float(comb_score(gray))

    order_map = {"tff": "top_first", "bff": "bottom_first"}
    mapped_order = order_map.get(declared_order.lower())
    if mapped_order:
        fields = separate_fields(fr, declared_order=mapped_order)
        decl_label = fields.declared_order
        order_status = fields.order_status
        f1_info = save_png_artifact(fields.first, "m4_p7_field_first")
        f2_info = save_png_artifact(fields.second, "m4_p7_field_second")
    else:
        decl_label = "progressive"
        order_status = "PROGRESSIVE_NOT_SEPARATED"
        f1_info = None
        f2_info = None

    return {
        "frame_index": frame_index,
        "comb_score": round(score, 6),
        "declared_order": decl_label,
        "order_status": order_status,
        "original_image": save_png_artifact(fr, "m4_p7_orig"),
        "top_field_image": f1_info,
        "bottom_field_image": f2_info,
        "exact_row_equality_note": "Rows copied strictly 1:1 from even/odd scanlines without spatial interpolation.",
        "chronology_warning": "DECLARED_NOT_INDEPENDENTLY_VERIFIED: device field chronology cannot be authenticated from isolated decoded frames.",
    }
