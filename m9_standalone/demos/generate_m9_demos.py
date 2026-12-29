"""Generate All 13 M9 Forensic Facial Restoration Demo Scenarios & Authentic CPU Benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import cv2
import numpy as np

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.consistency.analyzer import (
    build_uncertainty_report,
    evaluate_forward_degradation_consistency,
)
from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.core.validation import is_monochrome_or_ir_like
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.frame_selection.selector import select_best_face_observations
from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
from m9_standalone.landmarks.validator import validate_5pt_landmarks
from m9_standalone.metrics.evaluator import compute_temporal_consistency
from m9_standalone.quality.assessment import assess_face_source_quality
from m9_standalone.restoration.classical import run_conservative_face_restoration
from m9_standalone.restoration.helpers import build_comparison_contact_sheet, detect_scene_cut_mad, temporal_ema_blend
from m9_standalone.restoration.neural import (
    apply_lead_watermark,
    run_codeformer_restoration,
    run_general_neural_restoration,
    run_gfpgan_restoration,
)
from m9_standalone.video.io import decode_single_frame, iter_decoded_frames, probe_video
from m9_standalone.video.processor import process_video_face_pipeline
from m9_standalone.video.samples import _draw_synthetic_face, _write_h264_clip, ensure_sample_videos


OUT_ROOT = Path(__file__).resolve().parents[2] / "reports" / "m9_demo_outputs"
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "runtime_data" / "samples"


def _save(name: str, img: np.ndarray) -> str:
    p = OUT_ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    return str(p)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(SAMPLES_DIR)}
    bench: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}

    fr_norm, _, _ = decode_single_frame(samples["cctv_face_normal"], 0)
    fr_dark, _, _ = decode_single_frame(samples["cctv_dark_motion"], 0)
    fr_ir, _, _ = decode_single_frame(samples["cctv_ir_monochrome"], 0)
    fr_tiny, _, _ = decode_single_frame(samples["cctv_tiny_unrecoverable"], 0)

    # 1. Detection comparison + timing
    det_results = {}
    for det_id, rt in [
        ("yunet_2023mar", "opencv_yn"),
        ("yunet_2023mar", "onnxruntime"),
        ("yunet_2023mar", "openvino"),
        ("scrfd_500m_bn", "onnxruntime"),
        ("scrfd_500m_bn", "openvino"),
    ]:
        # warmup
        _ = detect_faces_in_frame(fr_norm, detector_id=det_id, runtime=rt)
        t0 = time.perf_counter()
        hits = detect_faces_in_frame(fr_norm, detector_id=det_id, runtime=rt)
        dt = (time.perf_counter() - t0) * 1000.0
        det_results[f"{det_id}:{rt}"] = {"count": len(hits), "score": hits[0].raw_score if hits else 0.0, "bbox": hits[0].bbox_xyxy if hits else None, "latency_ms": round(dt, 2)}
        bench[f"detect_{det_id}_{rt}_ms"] = round(dt, 2)
    summary["01_detection_comparison"] = det_results

    vis_det = fr_norm.copy()
    yn_hits = detect_faces_in_frame(fr_norm, detector_id="yunet_2023mar", runtime="opencv_yn")
    if yn_hits:
        x1, y1, x2, y2 = [int(round(v)) for v in yn_hits[0].bbox_xyxy]
        cv2.rectangle(vis_det, (x1, y1), (x2, y2), (129, 151, 115), 2)
        if yn_hits[0].landmarks:
            lm = yn_hits[0].landmarks
            for px, py in [lm.right_eye, lm.left_eye, lm.nose_tip, lm.mouth_right, lm.mouth_left]:
                cv2.circle(vis_det, (int(round(px)), int(round(py))), 3, (129, 151, 115), -1)
    _save("01_detection_yunet_vs_scrfd.png", vis_det)

    # 2. Landmark Alignment + Bad Landmark Bypass
    det0 = yn_hits[0]
    raw_c, aligned_c, mask_c, geom_c = align_face_crop_5pt(fr_norm, det0.bbox_xyxy, det0.landmarks, aligned_size=512)
    bad_lm = validate_5pt_landmarks([10, 10], [5, 5], [100, 10], [80, 20], [90, 20], det0.bbox_xyxy)
    _, bypass_c, _, geom_bypass = align_face_crop_5pt(fr_norm, det0.bbox_xyxy, bad_lm, aligned_size=512)
    _save(
        "02_alignment_vs_bypass.png",
        build_comparison_contact_sheet(
            {
                "raw": (raw_c, "Raw Source Crop", "original_observation"),
                "aligned": (aligned_c, "5-Pt Similarity 512px", "conventional_derivative"),
                "bypass": (bypass_c, "Rejected LM -> Aspect Pad", "conventional_derivative"),
            },
            tile_size=240,
        ),
    )
    summary["02_alignment"] = {"aligned_cov": geom_c.validity_coverage, "bad_lm_rejected": not bad_lm.accepted, "bad_reason": bad_lm.rejection_reason, "bypass_method": geom_bypass.alignment_method}

    # 3. Quality Assessment & Insufficient Detail Disclosure
    q_norm = assess_face_source_quality(raw_c, landmarks=det0.landmarks, validity_coverage=geom_c.validity_coverage)
    tiny_dets = detect_faces_in_frame(fr_tiny, manual_box_xyxy=[302.0, 152.0, 338.0, 196.0])
    tiny_raw, tiny_aligned, _, tiny_geom = align_face_crop_5pt(fr_tiny, tiny_dets[0].bbox_xyxy, None, aligned_size=512, enable_alignment=False)
    q_tiny = assess_face_source_quality(tiny_raw, landmarks=None, validity_coverage=tiny_geom.validity_coverage)
    summary["03_quality_honesty"] = {
        "normal": {"verdict": q_norm.usability_verdict, "insufficient": q_norm.insufficient_source_detail, "info_score": q_norm.source_information_score},
        "tiny": {"verdict": q_tiny.usability_verdict, "insufficient": q_tiny.insufficient_source_detail, "reasons": q_tiny.rejection_reasons},
    }

    # 4. Conservative Photometric & Detail on Dark Motion Blurred Face
    dhits = detect_faces_in_frame(fr_dark, detector_id="yunet_2023mar", runtime="opencv_yn")
    dark_raw, dark_aligned, _, _ = align_face_crop_5pt(fr_dark, dhits[0].bbox_xyxy, dhits[0].landmarks, aligned_size=512)
    cfg_cons = M9AnalysisConfig(photometric_ops=["auto_gamma", "clahe", "nlm_denoise"], detail_ops=["wiener_deblur", "edge_aware_sharpen"])
    t0 = time.perf_counter()
    cons_res = run_conservative_face_restoration(dark_aligned, cfg_cons)
    bench["conservative_512_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _save(
        "04_conservative_dark_motion.png",
        build_comparison_contact_sheet(
            {
                "raw": (dark_raw, "Raw Dark Motion Crop", "original_observation"),
                "aligned": (dark_aligned, "Aligned 512px", "original_observation"),
                "cons": (cons_res["restored_bgr"], "Conservative M5+M6", "conventional_derivative"),
            },
            tile_size=240,
        ),
    )

    # 5. Monochrome / IR Non-Colourization
    ir_hits = detect_faces_in_frame(fr_ir, detector_id="yunet_2023mar", runtime="opencv_yn")
    ir_raw, ir_aligned, _, _ = align_face_crop_5pt(fr_ir, ir_hits[0].bbox_xyxy, ir_hits[0].landmarks, aligned_size=512)
    ir_cons = run_conservative_face_restoration(ir_aligned, cfg_cons)["restored_bgr"]
    ir_gfp, _ = run_gfpgan_restoration(ir_aligned, raw_crop_for_residual=ir_raw, blend=0.8, watermark=True, is_ir_monochrome=True)
    ir_diff_cons = float(np.max(np.abs(ir_cons[:, :, 0].astype(int) - ir_cons[:, :, 2].astype(int))))
    ir_diff_gfp = float(np.max(np.abs(ir_gfp[:, :, 0].astype(int) - ir_gfp[:, :, 2].astype(int))))
    summary["05_monochrome_ir_lock"] = {"is_ir_input": is_monochrome_or_ir_like(fr_ir), "max_chroma_delta_cons": ir_diff_cons, "max_chroma_delta_gfpgan": ir_diff_gfp}
    _save("05_ir_monochrome_lock.png", build_comparison_contact_sheet({"ir_src": (ir_raw, "IR Raw", "original_observation"), "ir_cons": (ir_cons, "IR Conservative", "conventional_derivative"), "ir_gfp": (apply_lead_watermark(ir_gfp, "LEAD IR LOCK"), "IR GFPGAN Locked", "ai_assisted_lead_derivative")}, tile_size=240))

    # 6. Multi-Frame Fusion with Synthetic Pose & Occlusion Outlier Rejection
    burst_items = []
    meta_norm = probe_video(samples["cctv_face_normal"])
    for idx, pu, fr in iter_decoded_frames(samples["cctv_face_normal"], meta_norm):
        h_dets = detect_faces_in_frame(fr, frame_index=idx, pts_us=pu)
        if not h_dets:
            continue
        rc, al, vm, gm = align_face_crop_5pt(fr, h_dets[0].bbox_xyxy, h_dets[0].landmarks, aligned_size=512)
        if idx == 4:
            # Inject an occluded outlier right on aligned crop to verify outlier rejection cleanly
            al[280:460, 120:400] = (30, 30, 30)
        q = assess_face_source_quality(rc, landmarks=h_dets[0].landmarks, validity_coverage=gm.validity_coverage)
        burst_items.append({"frame_index": idx, "pts_us": pu, "frame_bgr": fr, "detection": h_dets[0], "raw_crop": rc, "aligned_img": al, "validity_mask": vm, "geometry": gm, "quality": q})
    sel = select_best_face_observations(burst_items, top_n=6)
    t0 = time.perf_counter()
    mf_out = fuse_compatible_face_observations(sel["accepted"], method="robust_weighted")
    bench["multiframe_fusion_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    summary["06_multiframe_fusion"] = {"accepted": mf_out.get("accepted_count"), "rejected": mf_out.get("rejected_count"), "contributors": mf_out.get("contributors")}
    if mf_out.get("fused_bgr") is not None:
        _save("06_multiframe_fused.png", build_comparison_contact_sheet({"single": (sel["accepted"][0]["aligned_img"], "Best Single Frame", "original_observation"), "fused": (mf_out["fused_bgr"], "Multi-Frame Fused", "multiframe_reconstruction")}, tile_size=240))

    # 7. Task-Specific General Neural Models + Mismatch Refusal
    t0 = time.perf_counter()
    naf_out, _ = run_general_neural_restoration(dark_aligned, "ai_deblur_opencv_nafnet", expected_task="motion_blur")
    bench["m6_nafnet_512_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    mismatch_refused = False
    try:
        run_general_neural_restoration(dark_aligned, "ai_deblur_restormer_motion", expected_task="defocus")
    except ValueError:
        mismatch_refused = True
    summary["07_general_neural_task_match"] = {"nafnet_motion_ok": naf_out.shape == dark_aligned.shape, "task_mismatch_refused": mismatch_refused}

    # 8. GFPGANv1.4 Blend Sweep
    t0 = time.perf_counter()
    gfp_08, gfp_rec = run_gfpgan_restoration(aligned_c, raw_crop_for_residual=raw_c, blend=0.80, watermark=True)
    bench["gfpgan_v1_4_512_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    gfp_04, _ = run_gfpgan_restoration(aligned_c, raw_crop_for_residual=raw_c, blend=0.40, watermark=True)
    gfp_10, _ = run_gfpgan_restoration(aligned_c, raw_crop_for_residual=raw_c, blend=1.00, watermark=True)
    _save("08_gfpgan_blend_sweep.png", build_comparison_contact_sheet({"orig": (aligned_c, "Aligned Input", "original_observation"), "b04": (apply_lead_watermark(gfp_04, "LEAD b=0.40"), "GFPGAN b=0.40", "ai_assisted_lead_derivative"), "b08": (apply_lead_watermark(gfp_08, "LEAD b=0.80"), "GFPGAN b=0.80", "ai_assisted_lead_derivative"), "b10": (apply_lead_watermark(gfp_10, "LEAD b=1.00"), "GFPGAN b=1.00", "ai_assisted_lead_derivative")}, tile_size=220))

    # 9. CodeFormer Controllable Fidelity Sweep
    t0 = time.perf_counter()
    cf_map = run_codeformer_restoration(aligned_c, raw_crop_for_residual=raw_c, fidelity_weights=[0.25, 0.50, 0.75, 1.00], watermark=True)
    bench["codeformer_4weights_shared_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    cf_sheet = {"orig": (aligned_c, "Aligned Input", "original_observation")}
    for w_val, (cimg, crec) in cf_map.items():
        cf_sheet[crec.variant_id] = (apply_lead_watermark(cimg, f"LEAD w={w_val:.2f}"), f"CodeFormer w={w_val:.2f}", "ai_assisted_lead_derivative")
    _save("09_codeformer_fidelity_sweep.png", build_comparison_contact_sheet(cf_sheet, tile_size=210))

    # 10. Forward-Degradation Consistency & Tiny-Face Hallucination Failure Case
    tiny_gfp, tiny_gfp_rec = run_gfpgan_restoration(tiny_aligned, raw_crop_for_residual=tiny_raw, blend=1.0, watermark=True)
    tiny_cf_map = run_codeformer_restoration(tiny_aligned, raw_crop_for_residual=tiny_raw, fidelity_weights=[0.5, 1.0], watermark=True)
    tiny_uncert = build_uncertainty_report(q_tiny, {"gfpgan_v1_4": tiny_gfp_rec, **{r.variant_id: r for _, r in tiny_cf_map.values()}})
    _save(
        "10_insufficient_detail_hallucination_case.png",
        build_comparison_contact_sheet(
            {
                "tiny_raw": (tiny_raw, "Raw 24px Crop (Unusable)", "original_observation"),
                "tiny_gfp": (apply_lead_watermark(tiny_gfp, "LEAD UNVERIFIED"), "GFPGAN Synthetic Guess", "ai_assisted_lead_derivative"),
                "tiny_cf05": (apply_lead_watermark(tiny_cf_map[0.5][0], "LEAD w=0.50"), "CodeFormer w=0.50", "ai_assisted_lead_derivative"),
                "tiny_cf10": (apply_lead_watermark(tiny_cf_map[1.0][0], "LEAD w=1.00"), "CodeFormer w=1.00", "ai_assisted_lead_derivative"),
            },
            tile_size=220,
        ),
    )
    summary["10_uncertainty_failure_case"] = tiny_uncert

    # 11. Temporal Stabilization & Scene-Cut Reset
    scene_cut = detect_scene_cut_mad(fr_norm, 255 - fr_ir)
    ema_reset = temporal_ema_blend(aligned_c, ir_aligned, alpha=0.35, is_scene_cut=scene_cut)
    summary["11_temporal_scene_reset"] = {"scene_cut_detected": scene_cut, "exact_reset_without_ghosting": int(np.array_equal(ema_reset, ir_aligned))}

    # 12. Full End-to-End H.264 & H.265 Pipeline
    e2e_dir = OUT_ROOT / "12_full_video_e2e"
    t0 = time.perf_counter()
    res_e2e = process_video_face_pipeline(
        job_id="demo_e2e_h264_h265",
        input_path=samples["cctv_face_normal"],
        output_dir=e2e_dir,
        config=M9AnalysisConfig(
            restoration_mode="compare_all",
            enable_multiframe_fusion=True,
            enable_neural_general=True,
            neural_general_op="ai_deblur_opencv_nafnet",
            enable_gfpgan=True,
            gfpgan_blend=0.80,
            enable_codeformer=True,
            codeformer_fidelity_weights=[0.5, 0.75, 1.0],
        ),
        export_formats=["h264_mp4", "h265_mp4"],
    )
    bench["full_12frame_e2e_all_models_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    summary["12_video_pipeline"] = {
        "source_unmodified": res_e2e["manifest"]["source_evidence"]["source_unmodified"],
        "tracks": len(res_e2e["observations"]),
        "artifacts": len(res_e2e["artifacts"]),
    }

    (OUT_ROOT / "m9_benchmarks.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (OUT_ROOT / "m9_demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"benchmarks": bench, "summary_keys": sorted(summary.keys())}, indent=2))


if __name__ == "__main__":
    main()
