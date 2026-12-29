"""Unified M1-M9 End-to-End Orchestrator Supporting Workflows A through F."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np
import psutil
from sqlalchemy.orm import Session

from cctv_forensics.integrated.contracts import (
    IntegratedWorkflowConfig,
    IntegratedWorkflowResult,
    SharedDerivedArtifactRef,
    SharedEvidenceRef,
    SharedTransformRef,
    WorkflowId,
    escalate_tier,
    project_bbox_inverse_homography,
)
from cctv_forensics.integrated.foundation import (
    decode_working_frames,
    encode_frames_mp4,
    register_integrated_artifact,
)
from cctv_forensics.integrated.model_hub import enforce_memory_budget, unload_all_model_caches
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader


_DET_ORDER = {"D0": 0, "D1": 1, "D2": 2}
_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def _max_det(cur: str, cand: str) -> str:
    return cur if _DET_ORDER.get(cur, 0) >= _DET_ORDER.get(cand, 0) else cand


def _ensure_uint8_bgr(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.dtype == np.uint16:
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    return arr


def _watermark_lead_banner(frame_bgr: np.ndarray, label: str = "LEAD — INVESTIGATIVE USE ONLY (NON-EVIDENTIARY)") -> np.ndarray:
    out = _ensure_uint8_bgr(frame_bgr).copy()
    h, w = out.shape[:2]
    bar_h = max(20, min(32, h // 10))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    cv2.putText(out, label, (8, bar_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)
    return out


def _resolve_stage_flags(cfg: IntegratedWorkflowConfig) -> Dict[str, bool]:
    explicit = set(cfg.model_fields_set)
    wf = cfg.workflow
    flags = {
        "m4": cfg.enable_m4,
        "m5": cfg.enable_m5,
        "m6": cfg.enable_m6,
        "m7": cfg.enable_m7,
        "m8": cfg.enable_m8,
        "m9": cfg.enable_m9,
    }
    if wf == WorkflowId.WORKFLOW_A_RESTORATION:
        if not any(k in explicit for k in ("enable_m4", "enable_m5", "enable_m6")):
            flags["m4"] = flags["m5"] = flags["m6"] = True
    elif wf == WorkflowId.WORKFLOW_B_OBJECT_INVESTIGATION:
        if "enable_m7" not in explicit:
            flags["m7"] = True
    elif wf == WorkflowId.WORKFLOW_C_RESTORED_OBJECTS:
        if not any(k in explicit for k in ("enable_m4", "enable_m5", "enable_m6")):
            flags["m5"] = flags["m6"] = True
        if "enable_m7" not in explicit:
            flags["m7"] = True
    elif wf == WorkflowId.WORKFLOW_D_PLATE_ALPR:
        if "enable_m7" not in explicit and cfg.m8_manual_roi_xyxy is None:
            flags["m7"] = True
        if "enable_m8" not in explicit:
            flags["m8"] = True
    elif wf == WorkflowId.WORKFLOW_E_FACIAL_RESTORATION:
        if "enable_m7" not in explicit and cfg.m9_manual_roi_xyxy is None:
            flags["m7"] = True
        if "enable_m9" not in explicit:
            flags["m9"] = True
    elif wf == WorkflowId.WORKFLOW_F_MULTIFRAME_RECON:
        if "enable_m4" not in explicit:
            flags["m4"] = True
        if not any(k in explicit for k in ("enable_m5", "enable_m6")):
            flags["m5"] = True
            flags["m6"] = True
        if not any(k in explicit for k in ("enable_m8", "enable_m9")):
            flags["m8"] = True
            flags["m9"] = True
        if "enable_m7" not in explicit and (flags["m8"] or flags["m9"]):
            flags["m7"] = True
    return flags


def _run_m4_stage(
    frames_native: List[np.ndarray],
    frame_indices: List[int],
    *,
    detector: str = "sift",
    stabilize: bool = True,
) -> Tuple[List[np.ndarray], List[SharedTransformRef], List[Dict[str, Any]], List[np.ndarray]]:
    from m4_standalone.features import FeatureConfig, detect_features
    from m4_standalone.geometry import identity_transform
    from m4_standalone.matching import MatchingConfig, match_features
    from m4_standalone.p4_reliability import ReliabilityPolicy, evaluate
    from m4_standalone.registration import RegistrationConfig, estimate_homography
    from m4_standalone.stabilization import stabilize_static

    bgr_frames = [_ensure_uint8_bgr(fr) for fr in frames_native]
    if not bgr_frames:
        return [], [], [], []
    if len(bgr_frames) == 1:
        h, w = bgr_frames[0].shape[:2]
        mask = np.ones((h, w), dtype=bool)
        ident = np.eye(3, dtype=np.float64).tolist()
        tref = SharedTransformRef(
            frame_index=0,
            source_frame_index=frame_indices[0],
            reference_frame_index=frame_indices[0],
            matrix_3x3=ident,
            inverse_matrix_3x3=ident,
            dx=0.0,
            dy=0.0,
            action="IDENTITY",
            eligible_for_fusion=True,
            validity_coverage=1.0,
        )
        return list(frames_native), [tref], [{"homography_3x3": ident, "dx": 0.0, "dy": 0.0, "confidence": 1.0}], [mask]

    ref_idx = 0
    ref_space = "frame:0"
    det_mode = "orb" if detector.lower() == "orb" else "sift"
    f_cfg = FeatureConfig(detector=det_mode)  # type: ignore[arg-type]
    ref_rgb = cv2.cvtColor(bgr_frames[ref_idx], cv2.COLOR_BGR2RGB)
    f_ref = detect_features(ref_rgb, coordinate_space=ref_space, config=f_cfg)
    policy = ReliabilityPolicy(0.75, 0.5, 0.25, 0.85)

    transforms = []
    reliable: List[bool] = []
    for i, fr in enumerate(bgr_frames):
        if i == ref_idx:
            transforms.append(identity_transform(ref_space))
            reliable.append(True)
            continue
        cur_rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        f_cur = detect_features(cur_rgb, coordinate_space=f"frame:{i}", config=f_cfg)
        m_res = match_features(f_cur, f_ref, config=MatchingConfig(ratio_threshold=0.8, mutual_nearest=False, minimum_matches=4))
        reg = estimate_homography(m_res, config=RegistrationConfig(method="RANSAC", reprojection_threshold_px=3.0, confidence=0.995, max_iterations=1500))
        if det_mode == "sift" and reg.homography is not None:
            dec = evaluate(reg, m_res, cur_rgb, ref_rgb, source_space=f"frame:{i}", destination_space=ref_space, policy=policy)
            ok = dec.get("classification", {}).get("decision") == "RELIABLE"
        else:
            ok = reg.homography is not None and reg.inlier_count >= 8
        transforms.append(reg.homography)
        reliable.append(bool(ok))

    stab_out = stabilize_static(bgr_frames, transforms, reliable, reference_index=ref_idx) if stabilize else None

    out_frames: List[np.ndarray] = []
    shared_refs: List[SharedTransformRef] = []
    m6_transforms: List[Dict[str, Any]] = []
    m6_masks: List[np.ndarray] = []

    for i, (tr, ok) in enumerate(zip(transforms, reliable)):
        mat = tr.matrix if (ok and tr is not None) else np.eye(3, dtype=np.float64)
        try:
            inv_mat = np.linalg.inv(mat)
        except np.linalg.LinAlgError:
            inv_mat = np.eye(3, dtype=np.float64)
        mask = stab_out[i].valid_mask if stab_out is not None else np.ones(bgr_frames[i].shape[:2], dtype=bool)
        action = stab_out[i].action if stab_out is not None else ("HOMOGRAPHY_ESTIMATED" if ok else "IDENTITY_UNWARPED")
        out_frames.append(stab_out[i].image if stab_out is not None else frames_native[i])

        mat_list = [[float(x) for x in row] for row in mat]
        inv_list = [[float(x) for x in row] for row in inv_mat]
        dx = float(mat[0, 2])
        dy = float(mat[1, 2])
        shared_refs.append(
            SharedTransformRef(
                frame_index=i,
                source_frame_index=frame_indices[i],
                reference_frame_index=frame_indices[ref_idx],
                scene_id=0,
                matrix_3x3=mat_list,
                inverse_matrix_3x3=inv_list,
                dx=round(dx, 4),
                dy=round(dy, 4),
                action=action,
                eligible_for_fusion=bool(ok),
                validity_coverage=round(float(np.mean(mask)), 4),
            )
        )
        m6_transforms.append({"homography_3x3": mat_list, "dx": dx, "dy": dy, "confidence": 1.0 if ok else 0.0})
        m6_masks.append(mask)

    return out_frames, shared_refs, m6_transforms, m6_masks


def execute_integrated_workflow(
    db: Optional[Session],
    evidence_ref: SharedEvidenceRef,
    config: IntegratedWorkflowConfig,
    output_dir: Path,
    *,
    operator: str = "Integrated Operator",
) -> IntegratedWorkflowResult:
    """Execute Workflows A-F seamlessly over M1/M2 immutable evidence with automatic handoffs."""
    t_total0 = time.perf_counter()
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    flags = _resolve_stage_flags(config)
    decoded = decode_working_frames(
        evidence_ref,
        start_frame=config.start_frame,
        end_frame=config.end_frame,
        sample_stride=config.sample_stride,
    )
    if not decoded:
        raise ValueError("No frames decoded inside configured frame range")

    frame_indices = [d[0] for d in decoded]
    pts_us_list = [d[1] for d in decoded]
    orig_frames = [d[2] for d in decoded]
    # Detection-only workflows never mutate their decoded frames. Avoid a full
    # video-sized duplicate while retaining independent copies for M4-M6 edits.
    working_frames = [fr.copy() for fr in orig_frames] if any(flags[k] for k in ("m4", "m5", "m6")) else list(orig_frames)

    effective_tier = "evidentiary"
    effective_det = "D0"
    stages_executed: List[str] = ["M1", "M2", "M3"]
    warnings: List[str] = []
    timings_ms: Dict[str, float] = {}
    artifacts: List[SharedDerivedArtifactRef] = []
    transforms: List[SharedTransformRef] = []
    m4_dicts: List[Dict[str, Any]] = []
    m4_masks: List[np.ndarray] = []
    upstream_step_ids: List[str] = []

    # 1. Optional M4 Geometric Restoration / Stabilization
    if flags["m4"]:
        t0 = time.perf_counter()
        working_frames, transforms, m4_dicts, m4_masks = _run_m4_stage(
            working_frames,
            frame_indices,
            detector=config.m4_detector,
            stabilize=config.m4_stabilize_static,
        )
        stages_executed.append("M4")
        upstream_step_ids.append("m4_stabilize_static" if config.m4_stabilize_static else "m4_homography_only")
        timings_ms["m4_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Optional M5 Photometric Restoration
    m5_summary: Optional[Dict[str, Any]] = None
    if flags["m5"]:
        t0 = time.perf_counter()
        import m5_standalone.inference.runners  # noqa: F401
        from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
        from m5_standalone.integration.adapter import M5ExecutionConfig, M5FrameInput, M5StandaloneAdapter

        m5_adapter = M5StandaloneAdapter()
        steps = [
            OperationStepSpec(
                step_id=f"m5_step_{idx}",
                operation=str(op.get("operation", "gamma")),
                params=dict(op.get("params", {})),
            )
            for idx, op in enumerate(config.m5_preset_or_ops)
        ]
        m5_recipe = PipelineRecipe(
            recipe_id=f"int-m5-{run_id[:8]}",
            name="Integrated M5 Photometric Stage",
            steps=steps,
            allow_lead_operations=config.m5_allow_lead,
            watermark_lead_outputs=False,
        )
        m5_cfg = M5ExecutionConfig(recipe=m5_recipe, runtime=config.runtime, device=config.device)
        m5_out_frames: List[np.ndarray] = []
        ir_count = 0
        m5_step_ops: List[str] = []
        src_imgs_bgr = list(working_frames)
        for i, fr in enumerate(src_imgs_bgr):
            w_start = max(0, i - 1)
            w_end = min(len(src_imgs_bgr), i + 2)
            res = m5_adapter.enhance_frame(
                M5FrameInput(
                    frame=fr,
                    frame_index=frame_indices[i],
                    pts_us=pts_us_list[i],
                    bit_depth=evidence_ref.bit_depth,
                    color_space=evidence_ref.color_space,
                    source_sha256=evidence_ref.source_sha256,
                ),
                m5_cfg,
                temporal_window=src_imgs_bgr[w_start:w_end],
                temporal_center_index=i - w_start,
            )
            m5_out_frames.append(res.output_frame if res.output_frame is not None else fr)
            effective_tier = escalate_tier(effective_tier, res.effective_tier)
            effective_det = _max_det(effective_det, res.effective_determinism)
            if res.is_ir_input:
                ir_count += 1
            for sp in res.step_provenance:
                if sp.operation not in m5_step_ops:
                    m5_step_ops.append(sp.operation)
            warnings.extend(res.warnings[:2])
        working_frames = m5_out_frames
        stages_executed.append("M5")
        upstream_step_ids.extend([f"m5:{op}" for op in m5_step_ops])
        m5_summary = {
            "frames": len(working_frames),
            "operations": m5_step_ops,
            "ir_frames_detected": ir_count,
            "tier": effective_tier,
            "determinism": effective_det,
        }
        timings_ms["m5_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if config.unload_after_stage:
            unload_all_model_caches("m5")

    # 3. Optional M6 Detail Restoration (consumes M4 transforms + M4 validity masks + M5 frames)
    m6_summary: Optional[Dict[str, Any]] = None
    m6_scale = 1.0
    m6_verdict: Optional[str] = None
    if flags["m6"]:
        t0 = time.perf_counter()
        import m6_standalone.operations  # noqa: F401
        from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
        from m6_standalone.integration.adapter import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

        m6_adapter = M6StandaloneAdapter()
        m6_steps = [
            M6OperationStepSpec(
                step_id=f"m6_step_{idx}",
                operation=str(op.get("operation", "edge_aware_sharpen")),
                params=dict(op.get("params", {})),
            )
            for idx, op in enumerate(config.m6_ops)
        ]
        m6_recipe = M6PipelineRecipe(
            recipe_id=f"int-m6-{run_id[:8]}",
            name="Integrated M6 Detail Stage",
            steps=m6_steps,
            allow_lead_operations=config.m6_allow_lead,
            watermark_lead_outputs=False,
        )
        m6_cfg = M6ExecutionConfig(recipe=m6_recipe, apply_consistency_gate=True)
        m6_out_frames: List[np.ndarray] = []
        src_m6 = list(working_frames)
        verdicts: List[str] = []
        for i, fr in enumerate(src_m6):
            neighbors = None
            c_idx = 0
            n_transforms = None
            n_masks = None
            scene_ids = None
            if config.m6_enable_multiframe and len(src_m6) >= 2:
                w0 = max(0, i - 1)
                w1 = min(len(src_m6), i + 2)
                neighbors = src_m6[w0:w1]
                c_idx = i - w0
                scene_ids = [0] * len(neighbors)
                if m4_dicts:
                    n_transforms = m4_dicts[w0:w1]
                    n_masks = m4_masks[w0:w1]
            res6 = m6_adapter.restore_frame(
                M6FrameInput(
                    frame=fr,
                    frame_index=frame_indices[i],
                    pts_us=pts_us_list[i],
                    bit_depth=evidence_ref.bit_depth,
                    color_space=evidence_ref.color_space,
                    roi=config.m6_roi_xywh,
                    neighbor_frames=neighbors,
                    center_index=c_idx,
                    scene_ids=scene_ids,
                    m4_transforms=n_transforms,
                    m4_validity_masks=n_masks,
                    m4_reliability_score=transforms[i].validity_coverage if i < len(transforms) else None,
                    upstream_metadata={"source_tier": effective_tier, "m4_applied": flags["m4"], "m5_applied": flags["m5"]},
                ),
                m6_cfg,
            )
            m6_out_frames.append(res6.output_frame if res6.output_frame is not None else fr)
            m6_scale = max(m6_scale, float(res6.scale_factor))
            effective_tier = escalate_tier(effective_tier, res6.effective_tier)
            effective_det = _max_det(effective_det, res6.effective_determinism)
            if res6.consistency and res6.consistency.get("verdict"):
                verdicts.append(str(res6.consistency["verdict"]))
            warnings.extend(res6.warnings[:2])
        working_frames = m6_out_frames
        m6_verdict = verdicts[0] if verdicts else "NOT_EVALUATED"
        stages_executed.append("M6")
        upstream_step_ids.extend([f"m6:{s.operation}" for s in m6_steps])
        m6_summary = {
            "frames": len(working_frames),
            "scale_factor": m6_scale,
            "multiframe_used": bool(config.m6_enable_multiframe and len(src_m6) >= 2),
            "m4_transforms_consumed": bool(m4_dicts),
            "consistency_verdict": m6_verdict,
            "tier": effective_tier,
            "determinism": effective_det,
        }
        timings_ms["m6_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if config.unload_after_stage:
            unload_all_model_caches("m6")

    # Save clean working restored video clip so stream analyzers (M7/M8/M9) can read exact frames without manual copying
    working_bgr = [_ensure_uint8_bgr(fr) for fr in working_frames]
    clean_clip_path = encode_frames_mp4(working_bgr, pts_us_list, run_dir / "working_stage_clean.mp4", fps=evidence_ref.fps, codec_kind="h264_mp4")

    # Helper to project a box on working_frames[local_i] back to original source coordinates
    def _to_source_box(local_i: int, bbox_xyxy: List[float]) -> List[float]:
        inv_m = transforms[local_i].inverse_matrix_3x3 if (transforms and local_i < len(transforms)) else None
        return project_bbox_inverse_homography(
            bbox_xyxy,
            inv_m,
            scale_factor=m6_scale,
            frame_wh=(evidence_ref.width, evidence_ref.height),
        )

    # 4. Optional M7 Object Detection, Tracking, & Original-vs-Restored Comparison
    m7_summary: Optional[Dict[str, Any]] = None
    vehicle_rois: List[Dict[str, Any]] = []
    m7_vehicle_boxes_by_frame: Optional[Dict[int, List[Dict[str, Any]]]] = None
    person_rois: List[Dict[str, Any]] = []
    if flags["m7"]:
        t0 = time.perf_counter()
        from m7_standalone.integration.adapter import M7DetectionConfig, M7FrameInput, M7StandaloneAdapter, M7StreamInput

        m7_adapter = M7StandaloneAdapter()
        m7_cfg = M7DetectionConfig(
            model_id=config.m7_model_id,
            runtime=config.runtime,
            device=config.device,
            conf_threshold=config.m7_conf_threshold,
            target_group=config.m7_target_group,
            tracker_type=config.m7_tracker_type,
        )
        m7_dir = run_dir / "m7_stage"
        m7_dir.mkdir(parents=True, exist_ok=True)
        m4_by_frame = {i: m4_dicts[i] for i in range(len(m4_dicts))} if m4_dicts else None
        m7_res = m7_adapter.process_video_stream(
            M7StreamInput(
                source_path=str(clean_clip_path),
                output_dir=str(m7_dir),
                start_frame=0,
                end_frame=len(working_bgr) - 1,
                sample_stride=1,
                m4_transforms_by_frame=m4_by_frame,
                source_artifact_tier=effective_tier,
                export_formats=["h264_mp4"],
            ),
            m7_cfg,
        )
        from m8_standalone.integration.vehicle_handoff import tracked_vehicle_boxes_by_frame
        m7_vehicle_boxes_by_frame = tracked_vehicle_boxes_by_frame(m7_res)
        m7_ids = {(frame, box["m7_detection_id"]): box["track_id"]
                  for frame, boxes in m7_vehicle_boxes_by_frame.items() for box in boxes}
        enhancement_only_count = 0
        if config.m7_compare_original_vs_restored and (flags["m4"] or flags["m5"] or flags["m6"]):
            cmp_res = m7_adapter.compare_frames(
                _ensure_uint8_bgr(orig_frames[0]),
                working_bgr[0],
                m7_cfg,
                frame_index=frame_indices[0],
                enhanced_is_lead=(effective_tier == "lead"),
            )
            enhancement_only_count = len(cmp_res.get("enhancement_only_detections", []))

        for d in m7_res.detections:
            li = max(0, min(len(working_bgr) - 1, int(d.frame_index)))
            src_box = _to_source_box(li, list(d.bbox_xyxy))
            cls_low = d.class_name.lower()
            entry = {
                "local_frame_index": li,
                "source_frame_index": frame_indices[li],
                "class_name": d.class_name,
                "score": round(float(d.raw_score), 4),
                "working_bbox_xyxy": [round(float(v), 2) for v in d.bbox_xyxy],
                "source_bbox_xyxy": src_box,
                "track_id": m7_ids.get((li, d.detection_id)),
            }
            if cls_low in _VEHICLE_CLASSES:
                vehicle_rois.append(entry)
            elif cls_low == "person":
                person_rois.append(entry)

        # Attach track IDs from M7 tracks when available
        for tr in m7_res.tracks:
            tid_str = f"track_{tr.track_id}"
            for bf in tr.best_frames[:2]:
                li = max(0, min(len(working_bgr) - 1, int(bf.frame_index)))
                item = {
                    "local_frame_index": li,
                    "source_frame_index": frame_indices[li],
                    "track_id": tid_str,
                    "class_name": tr.class_name,
                    "score": round(float(bf.raw_score), 4),
                    "working_bbox_xyxy": [round(float(v), 2) for v in bf.bbox_xyxy],
                    "source_bbox_xyxy": _to_source_box(li, list(bf.bbox_xyxy)),
                }
                if tr.class_name.lower() == "person":
                    person_rois.insert(0, item)

        effective_det = _max_det(effective_det, "D1")
        stages_executed.append("M7")
        upstream_step_ids.append(f"m7:{config.m7_model_id}:{config.m7_tracker_type}")
        m7_summary = {
            "detection_count": len(m7_res.detections),
            "track_count": len(m7_res.tracks),
            "vehicle_proposals": len(vehicle_rois),
            "person_proposals": len(person_rois),
            "enhancement_only_count": enhancement_only_count,
            "source_artifact_tier": effective_tier,
            "artifacts": m7_res.artifacts,
        }
        for art in m7_res.artifacts:
            ap = Path(art["path"])
            if ap.is_file():
                artifacts.append(
                    register_integrated_artifact(
                        db,
                        evidence_ref=evidence_ref,
                        run_id=run_id,
                        role=f"m7_{art.get('role', 'output')}",
                        module="M7",
                        stage="M7_DETECTION_TRACKING",
                        file_path=ap,
                        format_kind=str(art.get("format", "video/mp4")),
                        tier=effective_tier,
                        determinism_class="D1",
                        provenance_class="ai_reconstructed_input_analysis" if effective_tier == "lead" else "neural_analysis",
                        model_id=config.m7_model_id,
                        watermarked=(effective_tier == "lead" and config.watermark_lead_outputs),
                        operator=operator,
                    )
                )
        timings_ms["m7_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if config.unload_after_stage:
            unload_all_model_caches("m7")

    # 5. Optional M8 ALPR (inherits M4/M5/M6 provenance & M7 vehicle boxes, projects coords back to original)
    m8_results: List[Dict[str, Any]] = []
    if flags["m8"]:
        t0 = time.perf_counter()
        from m8_standalone.integration.adapter import M8PlateInput, M8RecognitionConfig, M8StandaloneAdapter

        m8_adapter = M8StandaloneAdapter()
        m8_tier = escalate_tier(effective_tier, "lead" if "lead" in config.m8_restoration_mode.lower() else "evidentiary")
        effective_tier = escalate_tier(effective_tier, m8_tier)
        m8_cfg = M8RecognitionConfig(
            detector_id=config.m8_detector_id,
            restoration_mode=config.m8_restoration_mode,
            ocr_engine=config.m8_ocr_engine,
            enable_multiframe_fusion=config.m8_enable_multiframe,
            manual_bbox_xyxy=config.m8_manual_roi_xyxy,
            detector_runtime=config.runtime,
            device=config.device,
            use_m7_vehicle_proposals=not flags["m7"],
        )
        targets = [{"local_frame_index": 0, "source_frame_index": frame_indices[0], "track_id": None, "working_bbox_xyxy": config.m8_manual_roi_xyxy}] if config.m8_manual_roi_xyxy is not None else []
        if config.m8_manual_roi_xyxy is None:
            # One tracking-aware M8 pass across the clip; use only same-frame M7 proposals.
            m8_dir = run_dir / "m8_stage"
            m8_dir.mkdir(parents=True, exist_ok=True)
            from m8_standalone.integration.adapter import M8StreamInput
            res8_stream = m8_adapter.process_video_stream(
                M8StreamInput(
                    source_path=str(clean_clip_path),
                    output_dir=str(m8_dir),
                    start_frame=0,
                    end_frame=len(working_bgr) - 1,
                    sample_stride=1,
                    export_formats=["h264_mp4"],
                    vehicle_boxes_by_frame=m7_vehicle_boxes_by_frame,
                ),
                m8_cfg,
            )
            for ob in res8_stream.observations:
                ob_dict = ob.model_dump()
                best_box = ob.bounding_boxes[0] if ob.bounding_boxes else None
                li_obs = ob.frame_indices_used[0] if ob.frame_indices_used else 0
                li_obs = max(0, min(len(working_bgr) - 1, int(li_obs)))
                if best_box:
                    ob_dict["source_frame_bbox_xyxy"] = _to_source_box(li_obs, best_box)
                ob_dict["provenance"] = {
                    **ob_dict.get("provenance", {}),
                    "m5_applied": flags["m5"],
                    "m6_applied": flags["m6"],
                    "m6_consistency_verdict": m6_verdict,
                    "upstream_step_ids": list(upstream_step_ids),
                }
                m8_results.append(ob_dict)
            for art in res8_stream.artifacts:
                ap = Path(art["path"])
                if ap.is_file():
                    artifacts.append(
                        register_integrated_artifact(
                            db,
                            evidence_ref=evidence_ref,
                            run_id=run_id,
                            role=f"m8_{art.get('role', 'output')}",
                            module="M8",
                            stage="M8_ALPR",
                            file_path=ap,
                            format_kind="video/mp4" if ap.suffix.lower() == ".mp4" else "application/json",
                            tier=effective_tier,
                            determinism_class="D1",
                            provenance_class="alpr_analysis",
                            watermarked=(effective_tier == "lead" and config.watermark_lead_outputs),
                            operator=operator,
                        )
                    )
            targets = []
        for tgt in targets:
            li = int(tgt.get("local_frame_index", 0))
            m4_t = m4_dicts[li] if (m4_dicts and li < len(m4_dicts)) else None
            fr_bgr = working_bgr[li]
            obs_list: List[Any] = []
            if config.m8_manual_roi_xyxy is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in config.m8_manual_roi_xyxy]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(fr_bgr.shape[1], x2), min(fr_bgr.shape[0], y2)
                step_b = max(1, len(working_bgr) // 16)
                burst = [fb[y1:y2, x1:x2] for fb in working_bgr[::step_b] if (y2 > y1 and x2 > x1)]
                if burst:
                    res8 = m8_adapter.recognize_plate_crop(
                        M8PlateInput(
                            burst_frames=burst if config.m8_enable_multiframe else None,
                            crop_bgr=burst[0],
                            frame_index=frame_indices[li],
                            pts_us=pts_us_list[li],
                            bit_depth=evidence_ref.bit_depth,
                            source_sha256=evidence_ref.source_sha256,
                            source_artifact_tier=effective_tier,
                            m7_vehicle_track_id=tgt.get("track_id"),
                            m7_vehicle_bbox_xyxy=tgt.get("working_bbox_xyxy"),
                            m4_transform=m4_t,
                            m5_applied=flags["m5"],
                            m6_applied=flags["m6"],
                            m6_consistency_verdict=m6_verdict,
                            upstream_step_ids=list(upstream_step_ids),
                        ),
                        m8_cfg,
                    )
                    obs_list = res8.observations
            else:
                # Focus within vehicle ROI when M7 proposed a vehicle, else full frame
                res8 = m8_adapter.recognize_frame(
                    M8PlateInput(
                        frame=fr_bgr,
                        frame_index=frame_indices[li],
                        pts_us=pts_us_list[li],
                        bit_depth=evidence_ref.bit_depth,
                        source_sha256=evidence_ref.source_sha256,
                        source_artifact_tier=effective_tier,
                        m7_vehicle_track_id=tgt.get("track_id"),
                        m7_vehicle_bbox_xyxy=tgt.get("working_bbox_xyxy"),
                        m4_transform=m4_t,
                        m5_applied=flags["m5"],
                        m6_applied=flags["m6"],
                        m6_consistency_verdict=m6_verdict,
                        upstream_step_ids=list(upstream_step_ids),
                    ),
                    m8_cfg,
                )
                obs_list = res8.observations

            for ob in obs_list:
                ob_dict = ob.model_dump()
                best_box = ob.bounding_boxes[0] if ob.bounding_boxes else config.m8_manual_roi_xyxy
                if best_box:
                    ob_dict["source_frame_bbox_xyxy"] = _to_source_box(li, best_box)
                m8_results.append(ob_dict)

        effective_det = _max_det(effective_det, "D1")
        stages_executed.append("M8")
        upstream_step_ids.append(f"m8:{config.m8_ocr_engine}")
        timings_ms["m8_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if config.unload_after_stage:
            unload_all_model_caches("m8")

    # 6. Optional M9 Facial Region Restoration (STRICTLY NO BIOMETRICS)
    m9_results: List[Dict[str, Any]] = []
    if flags["m9"]:
        t0 = time.perf_counter()
        from m9_standalone.integration.adapter import M9FaceInput, M9RestorationConfig, M9StandaloneAdapter, M9StreamInput

        m9_adapter = M9StandaloneAdapter()
        if "lead" in config.m9_restoration_mode.lower() or config.m9_enable_gfpgan or config.m9_enable_codeformer or config.m9_restoration_mode == "compare_all":
            effective_tier = escalate_tier(effective_tier, "lead")
            effective_det = _max_det(effective_det, "D2")
        else:
            effective_det = _max_det(effective_det, "D1")

        m9_dir = run_dir / "m9_stage"
        m9_dir.mkdir(parents=True, exist_ok=True)
        person_boxes_by_frame: Dict[int, List[List[float]]] = {}
        for pr in person_rois:
            li_pr = int(pr.get("local_frame_index", 0))
            if pr.get("working_bbox_xyxy"):
                person_boxes_by_frame.setdefault(li_pr, []).append(list(pr["working_bbox_xyxy"]))
        m9_cfg = M9RestorationConfig(
            restoration_mode=config.m9_restoration_mode,
            detector_id=config.m9_detector_id,
            detector_runtime=config.runtime,
            enable_gfpgan=config.m9_enable_gfpgan,
            gfpgan_blend=config.m9_gfpgan_blend,
            enable_codeformer=config.m9_enable_codeformer,
            codeformer_fidelity_weights=config.m9_codeformer_weights,
            enable_multiframe_fusion=config.m9_enable_multiframe,
            enable_m7_person_zoom=True,
            prefer_m7_person_rois=bool(person_boxes_by_frame) and config.m9_manual_roi_xyxy is None,
            watermark_lead_exports=config.watermark_lead_outputs,
            runtime=config.runtime,
            device=config.device,
        )

        # Derive upper-body/head ROI from M7 person track if operator did not give explicit face ROI
        head_roi = None
        if config.m9_manual_roi_xyxy is not None:
            head_roi = [float(v) for v in config.m9_manual_roi_xyxy]
        elif person_rois:
            pb = person_rois[0]["working_bbox_xyxy"]
            head_roi = [pb[0], pb[1], pb[2], pb[1] + max(16.0, 0.45 * (pb[3] - pb[1]))]

        if config.m9_enable_multiframe and len(working_bgr) >= 2 and config.m9_manual_roi_xyxy is None:
            res9 = m9_adapter.restore_stream(
                M9StreamInput(
                    source_path=str(clean_clip_path),
                    output_dir=str(m9_dir),
                    start_frame=0,
                    end_frame=len(working_bgr) - 1,
                    sample_stride=1,
                    m7_person_boxes_by_frame=person_boxes_by_frame or None,
                    source_artifact_tier=effective_tier,
                    export_formats=["h264_mp4"],
                ),
                m9_cfg,
                job_id=f"m9_{run_id[:8]}",
            )
            for ob in res9.observations:
                obd = ob.model_dump()
                f_idx = int(ob.frame_indices_used[0]) if ob.frame_indices_used else int(ob.detection.frame_index)
                li = max(0, min(len(working_bgr) - 1, f_idx))
                obd["source_frame_bbox_xyxy"] = _to_source_box(li, list(ob.detection.bbox_xyxy))
                m9_results.append(obd)
            for art in res9.artifacts:
                ap = Path(art["path"])
                if ap.is_file():
                    artifacts.append(
                        register_integrated_artifact(
                            db,
                            evidence_ref=evidence_ref,
                            run_id=run_id,
                            role=f"m9_{art.get('role', 'output')}",
                            module="M9",
                            stage="M9_FACIAL_RESTORATION",
                            file_path=ap,
                            format_kind="image/png" if ap.suffix.lower() == ".png" else "video/mp4",
                            tier=effective_tier,
                            determinism_class=effective_det,
                            provenance_class="face_restoration_non_biometric",
                            watermarked=(effective_tier == "lead" and config.watermark_lead_outputs),
                            operator=operator,
                        )
                    )
        else:
            li = int(person_rois[0].get("local_frame_index", 0)) if person_rois else 0
            res9 = m9_adapter.enhance_face(
                M9FaceInput(
                    frame=working_bgr[li],
                    frame_index=frame_indices[li],
                    pts_us=pts_us_list[li],
                    bit_depth=evidence_ref.bit_depth,
                    color_space=evidence_ref.color_space,
                    manual_bbox_xyxy=config.m9_manual_roi_xyxy,
                    roi_xyxy=head_roi,
                    m4_transforms=m4_dicts if m4_dicts else None,
                    m7_person_track_id=person_rois[0].get("track_id") if person_rois else None,
                    source_sha256=evidence_ref.source_sha256,
                    source_artifact_tier=effective_tier,
                ),
                m9_cfg,
            )
            for ob in res9.observations:
                obd = ob.model_dump()
                obd["source_frame_bbox_xyxy"] = _to_source_box(li, list(ob.detection.bbox_xyxy))
                m9_results.append(obd)

        stages_executed.append("M9")
        upstream_step_ids.append(f"m9:{config.m9_restoration_mode}")
        timings_ms["m9_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if config.unload_after_stage:
            unload_all_model_caches("m9")

    # 7. Export final visual derivatives (H.264 / H.265 MP4 + manifest) & verify raw source immutability
    export_frames = (
        [_watermark_lead_banner(fr) for fr in working_bgr]
        if (effective_tier == "lead" and config.watermark_lead_outputs)
        else working_bgr
    )
    for fmt in config.export_formats:
        ext_path = run_dir / f"integrated_{config.workflow.value}_{fmt}.mp4"
        encode_frames_mp4(export_frames, pts_us_list, ext_path, fps=evidence_ref.fps, codec_kind=fmt)
        artifacts.append(
            register_integrated_artifact(
                db,
                evidence_ref=evidence_ref,
                run_id=run_id,
                role=f"workflow_video_{fmt}",
                module="M3_ORCHESTRATOR",
                stage=config.workflow.value,
                file_path=ext_path,
                format_kind="video/mp4",
                tier=effective_tier,
                determinism_class=effective_det,
                provenance_class="integrated_pipeline_output",
                watermarked=(effective_tier == "lead" and config.watermark_lead_outputs),
                warnings=warnings[:5],
                operator=operator,
            )
        )

    # Verify original source file has never been modified
    EvidenceReader().verify_path(evidence_ref.source_path, evidence_ref.source_sha256)

    timings_ms["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
    mem_chk = enforce_memory_budget(max_rss_mb=6144.0)
    peak_rss = float((mem_chk or {}).get("rss_after_mb", psutil.Process().memory_info().rss / (1024.0 * 1024.0)))

    manifest_path = run_dir / "integrated_manifest.json"
    result = IntegratedWorkflowResult(
        run_id=run_id,
        workflow=config.workflow.value,
        status="completed",
        evidence=evidence_ref,
        effective_tier=effective_tier,
        effective_determinism=effective_det,
        biometric_identity_enabled=False,
        frames_processed=len(working_bgr),
        source_unmodified=True,
        stages_executed=stages_executed,
        transforms=transforms,
        m5_summary=m5_summary,
        m6_summary=m6_summary,
        m7_summary=m7_summary,
        m8_results=m8_results,
        m9_results=m9_results,
        artifacts=artifacts,
        warnings=list(dict.fromkeys(warnings)),
        timings_ms=timings_ms,
        peak_rss_mb=round(peak_rss, 2),
        manifest_path=str(manifest_path),
    )
    manifest_path.write_text(json.dumps(result.model_dump(), indent=2), encoding="utf-8")
    register_integrated_artifact(
        db,
        evidence_ref=evidence_ref,
        run_id=run_id,
        role="workflow_manifest_json",
        module="M3_ORCHESTRATOR",
        stage=config.workflow.value,
        file_path=manifest_path,
        format_kind="application/json",
        tier=effective_tier,
        determinism_class=effective_det,
        provenance_class="integrated_pipeline_manifest",
        watermarked=False,
        operator=operator,
    )
    return result
