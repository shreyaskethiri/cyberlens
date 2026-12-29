"""Unified Goal Coordinator connecting M1-M2 intake, adaptive/manual preprocessing (M4-M6), and M7/M8/M9 analysis."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

from forensic_workbench.adapters.media_proxy import sha256_file
from forensic_workbench.backend.config import ARTIFACTS_DIR
from forensic_workbench.backend.state import get_evidence


_VALID_OBJECTIVES = ("objects_people", "plates", "faces")


def normalize_objectives(objectives: Optional[List[str]], goal_fallback: Optional[str] = None) -> List[str]:
    out: List[str] = []
    for raw in objectives or []:
        tok = str(raw).strip().lower()
        if tok in ("object", "objects", "person", "people", "objects_people", "m7"):
            norm = "objects_people"
        elif tok in ("plate", "plates", "number_plate", "number_plates", "m8"):
            norm = "plates"
        elif tok in ("face", "faces", "face_region", "face_regions", "m9"):
            norm = "faces"
        else:
            continue
        if norm not in out:
            out.append(norm)
    if not out and goal_fallback:
        g = str(goal_fallback).strip().lower()
        if g in ("find_plates", "m8_find_plates"):
            return ["plates"]
        if g in ("find_faces", "m9_find_faces"):
            return ["faces"]
        if g in ("find_faces_and_plates", "find_plates_and_faces", "m8_m9_find_faces_and_plates"):
            return ["plates", "faces"]
    return out or ["objects_people", "plates"]


def _safe_artifact_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    from forensic_workbench.adapters.m5_m9_adapter import _safe_url_for
    return _safe_url_for(path_str)


def run_unified_goal_analysis(
    session_id: str,
    evidence_id: str,
    *,
    objectives: Optional[List[str]] = None,
    mode: str = "automatic",
    manual_steps: Optional[List[Dict[str, Any]]] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    roi_xyxy: Optional[List[float]] = None,
    settings: Optional[Dict[str, Any]] = None,
    source_path_override: Optional[str] = None,
    input_artifact_id: Optional[str] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    cancel_event: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one unified Goal-1 root analysis job across selected objectives and preprocessing policy."""
    from m5_standalone.metrics.analyzer import analyze_video_sample
    from m5_standalone.video.io import probe_video, sample_video_frames
    from forensic_workbench.adapters.decision_engine import (
        DecisionRecorder,
        ProcessingExecutor,
        ProcessingPlanner,
        QualityEvaluator,
        QualityProfiler,
        ResourceManager,
    )
    from forensic_workbench.adapters.goal_adaptive_engine import (
        _check_cancel,
        _is_cancel_exc,
        run_m8_find_plates_goal,
        run_m8_m9_find_faces_and_plates_goal,
        run_m9_find_faces_goal,
    )
    from forensic_workbench.adapters.m5_m9_adapter import (
        run_m7_analysis_evidence,
        run_manual_preprocess_evidence,
    )

    t0 = time.perf_counter()
    proc = psutil.Process()
    ev = get_evidence(session_id, evidence_id)
    orig_src = Path(ev["source_path"])
    if not orig_src.is_file():
        raise FileNotFoundError(f"Original evidence file missing: {orig_src}")
    sha_before = str(ev["sha256"])
    if sha256_file(orig_src).lower() != sha_before.lower():
        raise ValueError("Source evidence SHA-256 mismatch before analysis")

    selected_objs = normalize_objectives(objectives)
    want_objects = "objects_people" in selected_objs
    want_plates = "plates" in selected_objs
    want_faces = "faces" in selected_objs
    eff_mode = "manual" if str(mode or "").strip().lower() == "manual" else "automatic"
    cfg = dict(settings or {})
    allow_lead = bool(cfg.get("allow_ai_lead", False))
    processing_profile = str(cfg.get("processing_profile") or "balanced").strip().lower()
    simulate_fail = str(cfg.get("simulate_branch_failure") or "").strip().lower()

    recorder = DecisionRecorder()
    recorder.record(
        "M1_M2_INTAKE",
        "VERIFIED_ORIGINAL_READ_ONLY",
        f"Verified original SHA-256 ({sha_before[:12]}...) prior to objective execution.",
        plain_summary=f"Source footage '{ev['filename']}' verified read-only before processing.",
    )

    stage_steps: List[Dict[str, Any]] = [
        {"id": "intake", "label": "Footage verified", "status": "done"},
        {"id": "profile", "label": "Checking lighting, contrast & clarity", "status": "running"},
        {"id": "m4", "label": "Geometry and camera movement", "status": "pending"},
        {"id": "m5", "label": "Visibility improvement", "status": "pending"},
        {"id": "m6", "label": "Detail recovery", "status": "pending"},
        {"id": "prep", "label": "Conditional footage enhancement", "status": "pending"},
        {"id": "scan", "label": "Scanning objects, plates & faces", "status": "pending"},
        {"id": "review", "label": "Finalizing evidence-linked results", "status": "pending"},
    ]

    def _set_step(step_id: str, status: str, detail: Optional[str] = None) -> None:
        for s in stage_steps:
            if s["id"] == step_id:
                s["status"] = status
                if detail:
                    s["detail"] = detail

    def _emit(stage: str, pct: float, extra: Optional[Dict[str, Any]] = None) -> None:
        if not progress_cb:
            return
        payload = {
            "stage": stage,
            "progress_pct": round(float(min(97.0, max(0.0, pct))), 1),
            "stage_steps": [dict(s) for s in stage_steps],
        }
        if extra:
            payload.update(extra)
        progress_cb(payload)

    _emit("Checking footage visibility & quality", 3.0)
    _check_cancel(cancel_check)

    # ------------------------------------------------------------------
    # Phase 1: Quality profiling & bounded preprocessing decision
    # ------------------------------------------------------------------
    effective_src_path: str = str(source_path_override or orig_src)
    branch_sf = int(start_frame or 0)
    branch_ef = int(end_frame) if end_frame is not None else None
    source_frame_offset = 0
    frame_mapping_available = True
    preprocessing_summary: Dict[str, Any] = {
        "mode": eff_mode,
        "applied": False,
        "preset_name": None,
        "input_artifact_id": input_artifact_id,
        "derived_video_url": None,
        "applied_operations": [],
        "skipped_operations": [],
        "analysis_summary": {},
    }
    all_artifacts: List[Dict[str, Any]] = []

    if source_path_override:
        preprocessing_summary["applied"] = True
        preprocessing_summary["preset_name"] = "Selected Derived Artifact"
        preprocessing_summary["derived_video_url"] = _safe_artifact_url(source_path_override)
        _set_step("profile", "done")
        for module_id in ("m4", "m5", "m6"):
            _set_step(module_id, "skipped", "Selected derivative used; stage not repeated")
        _set_step("prep", "done", "Used chained derivative")
        _set_step("scan", "running")
        recorder.record(
            "PREPROCESSING_INPUT",
            "USE_SUPPLIED_DERIVED_ARTIFACT",
            f"Operator chained verified derived artifact {input_artifact_id or Path(source_path_override).name}.",
        )
    elif eff_mode == "manual" and manual_steps and any(isinstance(s, dict) and s.get("enabled", True) for s in manual_steps):
        _set_step("profile", "done")
        _set_step("prep", "running")
        _emit("Running manual preprocessing recipe", 10.0)
        prep_res = run_manual_preprocess_evidence(
            session_id,
            evidence_id,
            start_frame=branch_sf,
            end_frame=branch_ef,
            steps=manual_steps,
            allow_lead=allow_lead,
            watermark_lead=bool(cfg.get("watermark_lead_outputs", True)),
            progress_cb=lambda evp: _emit(
                f"Manual recipe: {evp.get('stage') or 'processing'}",
                10.0 + float(evp.get("progress_pct") or 0.0) * 0.22,
            ),
            cancel_event=cancel_event,
            cancel_check=cancel_check,
        )
        chain_art = next((a for a in prep_res.get("artifacts", []) if str(a.get("path", "")).lower().endswith(".mkv") and a.get("usable_as_input") is True), None)
        if chain_art is None:
            chain_art = next((a for a in prep_res.get("artifacts", []) if str(a.get("path", "")).lower().endswith(".mp4") and a.get("usable_as_input") is True), None)
        if (not prep_res.get("eligible_for_detection") or not prep_res.get("frame_mapping_available", True)
                or not chain_art or not chain_art.get("path") or not Path(str(chain_art["path"])).is_file()):
            raise RuntimeError("Manual preprocessing did not produce a verified, frame-mapped analysis derivative")
        effective_src_path = str(chain_art["path"])
        source_frame_offset = int(prep_res.get("source_frame_offset") or 0)
        frame_mapping_available = True
        branch_sf = 0
        branch_ef = None
        preprocessing_summary.update({
            "applied": True,
            "preset_name": prep_res.get("preset_name") or "Manual Recipe",
            "derived_video_url": prep_res.get("video_url"),
            "derived_sha256": sha256_file(Path(effective_src_path)) if effective_src_path != str(orig_src) else None,
            "applied_operations": prep_res.get("applied_operations") or [],
            "skipped_operations": prep_res.get("skipped_operations") or [],
            "warnings": prep_res.get("warnings") or [],
        })
        all_artifacts.extend(prep_res.get("artifacts") or [])
        _set_step("prep", "done", f"Applied {len(preprocessing_summary['applied_operations'])} ops")
        for module_id in ("m4", "m5", "m6"):
            applied_here = any(str(op.get("module") or "").lower() == module_id for op in preprocessing_summary["applied_operations"])
            _set_step(module_id, "done" if applied_here else "skipped", "Executed in operator order" if applied_here else "Not selected")
        _set_step("scan", "running")
        recorder.record(
            "PREPROCESSING_MANUAL",
            "APPLIED_MANUAL_RECIPE",
            f"Applied {len(preprocessing_summary['applied_operations'])} manual operation(s) in operator order.",
            actions=[str(o.get("operation")) for o in preprocessing_summary["applied_operations"]],
        )
    else:
        # Automatic mode: multi-segment quality profiling -> resource check -> justified planning -> conditional execution & verification
        prof = QualityProfiler().profile_video(orig_src, max_samples=48)
        res_info = ResourceManager().inspect()
        plan = ProcessingPlanner().build_plan(
            prof,
            selected_objs,
            processing_profile=processing_profile,
            enable_auto_restoration=bool(cfg.get("enable_auto_restoration", True)),
            force_global_preprocess=bool(cfg.get("force_global_preprocess", False)),
            allow_lead=allow_lead,
            resources=res_info,
        )
        preprocessing_summary["analysis_summary"] = prof
        preprocessing_summary["resource_snapshot"] = res_info
        _set_step("profile", "done", f"Degradations: {', '.join(prof['degradations'])}")
        recorder.record(
            "QUALITY_PROFILER",
            "PROFILED_MULTI_SEGMENT",
            (
                f"Sampled {len(prof['sampled_indices'])} frames across clip: brightness={prof['luminance_mean']:.2f}, "
                f"contrast={prof['rms_contrast']:.2f}, sharpness={prof['sharpness_lap_var']:.1f}, noise={prof['noise_mad']:.2f}."
            ),
            metrics=prof,
        )
        recorder.record(
            "M4_GEOMETRY",
            "WITHHELD_GLOBAL_STABILIZATION",
            "Sparse interframe shift samples cannot establish a reliable full-sequence camera transform; original geometry retained for the automatic scan.",
            metrics={"sampled_interframe_shift_px": prof.get("interframe_shift_px"), "sample_count": len(prof.get("sampled_indices") or [])},
        )
        _set_step("m4", "skipped", "No verified full-sequence transform")
        recorder.record(
            "M6_DETAIL",
            "PLANNED_GLOBAL_DEBLOCK" if plan.get("apply_detail_cleanup") else "RESERVED_FOR_LOCAL_TARGET_RECOVERY",
            "Global deblocking selected from measured compression evidence." if plan.get("apply_detail_cleanup") else "No global detail operation justified; local target recovery remains available when independently supported.",
            metrics={"blocking_score": prof.get("blocking_score"), "sharpness_lap_var": prof.get("sharpness_lap_var")},
        )

        if plan["apply_global_preprocess"]:
            _set_step("prep", "running")
            _emit("Applying justified low-light / visibility enhancement", 10.0)
            prep_res = ProcessingExecutor().execute(
                session_id,
                evidence_id,
                start_frame=branch_sf,
                end_frame=branch_ef,
                plan=plan,
                progress_cb=lambda evp: _emit(
                    f"Automatic visibility prep: {evp.get('stage') or 'processing'}",
                    10.0 + float(evp.get("progress_pct") or 0.0) * 0.22,
                ),
                cancel_event=cancel_event,
                cancel_check=cancel_check,
            )
            chain_art = next((a for a in prep_res.get("artifacts", []) if str(a.get("path", "")).lower().endswith(".mkv") and a.get("usable_as_input") is True), None)
            if chain_art is None:
                chain_art = next((a for a in prep_res.get("artifacts", []) if str(a.get("path", "")).lower().endswith(".mp4") and a.get("usable_as_input") is True), None)
            eval_report: Optional[Dict[str, Any]] = None
            if chain_art and chain_art.get("path") and Path(str(chain_art["path"])).is_file():
                cand_path = Path(str(chain_art["path"]))
                eval_report = QualityEvaluator().compare(orig_src, cand_path, max_samples=5)
                preprocessing_summary["quality_evaluation"] = eval_report
                if eval_report["accepted"] and prep_res.get("eligible_for_detection") and prep_res.get("frame_mapping_available", True):
                    effective_src_path = str(cand_path)
                    source_frame_offset = int(prep_res.get("source_frame_offset") or 0)
                    frame_mapping_available = bool(prep_res.get("frame_mapping_available", True))
                    branch_sf = 0
                    branch_ef = None
                    _set_step("prep", "done", eval_report["verdict_note"])
                else:
                    _set_step(
                        "prep", "skipped",
                        "Reverted enhancement: frame mapping or derivative eligibility unverified"
                        if eval_report["accepted"] else "Reverted enhancement after quality check",
                    )
            else:
                _set_step("prep", "skipped", "No playable derivative produced")
            derivative_accepted = effective_src_path != str(orig_src)
            preprocessing_summary.update({
                "applied": derivative_accepted,
                "preset_name": prep_res.get("preset_name") or "Metric-Guided Low-Light Preset",
                "derived_video_url": prep_res.get("video_url") if derivative_accepted else None,
                "derived_sha256": sha256_file(Path(effective_src_path)) if derivative_accepted else None,
                "applied_operations": (prep_res.get("applied_operations") or []) if derivative_accepted else [],
                "attempted_operations": (prep_res.get("applied_operations") or []) if not derivative_accepted else [],
                "skipped_operations": prep_res.get("skipped_operations") or [],
                "warnings": prep_res.get("warnings") or [],
            })
            all_artifacts.extend(prep_res.get("artifacts") or [])
            for module_id in ("m5", "m6"):
                executed_here = any(str(op.get("module") or "").lower() == module_id for op in preprocessing_summary["applied_operations"])
                _set_step(module_id, "done" if executed_here else "skipped", "Applied to selected derivative" if executed_here else "No accepted derivative")
            recorder.record(
                "PREPROCESSING_AUTOMATIC",
                "APPLIED_GLOBAL_M5_FOR_LOW_LIGHT" if effective_src_path != str(orig_src) else "WITHHELD_AFTER_EVALUATION",
                plan["reason"] + (f" Evaluation: {eval_report['verdict_note']}" if eval_report else ""),
                actions=[str(o.get("operation")) for o in preprocessing_summary["applied_operations"]],
                metrics=(eval_report or {}).get("deltas") or {},
            )
        else:
            _set_step("prep", "skipped", "Source quality suitable; preserved originals")
            _set_step("m5", "skipped", "Global correction withheld")
            _set_step("m6", "skipped", "Global detail recovery withheld")
            recorder.record(
                "PREPROCESSING_AUTOMATIC",
                "RETAINED_ORIGINAL_WITH_LOCAL_RECOVERY",
                plan["reason"],
                actions=["Pass-2 local crop recovery enabled"],
                metrics={"degradations": prof["degradations"]},
            )
        _set_step("scan", "running")

    _check_cancel(cancel_check)

    # ------------------------------------------------------------------
    # Phase 2: Execute requested objectives through existing engines
    # ------------------------------------------------------------------
    override_for_branch: Optional[str] = effective_src_path if effective_src_path != str(orig_src) else None
    branch_statuses: Dict[str, str] = {obj: "SKIPPED" for obj in _VALID_OBJECTIVES}
    branch_errors: Dict[str, str] = {}
    objects_people_result: Optional[Dict[str, Any]] = None
    m8_result: Optional[Dict[str, Any]] = None
    m9_result: Optional[Dict[str, Any]] = None
    shared_execution_stats: Dict[str, Any] = {}
    frames_processed_max = 0

    def _remap_frame(f_idx: Optional[int]) -> Optional[int]:
        if f_idx is None:
            return None
        return int(f_idx) + source_frame_offset if frame_mapping_available else int(f_idx)

    # Run Plate / Face branches (shared pass if both are selected)
    if want_plates and want_faces:
        if simulate_fail in ("plates", "faces"):
            if simulate_fail == "plates":
                branch_statuses["plates"] = "FAILED"
                branch_errors["plates"] = "Simulated plate branch fault for partial-failure verification"
                try:
                    m9_cfg = dict(cfg.get("m9") or {})
                    m9_result = run_m9_find_faces_goal(
                        session_id, evidence_id,
                        start_frame=branch_sf, end_frame=branch_ef, sample_stride=sample_stride, roi_xyxy=roi_xyxy,
                        enable_gfpgan=bool(m9_cfg.get("enable_gfpgan", False)),
                        enable_codeformer=bool(m9_cfg.get("enable_codeformer", False)),
                        source_path_override=override_for_branch,
                        progress_cb=lambda evp: _emit(f"Faces: {evp.get('stage') or ''}", 35.0 + float(evp.get("progress_pct") or 0.0) * 0.45),
                        cancel_check=cancel_check,
                    )
                    branch_statuses["faces"] = str(m9_result.get("goal_outcome") or "COMPLETED")
                    all_artifacts.extend(m9_result.get("artifacts") or [])
                except Exception as exc:
                    if _is_cancel_exc(exc, cancel_check):
                        raise
                    branch_statuses["faces"] = "FAILED"
                    branch_errors["faces"] = str(exc)
            else:
                branch_statuses["faces"] = "FAILED"
                branch_errors["faces"] = "Simulated face branch fault for partial-failure verification"
                try:
                    m8_result = run_m8_find_plates_goal(
                        session_id, evidence_id,
                        start_frame=branch_sf, end_frame=branch_ef, sample_stride=sample_stride, roi_xyxy=roi_xyxy,
                        allow_ai_lead_crop=allow_lead,
                        source_path_override=override_for_branch,
                        progress_cb=lambda evp: _emit(f"Plates: {evp.get('stage') or ''}", 35.0 + float(evp.get("progress_pct") or 0.0) * 0.45),
                        cancel_check=cancel_check,
                    )
                    branch_statuses["plates"] = str(m8_result.get("goal_outcome") or "COMPLETED")
                    all_artifacts.extend(m8_result.get("artifacts") or [])
                except Exception as exc:
                    if _is_cancel_exc(exc, cancel_check):
                        raise
                    branch_statuses["plates"] = "FAILED"
                    branch_errors["plates"] = str(exc)
        else:
            try:
                m8_sub = dict(cfg.get("m8") or {})
                m9_sub = dict(cfg.get("m9") or {})
                if allow_lead and "allow_ai_lead_crop" not in m8_sub:
                    m8_sub["allow_ai_lead_crop"] = True
                comb = run_m8_m9_find_faces_and_plates_goal(
                    session_id,
                    evidence_id,
                    start_frame=branch_sf,
                    end_frame=branch_ef,
                    sample_stride=sample_stride,
                    roi_xyxy=roi_xyxy,
                    m8_settings=m8_sub,
                    m9_settings=m9_sub,
                    adaptive_quiet_schedule=bool(cfg.get("adaptive_quiet_schedule", True)),
                    pass2_sparse_seek=bool(cfg.get("pass2_sparse_seek", True)),
                    ocr_early_stop=bool(cfg.get("ocr_early_stop", True)),
                    source_path_override=override_for_branch,
                    progress_cb=lambda evp: _emit(
                        str(evp.get("stage") or "Scanning plates & faces"),
                        34.0 + float(evp.get("progress_pct") or 0.0) * 0.48,
                    ),
                    cancel_check=cancel_check,
                )
                shared_execution_stats = comb.get("shared_execution") or {}
                frames_processed_max = max(frames_processed_max, int(comb.get("frames_processed") or 0))
                m8_result = comb.get("m8_result")
                m9_result = comb.get("m9_result")
                if m8_result:
                    if m8_result.get("status") == "FAILED":
                        branch_statuses["plates"] = "FAILED"
                        branch_errors["plates"] = str(m8_result.get("error") or "M8 branch failed")
                    else:
                        branch_statuses["plates"] = str(m8_result.get("goal_outcome") or "COMPLETED")
                if m9_result:
                    if m9_result.get("status") == "FAILED":
                        branch_statuses["faces"] = "FAILED"
                        branch_errors["faces"] = str(m9_result.get("error") or "M9 branch failed")
                    else:
                        branch_statuses["faces"] = str(m9_result.get("goal_outcome") or "COMPLETED")
                all_artifacts.extend(comb.get("artifacts") or [])
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                branch_statuses["plates"] = "FAILED"
                branch_statuses["faces"] = "FAILED"
                branch_errors["plates"] = str(exc)
                branch_errors["faces"] = str(exc)

    elif want_plates:
        if simulate_fail == "plates":
            branch_statuses["plates"] = "FAILED"
            branch_errors["plates"] = "Simulated plate branch fault for partial-failure verification"
        else:
            try:
                m8_sub = dict(cfg.get("m8") or {})
                m8_result = run_m8_find_plates_goal(
                    session_id,
                    evidence_id,
                    start_frame=branch_sf,
                    end_frame=branch_ef,
                    sample_stride=sample_stride,
                    roi_xyxy=roi_xyxy,
                    allow_ai_lead_crop=bool(m8_sub.get("allow_ai_lead_crop", allow_lead)),
                    source_path_override=override_for_branch,
                    progress_cb=lambda evp: _emit(
                        f"Number plates: {evp.get('stage') or ''}",
                        34.0 + float(evp.get("progress_pct") or 0.0) * 0.45,
                    ),
                    cancel_check=cancel_check,
                )
                branch_statuses["plates"] = str(m8_result.get("goal_outcome") or "COMPLETED")
                frames_processed_max = max(frames_processed_max, int((m8_result.get("coverage") or {}).get("frames_decoded_count") or 0))
                all_artifacts.extend(m8_result.get("artifacts") or [])
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                branch_statuses["plates"] = "FAILED"
                branch_errors["plates"] = str(exc)

    elif want_faces:
        if simulate_fail == "faces":
            branch_statuses["faces"] = "FAILED"
            branch_errors["faces"] = "Simulated face branch fault for partial-failure verification"
        else:
            try:
                m9_sub = dict(cfg.get("m9") or {})
                m9_result = run_m9_find_faces_goal(
                    session_id,
                    evidence_id,
                    start_frame=branch_sf,
                    end_frame=branch_ef,
                    sample_stride=sample_stride,
                    roi_xyxy=roi_xyxy,
                    enable_gfpgan=bool(m9_sub.get("enable_gfpgan", False)),
                    enable_codeformer=bool(m9_sub.get("enable_codeformer", False)),
                    source_path_override=override_for_branch,
                    progress_cb=lambda evp: _emit(
                        f"Face regions: {evp.get('stage') or ''}",
                        34.0 + float(evp.get("progress_pct") or 0.0) * 0.45,
                    ),
                    cancel_check=cancel_check,
                )
                branch_statuses["faces"] = str(m9_result.get("goal_outcome") or "COMPLETED")
                frames_processed_max = max(frames_processed_max, int((m9_result.get("coverage") or {}).get("frames_decoded_count") or 0))
                all_artifacts.extend(m9_result.get("artifacts") or [])
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                branch_statuses["faces"] = "FAILED"
                branch_errors["faces"] = str(exc)

    _check_cancel(cancel_check)

    # Objects / people detection branch (M7 yolox_nano ONNX Runtime + ByteTrack)
    if want_objects:
        if simulate_fail == "objects_people":
            branch_statuses["objects_people"] = "FAILED"
            branch_errors["objects_people"] = "Simulated objects/people branch fault for partial-failure verification"
        else:
            try:
                base_pct = 82.0 if (want_plates or want_faces) else 30.0
                span_pct = 14.0 if (want_plates or want_faces) else 62.0
                tgrp = str(cfg.get("object_target_group") or "all")
                pconf = float(cfg.get("object_conf_threshold") or 0.25)
                objects_people_result = run_m7_analysis_evidence(
                    session_id,
                    evidence_id,
                    model_id=str(cfg.get("object_model_id") or "yolox_nano"),
                    runtime="onnxruntime",
                    target_group=tgrp,
                    custom_classes=[],
                    tracker_type="bytetrack",
                    motion_method="none",
                    conf_threshold=pconf,
                    start_frame=branch_sf,
                    end_frame=branch_ef,
                    sample_stride=sample_stride,
                    source_path_override=override_for_branch,
                    progress_cb=lambda evp: _emit(
                        f"Objects & people: {evp.get('stage') or 'tracking'}",
                        base_pct + (float(evp.get("progress_pct") or 0.0) / 100.0) * span_pct,
                    ),
                    cancel_event=cancel_event,
                )
                det_cnt = int(objects_people_result.get("detection_count") or 0)
                branch_statuses["objects_people"] = "NO_CANDIDATE_FOUND" if det_cnt == 0 else "COMPLETED"
                all_artifacts.extend(objects_people_result.get("artifacts") or [])
                sum_frames = int(((objects_people_result.get("telemetry") or {}).get("summary") or {}).get("frames_processed") or 0)
                frames_processed_max = max(frames_processed_max, sum_frames)
            except Exception as exc:
                if _is_cancel_exc(exc, cancel_check):
                    raise
                branch_statuses["objects_people"] = "FAILED"
                branch_errors["objects_people"] = str(exc)

    # Remap frame indices back to original frame coordinates if trimmed derived start_frame > 0
    if source_frame_offset > 0 and frame_mapping_available:
        if m8_result and isinstance(m8_result.get("observations"), list):
            for obs in m8_result["observations"]:
                if obs.get("best_source_frame_index") is not None:
                    obs["best_source_frame_index"] = _remap_frame(obs["best_source_frame_index"])
        if m9_result and isinstance(m9_result.get("observations"), list):
            for obs in m9_result["observations"]:
                if obs.get("best_source_frame_index") is not None:
                    obs["best_source_frame_index"] = _remap_frame(obs["best_source_frame_index"])
        if objects_people_result and isinstance(objects_people_result.get("detections"), list):
            for det in objects_people_result["detections"]:
                if det.get("frame_index") is not None:
                    det["frame_index"] = _remap_frame(det["frame_index"])

    sha_after = sha256_file(orig_src)
    if sha_after.lower() != sha_before.lower():
        raise ValueError("Source SHA-256 changed during unified analysis")

    req_statuses = [branch_statuses[obj] for obj in selected_objs]
    failed_objs = [obj for obj in selected_objs if branch_statuses[obj] == "FAILED"]
    if len(failed_objs) == len(selected_objs):
        raise RuntimeError("All requested objectives failed: " + "; ".join(f"{o}: {branch_errors.get(o)}" for o in failed_objs))

    unified_status = "PARTIAL_FAILURE" if failed_objs else "COMPLETED"
    partial_reason = "; ".join(f"{o}: {branch_errors.get(o)}" for o in failed_objs) if failed_objs else None

    out_dir = ARTIFACTS_DIR / f"goal_unified_{uuid.uuid4().hex[:10]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "unified_goal_decision_trace.json"

    eff_tier = "evidentiary"
    if (
        (m8_result and m8_result.get("effective_tier") == "lead")
        or (m9_result and m9_result.get("effective_tier") == "lead")
        or any(s.get("tier") == "lead" for s in (preprocessing_summary.get("applied_operations") or []))
    ):
        eff_tier = "lead"

    _set_step("scan", "done")
    _set_step("review", "done")
    _emit("Finalizing evidence-linked results", 97.0)
    recorder.record(
        "OBJECTIVE_EXECUTION_SUMMARY",
        unified_status,
        f"Completed objectives {selected_objs} with statuses {branch_statuses}.",
        metrics={"frames_processed": frames_processed_max, "shared_execution": shared_execution_stats},
    )
    decision_trace = recorder.entries()

    unified_payload: Dict[str, Any] = {
        "goal": "unified_analysis",
        "objectives": selected_objs,
        "mode": eff_mode,
        "processing_profile": processing_profile,
        "unified_status": unified_status,
        "partial_failure_reason": partial_reason,
        "branch_statuses": branch_statuses,
        "branch_errors": branch_errors,
        "effective_tier": eff_tier,
        "effective_determinism": "D2" if (m9_result and m9_result.get("effective_determinism") == "D2") else "D1",
        "source_frame_offset": source_frame_offset,
        "frame_mapping_available": frame_mapping_available,
        "stage_steps": stage_steps,
        "preprocessing_summary": preprocessing_summary,
        "decision_trace": decision_trace,
        "objects_people_result": objects_people_result,
        "m8_result": m8_result,
        "m9_result": m9_result,
        "shared_execution": shared_execution_stats,
        "source_integrity": {
            "source_path": str(orig_src),
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": True,
            "effective_input_path": effective_src_path,
        },
        "frames_processed": frames_processed_max,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "artifacts": all_artifacts,
    }

    trace_path.write_text(
        json.dumps(
            {
                "goal": "unified_analysis",
                "objectives": selected_objs,
                "mode": eff_mode,
                "unified_status": unified_status,
                "branch_statuses": branch_statuses,
                "decision_trace": decision_trace,
                "preprocessing_summary": preprocessing_summary,
                "source_integrity": unified_payload["source_integrity"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    all_artifacts.append({
        "role": "UNIFIED_GOAL_TRACE_JSON",
        "path": str(trace_path),
        "url": _safe_artifact_url(str(trace_path)),
        "sha256": sha256_file(trace_path),
        "size_bytes": trace_path.stat().st_size,
    })

    # Also promote primary visual MP4/image up cleanly for viewer playback when derived/annotated exists
    if preprocessing_summary.get("derived_video_url"):
        unified_payload["video_url"] = preprocessing_summary["derived_video_url"]
    elif objects_people_result and objects_people_result.get("video_url"):
        unified_payload["video_url"] = objects_people_result["video_url"]

    return unified_payload
