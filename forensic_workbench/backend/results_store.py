"""Persistent Processed Result Store, Derived Artifact Registry, and Deterministic Configuration Fingerprinter."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from forensic_workbench.adapters.media_proxy import (
    artifact_url,
    extract_single_frame_png,
    sha256_file,
)
from forensic_workbench.backend.config import WORKSPACE_DIR
from forensic_workbench.backend.state import get_evidence


_RESULTS_DB_PATH = WORKSPACE_DIR / "workbench_results.db"
_DB_LOCK = threading.RLock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_conn() -> sqlite3.Connection:
    _RESULTS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_RESULTS_DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _init_db() -> None:
    with _DB_LOCK:
        with _get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workbench_results (
                    result_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    version_label TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    input_artifact_id TEXT,
                    input_sha256 TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    input_label TEXT NOT NULL,
                    module TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    scope_summary TEXT NOT NULL,
                    frame_range_json TEXT NOT NULL,
                    roi_json TEXT,
                    selected_track TEXT,
                    model_id TEXT,
                    model_weight_hash TEXT,
                    runtime TEXT,
                    version_tag TEXT NOT NULL,
                    seed INTEGER,
                    determinism_mode TEXT NOT NULL,
                    normalized_params_json TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    job_id TEXT,
                    status TEXT NOT NULL,
                    availability_note TEXT NOT NULL,
                    primary_video_path TEXT,
                    primary_video_url TEXT,
                    primary_image_path TEXT,
                    primary_image_url TEXT,
                    output_artifacts_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    warnings_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    completed_utc TEXT NOT NULL,
                    duration_ms REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wb_res_lookup "
                "ON workbench_results (session_id, evidence_id, config_fingerprint, version DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wb_res_ev_op "
                "ON workbench_results (session_id, evidence_id, operation, version DESC)"
            )
            conn.commit()


_init_db()


# ---------------------------------------------------------------------------
# Authoritative Operation Catalog Metadata (canonical defaults & naming)
# ---------------------------------------------------------------------------

OPERATION_META: Dict[str, Dict[str, Any]] = {
    "m1_format_check": {
        "module": "M1",
        "display_name": "Format Check & Container Inspection",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "clip_sample",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "run_disposable_intake": False,
            "max_timeline_frames": 120,
        },
    },
    "m2_custody_verify": {
        "module": "M2",
        "display_name": "Integrity & Custody Verification",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "bundle",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "bundle_path": None,
            "raw_video_path": None,
            "tsa_ca_file": None,
        },
    },
    "m3_single": {
        "module": "M3",
        "display_name": "Recipe Single Operation",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "operation": "clahe_gamma",
            "params": {},
            "tier": "evidentiary",
            "start_frame": 0,
            "max_frames": None,
            "seed": 42,
        },
    },
    "m3_pipeline": {
        "module": "M3",
        "display_name": "Multi-Step Recipe Pipeline",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "tier": "evidentiary",
            "nodes": [],
            "start_frame": 0,
            "max_frames": None,
            "seed": 42,
        },
    },
    "m4_p1_transform": {
        "module": "M4",
        "display_name": "Geometric Transform Evaluation",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "single_frame",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "frame_index": 0,
            "use_synthetic": True,
            "synthetic_seed": 20261120,
            "tx": 12.0,
            "ty": -6.0,
            "angle_deg": 2.5,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "resize_factor": None,
        },
    },
    "m4_p2_register": {
        "module": "M4",
        "display_name": "Feature Registration Check",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "frame_range",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "ref_frame_index": 0,
            "target_frame_index": 1,
            "use_synthetic": False,
            "synthetic_seed": 1001,
            "synthetic_kind": "affine",
            "synthetic_noise": 0.0,
            "partial_overlap": False,
            "detector": "sift",
            "estimator": "RANSAC",
            "ratio_threshold": 0.8,
            "mutual_nearest": False,
            "reproj_threshold_px": 3.0,
        },
    },
    "m4_p4_evaluate": {
        "module": "M4",
        "display_name": "Registration Reliability Gate",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "frame_pair",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "ref_frame_index": 0,
            "target_frame_index": 1,
            "use_synthetic": False,
            "synthetic_seed": 1001,
            "synthetic_kind": "affine",
            "detector": "sift",
            "force_wrong_estimate": False,
        },
    },
    "m4_p5_temporal": {
        "module": "M4",
        "display_name": "Temporal Continuity & Motion Check",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "frame_range",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "max_frames": 24,
            "osd_roi": None,
            "duplicate_tolerance": 0,
            "cut_mean_difference": 30.0,
            "gap_factor": 1.5,
            "moving_threshold": 50,
        },
    },
    "m4_p6_stabilize": {
        "module": "M4",
        "display_name": "Stabilization Preview",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "frame_range",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "max_frames": 24,
            "reference_index": 0,
            "detector": "sift",
        },
    },
    "m4_p7_interlace": {
        "module": "M4",
        "display_name": "Interlace Field Separation",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "single_frame",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "frame_index": 0,
            "declared_order": "tff",
        },
    },
    "m4_full_video": {
        "module": "M4",
        "display_name": "Stabilization & Field Correction (Full Clip)",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "playback_codec": "h264",
            "clahe_gamma": False,
            "infer_foreground": False,
            "allow_high_bit_depth_downconversion": False,
            "osd_roi": None,
            "subject_roi": None,
            "lens_calibration": None,
            "rolling_shutter_calibration": None,
            "interlace_mode": "auto",
            "interpolated_view_filter": None,
        },
    },
    "m5_analyze": {
        "module": "M5",
        "display_name": "Visibility & Lighting Diagnostics",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "clip_sample",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {"allow_ai": True},
    },
    "m5_preview": {
        "module": "M5",
        "display_name": "Visibility Preview (Single Frame)",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "single_frame",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "frame_index": 0,
            "steps": [
                {"operation": "gamma", "params": {"gamma": 1.35}},
                {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}},
            ],
            "allow_lead": False,
            "watermark_lead": True,
        },
    },
    "m5_video": {
        "module": "M5",
        "display_name": "Improve Visibility (Video Restoration)",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "steps": [
                {"operation": "gamma", "params": {"gamma": 1.35}},
                {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}},
            ],
            "allow_lead": False,
            "watermark_lead": True,
        },
    },
    "auto_preprocess": {
        "module": "M5",
        "display_name": "Automatic Footage Preprocessing",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "allow_lead": False,
            "watermark_lead": True,
            "apply_detail_cleanup": False,
            "enable_stabilization": False,
            "export_formats": ["h264_mp4"],
        },
    },
    "manual_preprocess": {
        "module": "M5",
        "display_name": "Manual Footage Preprocessing",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "steps": [
                {"module": "M5", "operation": "gamma", "enabled": True, "params": {"gamma": 1.35, "luminance_only": True}},
                {"module": "M5", "operation": "clahe", "enabled": True, "params": {"clip_limit": 2.0, "tile_size": 8, "strength": 1.0}},
            ],
            "allow_lead": False,
            "watermark_lead": True,
            "export_formats": ["h264_mp4"],
        },
    },
    "m6_preview": {
        "module": "M6",
        "display_name": "Detail Restoration Preview (Single Frame)",
        "concurrency_class": "light",
        "algorithm_version": "1.0.0",
        "default_scope": "single_frame",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "frame_index": 0,
            "steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}],
            "enable_multiframe": False,
            "allow_lead": False,
            "watermark_lead": True,
        },
    },
    "m6_video": {
        "module": "M6",
        "display_name": "Enhance Details (Video Restoration)",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "steps": [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}],
            "allow_lead": False,
            "watermark_lead": True,
        },
    },
    "m7_analyze": {
        "module": "M7",
        "display_name": "Object Detection & Tracking",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": False,
        "uses_track": False,
        "defaults": {
            "model_id": "yolox_nano",
            "runtime": "onnxruntime",
            "target_group": "all",
            "custom_classes": [],
            "tracker_type": "bytetrack",
            "motion_method": "none",
            "flow_method": "lucas_kanade",
            "conf_threshold": 0.25,
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
        },
    },
    "m8_alpr": {
        "module": "M8",
        "display_name": "Number Plate Reading (ALPR)",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "restoration_mode": "compare_all",
            "ocr_engine": "ppocr_v4_rec",
            "manual_bbox_xyxy": None,
        },
    },
    "m8_find_plates": {
        "module": "M8",
        "display_name": "Find Number Plates (Adaptive Goal)",
        "concurrency_class": "heavy",
        "algorithm_version": "2.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "roi_xyxy": None,
            "retry_policy": "adaptive",
            "retry_budget_intervals": 12,
            "retry_budget_crops": 36,
            "retry_budget_ocr_calls": 96,
            "primary_detector_id": "yolov9_t384_plate",
            "strong_detector_id": "yolov9_s608_plate",
            "primary_ocr_engine": "ppocr_v4_rec",
            "secondary_ocr_engine": "parseq_base",
            "use_conditional_second_ocr": True,
            "enable_double_line_split": True,
            "allowed_indian_formats": ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"],
            "allow_ai_lead_crop": False,
            "enable_m4_check": True,
            "enable_m7_guidance": True,
        },
    },
    "m9_restore": {
        "module": "M9",
        "display_name": "Facial Region Enhancement (Zero Biometrics)",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": True,
        "defaults": {
            "frame_index": 0,
            "start_frame": 0,
            "end_frame": None,
            "restoration_mode": "conservative",
            "detector_id": "yunet_2023mar",
            "enable_gfpgan": False,
            "gfpgan_blend": 0.80,
            "enable_codeformer": False,
            "codeformer_fidelity": 0.75,
            "enable_multiframe": True,
            "manual_bbox_xyxy": None,
        },
    },
    "m9_find_faces": {
        "module": "M9",
        "display_name": "Find Faces (Adaptive Goal — Zero Biometrics)",
        "concurrency_class": "heavy",
        "algorithm_version": "2.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "roi_xyxy": None,
            "retry_policy": "adaptive",
            "retry_budget_intervals": 12,
            "retry_budget_crops": 24,
            "primary_detector_id": "yunet_2023mar",
            "fallback_detector_id": "scrfd_500m_bn",
            "enable_m7_person_guidance": True,
            "enable_m4_check": True,
            "restoration_mode": "conservative",
            "enable_gfpgan": False,
            "gfpgan_blend": 0.80,
            "enable_codeformer": False,
            "codeformer_fidelity": 0.75,
            "enable_multiframe_fusion": True,
            "watermark_lead_outputs": True,
        },
    },
    "unified_goal": {
        "module": "M3",
        "display_name": "Forensic Goal Analysis",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "objectives": ["objects_people", "plates"],
            "mode": "automatic",
            "manual_steps": None,
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "roi_xyxy": None,
            "allow_ai_lead": False,
            "enable_auto_restoration": True,
            "force_global_preprocess": False,
            "apply_detail_cleanup": False,
            "enable_stabilization": False,
            "object_target_group": "all",
            "object_conf_threshold": 0.25,
            "adaptive_quiet_schedule": True,
            "pass2_sparse_seek": True,
            "ocr_early_stop": True,
            "watermark_lead_outputs": True,
            "simulate_branch_failure": None,
        },
    },
    "m8_m9_find_faces_and_plates": {
        "module": "M8_M9",
        "display_name": "Find Faces & Number Plates (Combined Shared Goal)",
        "concurrency_class": "heavy",
        "algorithm_version": "2.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "roi_xyxy": None,
            "adaptive_quiet_schedule": True,
            "pass2_sparse_seek": True,
            "ocr_early_stop": True,
            "m8": {
                "start_frame": None,
                "end_frame": None,
                "sample_stride": None,
                "roi_xyxy": None,
                "retry_policy": "adaptive",
                "retry_budget_intervals": 12,
                "retry_budget_crops": 36,
                "retry_budget_ocr_calls": 96,
                "primary_detector_id": "yolov9_t384_plate",
                "strong_detector_id": "yolov9_s608_plate",
                "primary_ocr_engine": "ppocr_v4_rec",
                "secondary_ocr_engine": "parseq_base",
                "use_conditional_second_ocr": True,
                "enable_double_line_split": True,
                "allowed_indian_formats": ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"],
                "allow_ai_lead_crop": False,
                "enable_m4_check": True,
                "enable_m7_guidance": True,
            },
            "m9": {
                "start_frame": None,
                "end_frame": None,
                "sample_stride": None,
                "roi_xyxy": None,
                "retry_policy": "adaptive",
                "retry_budget_intervals": 12,
                "retry_budget_crops": 24,
                "primary_detector_id": "yunet_2023mar",
                "fallback_detector_id": "scrfd_500m_bn",
                "enable_m7_person_guidance": True,
                "enable_m4_check": True,
                "restoration_mode": "conservative",
                "enable_gfpgan": False,
                "gfpgan_blend": 0.80,
                "enable_codeformer": False,
                "codeformer_fidelity": 0.75,
                "enable_multiframe_fusion": True,
                "watermark_lead_outputs": True,
            },
        },
    },
    "workflow_run": {
        "module": "WORKFLOW",
        "display_name": "Integrated Investigation Workflow",
        "concurrency_class": "heavy",
        "algorithm_version": "1.0.0",
        "default_scope": "full_video",
        "uses_roi": True,
        "uses_track": False,
        "defaults": {
            "workflow": "workflow_a_restoration",
            "start_frame": 0,
            "end_frame": None,
            "sample_stride": 1,
            "enable_m4": None,
            "enable_m5": None,
            "enable_m6": None,
            "enable_m7": None,
            "enable_m8": None,
            "enable_m9": None,
            "m4_detector": "sift",
            "m5_allow_lead": False,
            "m6_allow_lead": False,
            "m6_enable_multiframe": False,
            "m7_model_id": "yolox_nano",
            "m7_conf_threshold": 0.25,
            "m8_restoration_mode": "conservative",
            "m8_manual_roi_xyxy": None,
            "m9_restoration_mode": "conservative",
            "m9_enable_gfpgan": False,
            "m9_enable_codeformer": False,
            "m9_enable_multiframe": True,
            "m9_manual_roi_xyxy": None,
            "export_formats": ["h264_mp4"],
            "watermark_lead_outputs": True,
            "unload_after_stage": False,
        },
    },
}


# ---------------------------------------------------------------------------
# Canonical Normalization & Deterministic Fingerprinting
# ---------------------------------------------------------------------------

_TRANSIENT_PARAM_KEYS = {
    "session_id",
    "evidence_id",
    "job_id",
    "request_id",
    "force_reprocess",
    "scope_mode",
    "input_artifact_id",
    "selected_track",
    "client_ts",
}


def _normalize_value(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if float(int(val)) == val:
            return round(val, 6)
        return round(val, 6)
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, tuple)):
        return [_normalize_value(x) for x in val]
    if isinstance(val, dict):
        return {
            str(k): _normalize_value(val[k])
            for k in sorted(val.keys(), key=lambda x: str(x))
            if str(k) not in _TRANSIENT_PARAM_KEYS
        }
    return val


def _extract_model_and_runtime(operation: str, params: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], str, str]:
    """Return (model_id, model_weight_hash, runtime, determinism_mode)."""
    model_id: Optional[str] = None
    runtime = "cpu"
    det_mode = "D0"
    weight_hash: Optional[str] = None

    if operation in ("m5_preview", "m5_video", "auto_preprocess", "manual_preprocess"):
        steps = params.get("steps") or []
        ops = [str(s.get("operation", "")) for s in steps if isinstance(s, dict) and s.get("enabled", True)]
        ai_ops = [
            o for o in ops
            if o in ("zerodce_pp", "ai_lowlight_zerodce", "sci_lowlight", "retinexformer", "nafnet_denoise")
            or any(k in o for k in ("realesrgan", "swinir", "bsrgan", "edsr", "deblurgan", "restormer", "nafnet"))
        ]
        if ai_ops:
            model_id = ",".join(ai_ops)
            runtime = "onnxruntime_cpu"
            det_mode = "D1"
        elif operation == "auto_preprocess" and params.get("allow_lead"):
            model_id = "metric_auto_preset"
            det_mode = "D1"
    elif operation in ("m6_preview", "m6_video"):
        steps = params.get("steps") or []
        ops = [str(s.get("operation", "")) for s in steps if isinstance(s, dict)]
        ai_ops = [o for o in ops if any(k in o for k in ("realesrgan", "swinir", "bsrgan", "edsr", "deblurgan", "nafnet"))]
        if ai_ops:
            model_id = ",".join(ai_ops)
            runtime = "onnxruntime_cpu"
            det_mode = "D1"
    elif operation == "m7_analyze":
        model_id = str(params.get("model_id") or "yolox_nano")
        runtime = "onnxruntime_cpu"
        det_mode = "D1"
    elif operation == "m8_alpr":
        model_id = f"plate_det+{params.get('ocr_engine') or 'ppocr_v4_rec'}"
        runtime = "onnxruntime_cpu"
        det_mode = "D1"
    elif operation == "m8_find_plates":
        m_parts = [
            str(params.get("primary_detector_id") or "yolov9_t384_plate"),
            str(params.get("strong_detector_id") or "yolov9_s608_plate"),
            str(params.get("primary_ocr_engine") or "ppocr_v4_rec"),
        ]
        if params.get("use_conditional_second_ocr", True):
            m_parts.append(str(params.get("secondary_ocr_engine") or "parseq_base"))
        if params.get("enable_m7_guidance", True):
            m_parts.append("yolox_nano")
        model_id = "+".join(m_parts)
        runtime = "onnxruntime_cpu"
        det_mode = "D1"
    elif operation == "m9_restore":
        parts = [str(params.get("detector_id") or "yunet_2023mar")]
        if params.get("enable_gfpgan"):
            parts.append("gfpgan_v1_4")
        if params.get("enable_codeformer"):
            parts.append("codeformer_v0_1")
        model_id = "+".join(parts)
        runtime = "onnxruntime_cpu"
        det_mode = "D2" if (params.get("enable_gfpgan") or params.get("enable_codeformer")) else "D1"
    elif operation == "m9_find_faces":
        parts = [str(params.get("primary_detector_id") or "yunet_2023mar")]
        if params.get("fallback_detector_id"):
            parts.append(str(params.get("fallback_detector_id")))
        if params.get("enable_m7_person_guidance", True):
            parts.append("yolox_nano")
        if params.get("enable_gfpgan"):
            parts.append("gfpgan_v1_4")
        if params.get("enable_codeformer"):
            parts.append("codeformer_v0_1")
        model_id = "+".join(parts)
        runtime = "onnxruntime_cpu"
        det_mode = "D2" if (params.get("enable_gfpgan") or params.get("enable_codeformer")) else "D1"
    elif operation == "unified_goal":
        objs = params.get("objectives") or ["objects_people", "plates"]
        parts: List[str] = []
        if "objects_people" in objs:
            parts.append("yolox_nano")
        if "plates" in objs:
            parts.extend(["yolov9_t384_plate", "ppocr_v4_rec"])
        if "faces" in objs:
            parts.extend(["yunet_2023mar", "scrfd_500m_bn"])
        model_id = "+".join(dict.fromkeys(parts)) or "yolox_nano"
        runtime = "onnxruntime_cpu"
        det_mode = "D2" if params.get("allow_ai_lead") else "D1"
    elif operation == "m8_m9_find_faces_and_plates":
        m8_id, _, _, m8_det = _extract_model_and_runtime("m8_find_plates", params.get("m8") or {})
        m9_id, _, _, m9_det = _extract_model_and_runtime("m9_find_faces", params.get("m9") or {})
        model_id = f"{m8_id}|{m9_id}"
        runtime = "onnxruntime_cpu"
        det_mode = "D2" if (m8_det == "D2" or m9_det == "D2") else "D1"
    elif operation == "workflow_run":
        model_id = f"{params.get('workflow')}:{params.get('m7_model_id', 'yolox_nano')}"
        runtime = "cpu+onnx"
        det_mode = "D2" if (params.get("m9_enable_gfpgan") or params.get("m9_enable_codeformer")) else "D1"
    elif operation in ("m3_single", "m3_pipeline"):
        det_mode = "D1" if str(params.get("tier", "evidentiary")).lower() == "lead" else "D0"
    elif operation in ("m4_p2_register", "m4_p4_evaluate", "m4_p5_temporal", "m4_p6_stabilize", "m4_full_video"):
        model_id = str(params.get("detector") or "sift")
        det_mode = "D1"

    # Best-effort lookup of expected model weight SHA from unified model hub
    if model_id:
        try:
            from cctv_forensics.integrated.model_hub import get_unified_model_catalog
            cat = get_unified_model_catalog(check_hash=False)
            hashes = []
            for m in cat.get("models", []):
                mid = str(m.get("model_id", ""))
                if mid and mid in model_id and m.get("expected_sha256"):
                    hashes.append(f"{mid}:{m['expected_sha256'][:12]}")
            if hashes:
                weight_hash = ";".join(sorted(set(hashes)))
        except Exception:
            pass

    return model_id, weight_hash, runtime, det_mode


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    return {
        "result_id": d["result_id"],
        "version": d["version"],
        "version_label": d["version_label"],
        "session_id": d["session_id"],
        "evidence_id": d["evidence_id"],
        "source_sha256": d["source_sha256"],
        "input_artifact_id": d["input_artifact_id"],
        "input_sha256": d["input_sha256"],
        "input_path": d["input_path"],
        "input_label": d["input_label"],
        "module": d["module"],
        "operation": d["operation"],
        "display_name": d["display_name"],
        "scope": d["scope"],
        "scope_summary": d["scope_summary"],
        "frame_range": json.loads(d["frame_range_json"]),
        "roi": json.loads(d["roi_json"]) if d["roi_json"] else None,
        "selected_track": d["selected_track"],
        "model_id": d["model_id"],
        "model_weight_hash": d["model_weight_hash"],
        "runtime": d["runtime"],
        "version_tag": d["version_tag"],
        "seed": d["seed"],
        "determinism_mode": d["determinism_mode"],
        "normalized_params": json.loads(d["normalized_params_json"]),
        "config_fingerprint": d["config_fingerprint"],
        "job_id": d["job_id"],
        "status": d["status"],
        "availability_note": d["availability_note"],
        "primary_video_path": d["primary_video_path"],
        "primary_video_url": d["primary_video_url"],
        "primary_image_path": d["primary_image_path"],
        "primary_image_url": d["primary_image_url"],
        "output_artifacts": json.loads(d["output_artifacts_json"]),
        "payload": json.loads(d["payload_json"]),
        "provenance": json.loads(d["provenance_json"]),
        "warnings": json.loads(d["warnings_json"]),
        "created_utc": d["created_utc"],
        "completed_utc": d["completed_utc"],
        "duration_ms": d["duration_ms"],
    }


_CHAINABLE_VIDEO_OPERATIONS = frozenset({
    "auto_preprocess",
    "manual_preprocess",
    "m3_single",
    "m3_pipeline",
    "m4_full_video",
    "m5_video",
    "m6_video",
})


def _resolve_chainable_media_path(parent_res: Dict[str, Any]) -> Optional[str]:
    """Select the highest-fidelity non-annotated video derivative for downstream chaining."""
    arts = list(parent_res.get("output_artifacts") or [])
    # Prefer verified lossless FFV1 MKV intermediate if present so multi-stage processing avoids MP4->MP4 generation loss.
    for a in arts:
        if a.get("usable_as_input") is False:
            continue
        p_cand = a.get("path")
        if p_cand and Path(p_cand).is_file() and str(p_cand).lower().endswith(".mkv"):
            return str(p_cand)
    # Next prefer explicit clean video artifacts marked usable_as_input
    for a in arts:
        if a.get("usable_as_input") is True:
            p_cand = a.get("path")
            if p_cand and Path(p_cand).is_file() and str(p_cand).lower().endswith((".mp4", ".mkv", ".avi", ".mov")):
                return str(p_cand)
    p_vid = parent_res.get("primary_video_path")
    if p_vid and Path(p_vid).is_file():
        return str(p_vid)
    for a in arts:
        if a.get("usable_as_input") is False:
            continue
        p_cand = a.get("path")
        if p_cand and Path(p_cand).is_file() and str(p_cand).lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".png")):
            return str(p_cand)
    return None


def resolve_input_source(
    session_id: str,
    evidence_id: str,
    input_artifact_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve authoritative source evidence or verified derived artifact for chaining."""
    ev = get_evidence(session_id, evidence_id)
    src_path = Path(ev["source_path"])
    if not src_path.is_file():
        raise FileNotFoundError(f"Original evidence file missing on disk: {src_path}")

    source_sha = str(ev["sha256"])
    if not input_artifact_id:
        return {
            "evidence": ev,
            "input_artifact_id": None,
            "input_path": str(src_path),
            "input_sha256": source_sha,
            "source_sha256": source_sha,
            "input_label": f"Original: {ev['filename']}",
            "upstream_is_lead": False,
            "upstream_tier": "evidentiary",
            "upstream_chain": [],
            "frame_count": int(ev.get("frame_count") or 0),
        }

    # Derived artifact chaining ("Use as input")
    parent_res = get_result(input_artifact_id, verify_disk=True)
    if parent_res is None:
        raise KeyError(f"Derived input result '{input_artifact_id}' not found.")
    if parent_res["session_id"] != session_id or parent_res["evidence_id"] != evidence_id:
        raise ValueError(f"Derived artifact '{input_artifact_id}' does not belong to evidence '{evidence_id}'.")
    if parent_res["status"] != "COMPLETED":
        raise ValueError(
            f"Derived input artifact '{input_artifact_id}' is unavailable ({parent_res['availability_note'] or parent_res['status']})."
        )
    if parent_res["operation"] not in _CHAINABLE_VIDEO_OPERATIONS:
        raise ValueError(
            f"Derived result '{input_artifact_id}' ({parent_res['display_name']}) produces analysis overlays or previews and cannot be fed into downstream video processing."
        )

    chosen_path_str = _resolve_chainable_media_path(parent_res)
    if not chosen_path_str or not Path(chosen_path_str).is_file():
        raise ValueError(f"Derived input artifact '{input_artifact_id}' has no usable clean media file on disk.")

    chosen_path = Path(chosen_path_str)
    actual_sha = sha256_file(chosen_path)
    prov = parent_res.get("provenance") or {}
    parent_tier = str(prov.get("effective_tier") or "evidentiary").lower()
    upstream_is_lead = (parent_tier == "lead") or bool(prov.get("upstream_is_lead"))
    chain = list(prov.get("upstream_chain") or [])
    chain.append({
        "result_id": parent_res["result_id"],
        "version_label": parent_res["version_label"],
        "module": parent_res["module"],
        "operation": parent_res["operation"],
        "tier": parent_tier,
        "sha256": actual_sha,
    })
    return {
        "evidence": ev,
        "input_artifact_id": parent_res["result_id"],
        "input_path": str(chosen_path),
        "input_sha256": actual_sha,
        "source_sha256": source_sha,
        "input_label": f"Derived {parent_res['module']} {parent_res['version_label']} ({parent_res['display_name']})",
        "upstream_is_lead": upstream_is_lead,
        "upstream_tier": "lead" if upstream_is_lead else parent_tier,
        "upstream_chain": chain,
        "frame_count": int(ev.get("frame_count") or 0),
    }


def build_canonical_spec(
    session_id: str,
    evidence_id: str,
    operation: str,
    raw_params: Optional[Dict[str, Any]] = None,
    *,
    scope_mode: Optional[str] = None,
    input_artifact_id: Optional[str] = None,
    selected_track: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute canonical normalized parameters, resolved scope descriptor, and deterministic SHA-256 fingerprint."""
    if operation not in OPERATION_META:
        raise ValueError(f"Unknown workbench operation '{operation}'")

    meta = OPERATION_META[operation]
    inp = resolve_input_source(session_id, evidence_id, input_artifact_id=input_artifact_id)
    ev = inp["evidence"]
    total_frames = max(0, int(ev.get("frame_count") or 0))

    merged: Dict[str, Any] = json.loads(json.dumps(meta["defaults"]))
    if raw_params:
        for k, v in raw_params.items():
            if k in _TRANSIENT_PARAM_KEYS:
                continue
            if operation == "m8_m9_find_faces_and_plates" and k in ("m8", "m8_settings") and isinstance(v, dict):
                merged["m8"].update({sk: sv for sk, sv in v.items() if sk not in _TRANSIENT_PARAM_KEYS})
            elif operation == "m8_m9_find_faces_and_plates" and k in ("m9", "m9_settings") and isinstance(v, dict):
                merged["m9"].update({sk: sv for sk, sv in v.items() if sk not in _TRANSIENT_PARAM_KEYS})
            else:
                merged[k] = v

    # Resolve scope unambiguously (single_frame vs frame_range vs full_video vs roi_burst vs clip_sample vs bundle)
    req_scope = (scope_mode or "").strip().lower() or None
    frame_range: Dict[str, Any] = {}
    scope = meta["default_scope"]
    scope_summary = scope.replace("_", " ").title()

    if operation in ("m5_preview", "m6_preview", "m4_p7_interlace") or (operation == "m9_restore" and not merged.get("enable_multiframe", True)):
        scope = "single_frame"
        f_idx = max(0, int(merged.get("frame_index") or 0))
        if total_frames > 0:
            f_idx = min(f_idx, total_frames - 1)
        merged["frame_index"] = f_idx
        frame_range = {"frame_index": f_idx}
        scope_summary = f"Frame {f_idx}"
    elif operation == "m4_p1_transform":
        scope = "single_frame"
        f_idx = max(0, int(merged.get("frame_index") or 0))
        merged["frame_index"] = f_idx
        frame_range = {"frame_index": f_idx, "use_synthetic": bool(merged.get("use_synthetic", True))}
        scope_summary = "Synthetic check" if merged.get("use_synthetic") else f"Frame {f_idx}"
    elif operation in ("m4_p2_register", "m4_p4_evaluate"):
        scope = "frame_pair"
        rf = max(0, int(merged.get("ref_frame_index") or 0))
        tf = max(0, int(merged.get("target_frame_index") or 1))
        merged["ref_frame_index"] = rf
        merged["target_frame_index"] = tf
        frame_range = {"ref_frame_index": rf, "target_frame_index": tf}
        scope_summary = "Synthetic pair" if merged.get("use_synthetic") else f"Frames {rf} -> {tf}"
    elif operation in ("m4_p5_temporal", "m4_p6_stabilize"):
        sf = max(0, int(merged.get("start_frame") or 0))
        mf = int(merged.get("max_frames") or 24)
        merged["start_frame"] = sf
        merged["max_frames"] = mf
        scope = "frame_range"
        ef_disp = sf + mf - 1
        if total_frames > 0:
            ef_disp = min(total_frames - 1, ef_disp)
        frame_range = {"start_frame": sf, "max_frames": mf}
        scope_summary = f"Frames {sf}–{ef_disp}"
    elif operation in ("m3_single", "m3_pipeline"):
        sf = max(0, int(merged.get("start_frame") or 0))
        mf = merged.get("max_frames")
        merged["start_frame"] = sf
        merged["max_frames"] = int(mf) if mf is not None else None
        if req_scope == "full_video" or (sf == 0 and mf is None):
            scope = "full_video"
            scope_summary = f"Full video ({total_frames} frames)" if total_frames else "Full video"
        else:
            scope = "frame_range"
            ef_disp = (sf + int(mf) - 1) if mf is not None else max(sf, total_frames - 1)
            if total_frames > 0 and mf is not None:
                ef_disp = min(total_frames - 1, ef_disp)
            scope_summary = f"Frames {sf}–{ef_disp}"
        frame_range = {"start_frame": sf, "max_frames": merged["max_frames"]}
    elif operation == "m4_full_video":
        scope = "full_video"
        frame_range = {"start_frame": 0, "end_frame": max(0, total_frames - 1) if total_frames else None}
        scope_summary = f"Full video ({total_frames} frames)" if total_frames else "Full video"
    elif operation == "m1_format_check":
        scope = "clip_sample"
        frame_range = {"max_timeline_frames": int(merged.get("max_timeline_frames") or 120)}
        scope_summary = "Clip header & frame index"
    elif operation == "m2_custody_verify":
        scope = "bundle"
        frame_range = {}
        scope_summary = "Custody bundle" if merged.get("bundle_path") else "Evidence verification"
    elif operation == "m5_analyze":
        scope = "clip_sample"
        frame_range = {"sample_frames": 5}
        scope_summary = "Representative sample (5 frames)"
    elif operation in ("auto_preprocess", "manual_preprocess", "m5_video", "m6_video", "m7_analyze", "m8_alpr", "m8_find_plates", "m9_restore", "m9_find_faces", "m8_m9_find_faces_and_plates", "unified_goal", "workflow_run"):
        sf = max(0, int(merged.get("start_frame") or 0))
        ef_raw = merged.get("end_frame")
        ef = int(ef_raw) if ef_raw is not None else None
        stride = int(merged.get("sample_stride") or 1) if "sample_stride" in merged else 1

        if req_scope == "full_video":
            sf = 0
            ef = None
        elif req_scope == "frame_range" and ef is None:
            ef = max(sf, total_frames - 1) if total_frames > 0 else sf

        merged["start_frame"] = sf
        merged["end_frame"] = ef
        if "sample_stride" in merged:
            merged["sample_stride"] = stride

        is_manual_m8 = (operation == "m8_alpr" and bool(merged.get("manual_bbox_xyxy")))
        if is_manual_m8:
            scope = "roi_burst"
            scope_summary = f"ROI burst (frames {sf}–{ef if ef is not None else max(sf, total_frames - 1)})"
        elif req_scope == "frame_range":
            scope = "frame_range"
            ef_disp = ef if ef is not None else max(sf, total_frames - 1)
            scope_summary = f"Frames {sf}–{ef_disp}" + (f" (stride {stride})" if stride > 1 else "")
        elif sf == 0 and ef is None and stride == 1:
            scope = "full_video"
            scope_summary = f"Full video ({total_frames} frames)" if total_frames else "Full video"
        else:
            scope = "frame_range"
            ef_disp = ef if ef is not None else max(sf, total_frames - 1)
            scope_summary = f"Frames {sf}–{ef_disp}" + (f" (stride {stride})" if stride > 1 else "")
        frame_range = {"start_frame": sf, "end_frame": ef, "sample_stride": stride}

    # Resolve ROI uniformly
    roi: Any = None
    for rk in ("manual_bbox_xyxy", "roi_xyxy", "osd_roi", "subject_roi", "m8_manual_roi_xyxy", "m9_manual_roi_xyxy"):
        if merged.get(rk) is not None:
            roi = roi or {}
            roi[rk] = _normalize_value(merged[rk])

    norm_params = _normalize_value(merged)
    model_id, weight_hash, runtime, det_mode = _extract_model_and_runtime(operation, norm_params)
    seed = merged.get("seed")

    # Dynamically adjust M3 single concurrency class if frame span is small
    conc_class = meta["concurrency_class"]
    if operation == "m3_single":
        mf_v = norm_params.get("max_frames")
        if mf_v is not None and int(mf_v) <= 45:
            conc_class = "light"
    elif operation == "m9_restore" and not norm_params.get("enable_multiframe", True):
        conc_class = "light"

    fp_payload = {
        "schema": "ps09.config.fingerprint.v1",
        "source_sha256": inp["source_sha256"],
        "input_artifact_id": inp["input_artifact_id"] or "",
        "input_sha256": inp["input_sha256"],
        "module": meta["module"],
        "operation": operation,
        "scope": scope,
        "frame_range": _normalize_value(frame_range),
        "roi": _normalize_value(roi),
        "selected_track": selected_track or None,
        "model_id": model_id or "",
        "model_weight_hash": weight_hash or "",
        "runtime": runtime,
        "algorithm_version": meta["algorithm_version"],
        "seed": seed,
        "determinism_mode": det_mode,
        "params": norm_params,
    }
    canonical_json = json.dumps(fp_payload, sort_keys=True, separators=(",", ":"))
    fp_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    return {
        "session_id": session_id,
        "evidence_id": evidence_id,
        "evidence": ev,
        "source_sha256": inp["source_sha256"],
        "input_artifact_id": inp["input_artifact_id"],
        "input_sha256": inp["input_sha256"],
        "input_path": inp["input_path"],
        "input_label": inp["input_label"],
        "upstream_is_lead": inp["upstream_is_lead"],
        "upstream_tier": inp["upstream_tier"],
        "upstream_chain": inp["upstream_chain"],
        "module": meta["module"],
        "operation": operation,
        "display_name": meta["display_name"],
        "concurrency_class": conc_class,
        "scope": scope,
        "scope_summary": scope_summary,
        "frame_range": _normalize_value(frame_range),
        "roi": _normalize_value(roi),
        "selected_track": selected_track,
        "model_id": model_id,
        "model_weight_hash": weight_hash,
        "runtime": runtime,
        "version_tag": meta["algorithm_version"],
        "seed": seed,
        "determinism_mode": det_mode,
        "normalized_params": norm_params,
        "config_fingerprint": fp_hash,
    }


def _check_file_integrity(path_str: Optional[str], expected_sha: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return f"Derived artifact missing on disk: {p.name}"
    if expected_sha:
        actual = sha256_file(p)
        if actual.lower() != str(expected_sha).lower():
            return f"Derived artifact checksum mismatch for {p.name} (expected {expected_sha[:12]}, got {actual[:12]})"
    return None


def verify_result_artifacts(result: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify every declared output artifact on disk & checksum; mark RESULT_UNAVAILABLE if broken."""
    if result.get("status") not in ("COMPLETED", "PARTIAL_FAILURE"):
        return False, result.get("availability_note") or f"Result status is {result.get('status')}"

    arts = result.get("output_artifacts") or []
    for a in arts:
        p_str = a.get("path")
        if p_str:
            err = _check_file_integrity(p_str, a.get("sha256"))
            if err:
                return False, err

    pv = result.get("primary_video_path")
    if pv and not Path(pv).is_file():
        return False, f"Primary output video missing on disk: {Path(pv).name}"
    pi = result.get("primary_image_path")
    if pi and not Path(pi).is_file():
        return False, f"Primary output image missing on disk: {Path(pi).name}"
    return True, ""


def _mark_result_unavailable(result_id: str, reason: str) -> None:
    with _DB_LOCK:
        with _get_conn() as conn:
            conn.execute(
                "UPDATE workbench_results SET status = 'RESULT_UNAVAILABLE', availability_note = ? WHERE result_id = ?",
                (reason, result_id),
            )
            conn.commit()


def get_result(result_id: str, *, verify_disk: bool = True) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM workbench_results WHERE result_id = ?",
                (result_id,),
            ).fetchone()
            if row is None:
                return None
            res = _row_to_dict(row)
    if verify_disk and res["status"] in ("COMPLETED", "PARTIAL_FAILURE"):
        ok, reason = verify_result_artifacts(res)
        if not ok:
            _mark_result_unavailable(result_id, reason)
            res["status"] = "RESULT_UNAVAILABLE"
            res["availability_note"] = reason
    return res


def list_results(
    *,
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    operation: Optional[str] = None,
    verify_disk: bool = True,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    args: List[Any] = []
    if session_id:
        clauses.append("session_id = ?")
        args.append(session_id)
    if evidence_id:
        clauses.append("evidence_id = ?")
        args.append(evidence_id)
    if operation:
        clauses.append("operation = ?")
        args.append(operation)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM workbench_results {where} ORDER BY created_utc DESC, version DESC LIMIT ?"
    args.append(limit)
    with _DB_LOCK:
        with _get_conn() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
            out = [_row_to_dict(r) for r in rows]
    if verify_disk:
        for r in out:
            if r["status"] in ("COMPLETED", "PARTIAL_FAILURE"):
                ok, reason = verify_result_artifacts(r)
                if not ok:
                    _mark_result_unavailable(r["result_id"], reason)
                    r["status"] = "RESULT_UNAVAILABLE"
                    r["availability_note"] = reason
    return out


def find_valid_result(
    session_id: str,
    evidence_id: str,
    config_fingerprint: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return (valid_completed_result, latest_unavailable_match_or_none)."""
    with _DB_LOCK:
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM workbench_results "
                "WHERE session_id = ? AND evidence_id = ? AND config_fingerprint = ? "
                "ORDER BY version DESC",
                (session_id, evidence_id, config_fingerprint),
            ).fetchall()
    unavailable_match: Optional[Dict[str, Any]] = None
    for r in rows:
        res = _row_to_dict(r)
        if res["status"] == "COMPLETED":
            ok, reason = verify_result_artifacts(res)
            if ok:
                return res, None
            _mark_result_unavailable(res["result_id"], reason)
            res["status"] = "RESULT_UNAVAILABLE"
            res["availability_note"] = reason
            if unavailable_match is None:
                unavailable_match = res
        elif res["status"] == "RESULT_UNAVAILABLE" and unavailable_match is None:
            unavailable_match = res
    return None, unavailable_match


def _summarize_param_changes(old_params: Dict[str, Any], new_params: Dict[str, Any], old_scope: str, new_scope: str, old_input: Optional[str], new_input: Optional[str]) -> List[str]:
    diffs: List[str] = []
    if old_scope != new_scope:
        diffs.append(f"Scope: {old_scope} -> {new_scope}")
    if (old_input or "") != (new_input or ""):
        diffs.append("Input source changed")
    all_keys = sorted(set(old_params.keys()) | set(new_params.keys()))
    for k in all_keys:
        if old_params.get(k) != new_params.get(k):
            diffs.append(k)
    return diffs[:8]


def evaluate_config(
    session_id: str,
    evidence_id: str,
    operation: str,
    raw_params: Optional[Dict[str, Any]] = None,
    *,
    scope_mode: Optional[str] = None,
    input_artifact_id: Optional[str] = None,
    selected_track: Optional[str] = None,
    active_job_lookup: Optional[Callable[[str, str], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Evaluate exact match, settings-changed vs prior versions, or active job status."""
    spec = build_canonical_spec(
        session_id,
        evidence_id,
        operation,
        raw_params,
        scope_mode=scope_mode,
        input_artifact_id=input_artifact_id,
        selected_track=selected_track,
    )
    fp = spec["config_fingerprint"]

    active_job = active_job_lookup(evidence_id, fp) if active_job_lookup else None
    versions = list_results(session_id=session_id, evidence_id=evidence_id, operation=operation, verify_disk=True, limit=50)
    valid_match, unavailable_match = find_valid_result(session_id, evidence_id, fp)

    if active_job is not None:
        match_status = "RUNNING"
        message = f"Active background job ({active_job['status'].lower()}, {active_job['progress_pct']:.0f}%)"
    elif valid_match is not None:
        match_status = "ALREADY_PROCESSED"
        message = f"Result available ({valid_match['version_label']} · {valid_match['scope_summary']})"
    elif unavailable_match is not None:
        match_status = "RESULT_UNAVAILABLE"
        message = unavailable_match["availability_note"] or "Previous result artifact unavailable on disk"
    elif versions:
        latest_valid = next((v for v in versions if v["status"] == "COMPLETED"), versions[0])
        changed = _summarize_param_changes(
            latest_valid["normalized_params"],
            spec["normalized_params"],
            latest_valid["scope"],
            spec["scope"],
            latest_valid["input_artifact_id"],
            spec["input_artifact_id"],
        )
        match_status = "SETTINGS_CHANGED"
        message = f"Settings changed vs {latest_valid['version_label']} ({', '.join(changed[:4])})" if changed else f"Settings changed vs {latest_valid['version_label']}"
    else:
        match_status = "NOT_PROCESSED"
        changed = []
        message = "Not processed with current settings"

    changed_fields = (
        _summarize_param_changes(
            versions[0]["normalized_params"],
            spec["normalized_params"],
            versions[0]["scope"],
            spec["scope"],
            versions[0]["input_artifact_id"],
            spec["input_artifact_id"],
        )
        if match_status == "SETTINGS_CHANGED" and versions
        else []
    )

    return {
        "match_status": match_status,
        "message": message,
        "changed_fields": changed_fields,
        "config_fingerprint": fp,
        "spec": {k: v for k, v in spec.items() if k != "evidence"},
        "matching_result": valid_match,
        "unavailable_result": unavailable_match,
        "active_job": active_job,
        "versions": versions,
        "latest_result": next((v for v in versions if v["status"] == "COMPLETED"), versions[0] if versions else None),
    }


def _collect_artifacts_from_payload(payload: Dict[str, Any], out_dir_hint: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Extract verifiable artifact descriptors + primary video/image paths/URLs from adapter return dict."""
    artifacts: List[Dict[str, Any]] = []
    seen_paths = set()
    primary_video_path: Optional[str] = None
    primary_video_url: Optional[str] = None
    primary_image_path: Optional[str] = None
    primary_image_url: Optional[str] = None

    def _add_path(p_val: Any, role: str, url_val: Optional[str] = None, usable: Optional[bool] = None) -> None:
        nonlocal primary_video_path, primary_video_url, primary_image_path, primary_image_url
        if not p_val or not isinstance(p_val, str):
            return
        p = Path(p_val)
        if not p.is_file():
            return
        rp = str(p.resolve())
        if rp in seen_paths:
            return
        seen_paths.add(rp)
        sfx = p.suffix.lower()
        try:
            computed_url = url_val or artifact_url(p)
        except Exception:
            computed_url = url_val
        is_usable = usable if usable is not None else (sfx in (".mp4", ".mkv", ".avi", ".mov"))
        role_upper = role.upper()
        if any(tok in role_upper for tok in ("ANNOTATED", "OVERLAY", "CROP", "PREVIEW", "HEATMAP", "DIFFERENCE")):
            is_usable = False
        rec = {
            "role": role,
            "path": str(p),
            "url": computed_url,
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
            "usable_as_input": is_usable,
            "kind": "video" if sfx in (".mp4", ".mkv", ".avi", ".mov") else ("image" if sfx in (".png", ".jpg", ".jpeg", ".bmp") else "document"),
        }
        artifacts.append(rec)
        if sfx == ".mp4" and primary_video_path is None:
            primary_video_path = str(p)
            primary_video_url = computed_url
        elif sfx in (".png", ".jpg") and primary_image_path is None:
            primary_image_path = str(p)
            primary_image_url = computed_url

    # Check common top-level keys
    for vid_key in ("video_url", "output_video_url"):
        u = payload.get(vid_key)
        if isinstance(u, str) and u.startswith("/api/workbench/files/"):
            p = WORKSPACE_DIR / u[len("/api/workbench/files/"):].lstrip("/")
            _add_path(str(p), "PRIMARY_VIDEO", u, True)

    if isinstance(payload.get("processed_video"), dict):
        pv = payload["processed_video"]
        _add_path(pv.get("path"), "PRIMARY_VIDEO", pv.get("url"), True)
    if isinstance(payload.get("stabilized_video"), dict):
        sv = payload["stabilized_video"]
        _add_path(sv.get("path"), "PRIMARY_VIDEO", sv.get("url"), True)

    for a in payload.get("artifacts") or []:
        if isinstance(a, dict):
            p_cand = a.get("path") or a.get("storage_path")
            if not p_cand and isinstance(a.get("url"), str) and a["url"].startswith("/api/workbench/files/"):
                p_cand = str(WORKSPACE_DIR / a["url"][len("/api/workbench/files/"):].lstrip("/"))
            raw_usable = a.get("usable_as_input")
            usable_flag = bool(raw_usable) if raw_usable is not None else None
            _add_path(p_cand, str(a.get("role") or a.get("kind") or "ARTIFACT"), a.get("url"), usable_flag)

    for img_key in ("enhanced_url", "processed_image", "final_image", "raw_url"):
        val = payload.get(img_key)
        if isinstance(val, dict) and val.get("path"):
            _add_path(val["path"], img_key.upper(), val.get("url"), False)
        elif isinstance(val, str) and val.startswith("/api/workbench/files/"):
            p = WORKSPACE_DIR / val[len("/api/workbench/files/"):].lstrip("/")
            _add_path(str(p), img_key.upper(), val, False)

    # Full video M4 artifacts map
    if isinstance(payload.get("output_videos"), dict):
        for vk, vinfo in payload["output_videos"].items():
            if isinstance(vinfo, dict):
                _add_path(vinfo.get("path"), f"M4_{vk.upper()}", vinfo.get("url"), True)

    # M4 comparison images
    for comp_k in ("overlay_comparison", "aligned_image", "difference_map", "side_by_side", "difference_heatmap"):
        cv_d = payload.get(comp_k)
        if isinstance(cv_d, dict) and cv_d.get("path"):
            _add_path(cv_d["path"], comp_k.upper(), cv_d.get("url"), False)

    return artifacts, primary_video_path, primary_video_url, primary_image_path, primary_image_url


def _compact_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strip bloated inline base64 strings while preserving paths, URLs, detections, tracks & metrics."""
    raw_txt = json.dumps(payload, default=str)
    if len(raw_txt) <= 450_000:
        return json.loads(raw_txt)

    def _trim(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in ("image_b64", "thumb_b64", "crop_b64") and isinstance(v, str) and len(v) > 2000:
                    out[k] = None
                else:
                    out[k] = _trim(v)
            return out
        if isinstance(obj, list):
            if len(obj) > 200:
                return [_trim(x) for x in obj[:200]]
            return [_trim(x) for x in obj]
        return obj

    return _trim(payload)


def register_result(
    *,
    spec: Dict[str, Any],
    payload: Dict[str, Any],
    job_id: Optional[str] = None,
    duration_ms: float = 0.0,
    status: str = "COMPLETED",
    availability_note: str = "",
) -> Dict[str, Any]:
    """Persist completed result as an immutable versioned record without overwriting earlier versions."""
    now = _utc_now()
    artifacts, p_vid_path, p_vid_url, p_img_path, p_img_url = _collect_artifacts_from_payload(payload)
    eff_tier = str(payload.get("effective_tier") or payload.get("tier") or spec.get("upstream_tier") or "evidentiary").lower()
    if spec.get("upstream_is_lead"):
        eff_tier = "lead"
    eff_det = str(payload.get("effective_determinism") or payload.get("determinism_class") or spec["determinism_mode"])
    eff_prov = str(payload.get("effective_provenance") or ("LEAD_CHAINED" if spec.get("upstream_is_lead") else "WORKBENCH_COMPUTED"))
    warnings = list(payload.get("warnings") or [])
    if spec.get("upstream_is_lead") and not any("LEAD" in str(w).upper() for w in warnings):
        warnings.append("Upstream derived input is LEAD-classified; output remains investigative LEAD only.")

    primary_output_path = p_vid_path or p_img_path
    output_sha256 = sha256_file(Path(primary_output_path)) if primary_output_path and Path(primary_output_path).is_file() else None
    source_frame_mapping = {
        "frame_mapping_available": bool(payload.get("frame_mapping_available", True)),
        "source_frame_offset": int(payload.get("source_frame_offset", spec["frame_range"].get("start_frame", 0) or 0)),
        "frames_processed": payload.get("frames_processed"),
    }
    result_id = f"res_{uuid.uuid4().hex[:12]}"
    provenance = {
        "node_id": result_id,
        "case_id": spec["session_id"],
        "evidence_id": spec["evidence_id"],
        "parent_artifact_id": spec["input_artifact_id"] or "source_v0",
        "original_evidence_id": spec["evidence_id"],
        "effective_tier": eff_tier,
        "effective_determinism": eff_det,
        "effective_provenance": eff_prov,
        "watermark_applied": bool(payload.get("watermark_applied", eff_tier == "lead")),
        "upstream_is_lead": bool(spec.get("upstream_is_lead")),
        "upstream_chain": spec.get("upstream_chain") or [],
        "source_sha256": spec["source_sha256"],
        "input_sha256": spec["input_sha256"],
        "output_hash": output_sha256,
        "input_artifact_id": spec["input_artifact_id"],
        "model_id": spec["model_id"],
        "model_weight_hash": spec["model_weight_hash"],
        "runtime": spec["runtime"],
        "source_frame_mapping": source_frame_mapping,
        "config_fingerprint": spec["config_fingerprint"],
    }
    compact = _compact_payload(payload)

    with _DB_LOCK:
        with _get_conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM workbench_results "
                "WHERE session_id = ? AND evidence_id = ? AND operation = ?",
                (spec["session_id"], spec["evidence_id"], spec["operation"]),
            ).fetchone()
            next_v = int(row["max_v"] if row else 0) + 1
            v_label = f"v{next_v}"
            conn.execute(
                """
                INSERT INTO workbench_results (
                    result_id, version, version_label, session_id, evidence_id,
                    source_sha256, input_artifact_id, input_sha256, input_path, input_label,
                    module, operation, display_name, scope, scope_summary,
                    frame_range_json, roi_json, selected_track,
                    model_id, model_weight_hash, runtime, version_tag, seed, determinism_mode,
                    normalized_params_json, config_fingerprint, job_id,
                    status, availability_note,
                    primary_video_path, primary_video_url, primary_image_path, primary_image_url,
                    output_artifacts_json, payload_json, provenance_json, warnings_json,
                    created_utc, completed_utc, duration_ms
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?
                )
                """,
                (
                    result_id, next_v, v_label, spec["session_id"], spec["evidence_id"],
                    spec["source_sha256"], spec["input_artifact_id"], spec["input_sha256"], spec["input_path"], spec["input_label"],
                    spec["module"], spec["operation"], spec["display_name"], spec["scope"], spec["scope_summary"],
                    json.dumps(spec["frame_range"]), json.dumps(spec["roi"]) if spec["roi"] else None, spec["selected_track"],
                    spec["model_id"], spec["model_weight_hash"], spec["runtime"], spec["version_tag"], spec["seed"], spec["determinism_mode"],
                    json.dumps(spec["normalized_params"]), spec["config_fingerprint"], job_id,
                    status, availability_note,
                    p_vid_path, p_vid_url, p_img_path, p_img_url,
                    json.dumps(artifacts), json.dumps(compact), json.dumps(provenance), json.dumps(warnings),
                    now, now, round(float(duration_ms), 2),
                ),
            )
            conn.commit()
    return get_result(result_id, verify_disk=False)  # type: ignore[return-value]


def build_lineage_graph(session_id: str, evidence_id: str) -> Dict[str, Any]:
    """Build non-destructive versioned DAG and compute upstream invalidation state (P01, P06, P08)."""
    ev = get_evidence(session_id, evidence_id)
    all_res = list_results(session_id=session_id, evidence_id=evidence_id, verify_disk=True, limit=300)
    # Chronological order so later versions cleanly supersede earlier siblings under same parent+operation
    chrono = sorted(all_res, key=lambda r: (str(r.get("created_utc") or ""), int(r.get("version") or 0)))

    completed_nodes = [r for r in chrono if r.get("status") in ("COMPLETED", "PARTIAL_FAILURE")]
    latest_by_parent_op: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in completed_nodes:
        parent_id = r.get("input_artifact_id") or "source_v0"
        latest_by_parent_op[(parent_id, str(r["operation"]))] = r

    superseded_by: Dict[str, Dict[str, Any]] = {}
    outdated_info: Dict[str, Dict[str, Any]] = {}
    for r in completed_nodes:
        rid = r["result_id"]
        parent_id = r.get("input_artifact_id") or "source_v0"
        latest = latest_by_parent_op.get((parent_id, str(r["operation"])))
        if latest and latest["result_id"] != rid:
            superseded_by[rid] = latest
            outdated_info[rid] = {
                "outdated": True,
                "outdated_reason": (
                    f"Superseded by {latest['module']} {latest['version_label']} ({latest['display_name']})"
                ),
                "superseded_by_result_id": latest["result_id"],
            }

    # Propagate outdated status transitively to every child whose parent was superseded or outdated
    changed = True
    while changed:
        changed = False
        for r in chrono:
            rid = r["result_id"]
            if rid in outdated_info:
                continue
            parent_id = r.get("input_artifact_id")
            if parent_id and parent_id in outdated_info:
                p_info = outdated_info[parent_id]
                sup_res = superseded_by.get(parent_id)
                outdated_info[rid] = {
                    "outdated": True,
                    "outdated_reason": (
                        f"Upstream input changed ({p_info['outdated_reason']}); reprocess to keep downstream current"
                    ),
                    "superseded_by_result_id": sup_res["result_id"] if sup_res else p_info.get("superseded_by_result_id"),
                }
                changed = True

    nodes: List[Dict[str, Any]] = [
        {
            "node_id": "source_v0",
            "case_id": session_id,
            "evidence_id": evidence_id,
            "parent_artifact_id": None,
            "original_evidence_id": evidence_id,
            "module": "M1/M2",
            "operation": "source_v0",
            "operation_version": "V0",
            "display_name": f"Original: {ev['filename']}",
            "parameters": {},
            "model_version": None,
            "model_hash": None,
            "runtime": "source",
            "frame_scope": "full_video",
            "input_hash": ev["sha256"],
            "output_hash": ev["sha256"],
            "source_frame_mapping": {"frame_mapping_available": True, "source_frame_offset": 0, "frames_processed": ev.get("frame_count")},
            "created_at": ev.get("ingested_utc"),
            "processing_duration_ms": 0.0,
            "status": "COMPLETED",
            "tier": "evidentiary",
            "usable_as_input": True,
            "outdated": False,
            "outdated_reason": None,
            "superseded_by_result_id": None,
            "primary_video_url": None,
        }
    ]
    edges: List[Dict[str, Any]] = []
    chainable_current: List[Dict[str, Any]] = []

    for r in chrono:
        rid = r["result_id"]
        parent_id = r.get("input_artifact_id") or "source_v0"
        prov = r.get("provenance") or {}
        o_info = outdated_info.get(rid, {"outdated": False, "outdated_reason": None, "superseded_by_result_id": None})
        is_usable = bool(
            r.get("status") == "COMPLETED"
            and r.get("operation") in _CHAINABLE_VIDEO_OPERATIONS
            and _resolve_chainable_media_path(r) is not None
        )
        node_rec = {
            "node_id": rid,
            "case_id": session_id,
            "evidence_id": evidence_id,
            "parent_artifact_id": parent_id,
            "original_evidence_id": evidence_id,
            "module": r["module"],
            "operation": r["operation"],
            "operation_version": r["version_label"],
            "display_name": r["display_name"],
            "scope_summary": r["scope_summary"],
            "parameters": r["normalized_params"],
            "model_version": r.get("model_id"),
            "model_hash": r.get("model_weight_hash"),
            "runtime": r.get("runtime"),
            "frame_scope": r.get("scope"),
            "input_hash": r.get("input_sha256"),
            "output_hash": prov.get("output_hash"),
            "source_frame_mapping": prov.get("source_frame_mapping") or {"frame_mapping_available": True, "source_frame_offset": 0},
            "created_at": r.get("created_utc"),
            "processing_duration_ms": r.get("duration_ms"),
            "status": r["status"],
            "tier": prov.get("effective_tier", "evidentiary"),
            "usable_as_input": is_usable,
            "outdated": bool(o_info["outdated"]),
            "outdated_reason": o_info["outdated_reason"],
            "superseded_by_result_id": o_info["superseded_by_result_id"],
            "primary_video_url": r.get("primary_video_url"),
            "primary_image_url": r.get("primary_image_url"),
        }
        nodes.append(node_rec)
        edges.append({"from": parent_id, "to": rid, "outdated": bool(o_info["outdated"])})
        if is_usable and not o_info["outdated"]:
            chainable_current.append(node_rec)

    # Walk active non-outdated linear chain to find the newest active video tip
    active_tip = chainable_current[-1] if chainable_current else None
    active_chain_ids: List[str] = ["source_v0"]
    if active_tip:
        by_id = {n["node_id"]: n for n in nodes}
        walk: List[str] = []
        cur: Optional[str] = active_tip["node_id"]
        guard = 0
        while cur and cur != "source_v0" and cur in by_id and guard < 64:
            walk.append(cur)
            cur = by_id[cur].get("parent_artifact_id")
            guard += 1
        active_chain_ids.extend(reversed(walk))

    return {
        "session_id": session_id,
        "evidence_id": evidence_id,
        "active_input_artifact_id": None if not active_tip else active_tip["node_id"],
        "active_input_label": active_tip["display_name"] if active_tip else f"Original: {ev['filename']}",
        "active_chain_node_ids": active_chain_ids,
        "outdated_count": sum(1 for n in nodes if n["outdated"]),
        "nodes": nodes,
        "edges": edges,
    }


def get_evidence_status_summary(
    session_id: str,
    evidence_id: str,
    *,
    active_jobs_for_evidence: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return structured per-evidence capability & result tree summary across M1-M9."""
    all_res = list_results(session_id=session_id, evidence_id=evidence_id, verify_disk=True, limit=300)
    lineage = build_lineage_graph(session_id, evidence_id)
    node_map = {n["node_id"]: n for n in lineage["nodes"]}
    by_op: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_res:
        n_info = node_map.get(r["result_id"], {})
        r["outdated"] = bool(n_info.get("outdated", False))
        r["outdated_reason"] = n_info.get("outdated_reason")
        r["superseded_by_result_id"] = n_info.get("superseded_by_result_id")
        by_op.setdefault(r["operation"], []).append(r)

    jobs_by_op: Dict[str, List[Dict[str, Any]]] = {}
    for j in (active_jobs_for_evidence or []):
        jobs_by_op.setdefault(j["operation"], []).append(j)

    derived_inputs: List[Dict[str, Any]] = []
    for r in all_res:
        if (
            r["status"] == "COMPLETED"
            and r["operation"] in _CHAINABLE_VIDEO_OPERATIONS
            and _resolve_chainable_media_path(r) is not None
        ):
            n_info = node_map.get(r["result_id"], {})
            derived_inputs.append({
                "result_id": r["result_id"],
                "version_label": r["version_label"],
                "module": r["module"],
                "operation": r["operation"],
                "display_name": r["display_name"],
                "scope_summary": r["scope_summary"],
                "input_artifact_id": r.get("input_artifact_id"),
                "primary_video_url": r["primary_video_url"],
                "primary_image_url": r["primary_image_url"],
                "tier": (r.get("provenance") or {}).get("effective_tier", "evidentiary"),
                "completed_utc": r["completed_utc"],
                "outdated": bool(n_info.get("outdated", False)),
                "outdated_reason": n_info.get("outdated_reason"),
                "superseded_by_result_id": n_info.get("superseded_by_result_id"),
            })

    operations_tree: List[Dict[str, Any]] = []
    for op_key, meta in OPERATION_META.items():
        vers = by_op.get(op_key, [])
        active = jobs_by_op.get(op_key, [])
        valid_vers = [v for v in vers if v["status"] == "COMPLETED"]
        operations_tree.append({
            "operation": op_key,
            "module": meta["module"],
            "display_name": meta["display_name"],
            "completed_count": len(valid_vers),
            "unavailable_count": sum(1 for v in vers if v["status"] == "RESULT_UNAVAILABLE"),
            "active_jobs": active,
            "latest_result": valid_vers[0] if valid_vers else (vers[0] if vers else None),
            "versions": vers[:15],
        })

    return {
        "session_id": session_id,
        "evidence_id": evidence_id,
        "total_results": len(all_res),
        "derived_inputs": derived_inputs,
        "lineage": lineage,
        "operations": operations_tree,
    }


def extract_result_frame_png(result_id: str, frame_index: int) -> Dict[str, Any]:
    """Extract frame PNG from a completed derived video result for viewer/compare scrubbing."""
    res = get_result(result_id, verify_disk=True)
    if res is None:
        raise KeyError(f"Result '{result_id}' not found.")
    if res["status"] != "COMPLETED":
        raise ValueError(res["availability_note"] or "Derived result is unavailable.")
    vpath = res.get("primary_video_path")
    if not vpath or not Path(vpath).is_file():
        if res.get("primary_image_path") and Path(res["primary_image_path"]).is_file():
            return {
                "frame_index": frame_index,
                "url": res["primary_image_url"],
                "path": res["primary_image_path"],
            }
        raise ValueError("No video or image artifact available for frame extraction.")
    vp = Path(vpath)
    return extract_single_frame_png(vp, sha256_file(vp), frame_index)
