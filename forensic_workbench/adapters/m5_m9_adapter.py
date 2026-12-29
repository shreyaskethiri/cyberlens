"""Unified Forensic Workbench Adapter for M5, M6, M7, M8, M9, Workflows A-F, and Shared Model Hub."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

import av
import cv2
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from forensic_workbench.backend import config as _wb_cfg  # noqa: F401
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")

# Ensure M5 operations & M6 operations registries are populated on import
import m5_standalone.inference.runners  # noqa: F401
import m6_standalone.operations  # noqa: F401

from cctv_forensics.database.models import Base
from cctv_forensics.integrated.contracts import IntegratedWorkflowConfig, SharedEvidenceRef, WorkflowId
from cctv_forensics.integrated.foundation import ingest_and_register_once
from cctv_forensics.integrated.model_hub import get_unified_model_catalog, unload_all_model_caches
from cctv_forensics.integrated.orchestrator import execute_integrated_workflow
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
from forensic_workbench.adapters.media_proxy import artifact_url, sha256_file
from forensic_workbench.backend.config import ARTIFACTS_DIR, WORKSPACE_DIR
from forensic_workbench.backend.state import get_evidence


_INT_DB_PATH = WORKSPACE_DIR / "integrated_m1_m9.db"
_INT_WORM_DIR = WORKSPACE_DIR / "integrated_worm"
_INT_RUNS_DIR = ARTIFACTS_DIR / "integrated_workflows"
_INT_WORM_DIR.mkdir(parents=True, exist_ok=True)
_INT_RUNS_DIR.mkdir(parents=True, exist_ok=True)

_ENGINE = create_engine(f"sqlite:///{_INT_DB_PATH}", connect_args={"check_same_thread": False})
Base.metadata.create_all(_ENGINE)
with _ENGINE.begin() as _conn:
    _conn.execute(text("CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update BEFORE UPDATE ON audit_logs BEGIN SELECT RAISE(FAIL, 'Forensic Audit Log is insert-only.'); END;"))
    _conn.execute(text("CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete BEFORE DELETE ON audit_logs BEGIN SELECT RAISE(FAIL, 'Forensic Audit Log is insert-only.'); END;"))
_SessionLocal = sessionmaker(bind=_ENGINE, autocommit=False, autoflush=False)


def _checked_export_formats(value: Optional[List[str]]) -> List[str]:
    formats = ["h264_mp4"] if value is None else value
    allowed = {"h264_mp4", "h265_mp4", "ffv1_mkv"}
    if not isinstance(formats, list) or not formats or any(not isinstance(item, str) or item not in allowed for item in formats) or len(set(formats)) != len(formats):
        raise ValueError("export_formats must be a nonempty list of unique h264_mp4, h265_mp4, or ffv1_mkv values")
    return formats


def _media_derivative_warnings(source: Path, formats: List[str], module: str) -> List[str]:
    with av.open(str(source)) as container:
        videos = [stream for stream in container.streams if stream.type == "video"]
        if not videos:
            raise ValueError("Source contains no video stream")
        has_audio = any(stream.type == "audio" for stream in container.streams)
        pix_fmt = str(videos[0].codec_context.pix_fmt or "")
        dimensions = (int(videos[0].codec_context.width), int(videos[0].codec_context.height))
    warnings = []
    if len(videos) > 1:
        warnings.append("FIRST_VIDEO_STREAM_SELECTED: Source has multiple video streams; this result uses the first video stream.")
    if has_audio:
        warnings.append("AUDIO_OMITTED_IN_DERIVATIVE: Output video is silent; original source retains its audio stream.")
    if any(size % 2 for size in dimensions) and any(fmt in {"h264_mp4", "h265_mp4"} for fmt in formats):
        warnings.append("ODD_DIMENSIONS_CROPPED: MP4 derivative omits the final column or row where source dimensions are odd.")
    high_depth = any(depth in pix_fmt for depth in ("10", "12", "16"))
    if high_depth and (module in {"M7", "M8", "M9"} or "h264_mp4" in formats or ("h265_mp4" in formats and "12" in pix_fmt)):
        warnings.append("BIT_DEPTH_REDUCED_IN_DERIVATIVE: Output video is an 8-bit or 10-bit viewing derivative; original source retains its native pixels.")
    return warnings


def _safe_url_for(path_str: Optional[str], base_dir: Optional[Path] = None) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        cand = base_dir / p
        if cand.is_file():
            p = cand
    if not p.is_file():
        return None
    try:
        return artifact_url(p)
    except ValueError:
        return None


def _ensure_single_intake_ref(
    session_id: str,
    evidence_id: str,
    *,
    source_path_override: Optional[str] = None,
) -> SharedEvidenceRef:
    ev = get_evidence(session_id, evidence_id)
    src = Path(source_path_override or ev["source_path"])
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    sha = sha256_file(src)
    safe_case_id = session_id.replace("_", "-")[:64]
    safe_ev_id = f"{evidence_id}-{sha[:8]}".replace("_", "-")[:80]
    with _SessionLocal() as db:
        return ingest_and_register_once(
            db,
            case_id=safe_case_id,
            evidence_id=safe_ev_id,
            source_path=src,
            investigator_name="Workbench Analyst",
            worm_storage=LocalSimulatedWORM(evidence_dir=_INT_WORM_DIR),
            signer=ForensicSigner(),
        )


def _resolve_source(ev: Dict[str, Any], source_path_override: Optional[str]) -> tuple[Path, str]:
    if source_path_override:
        p = Path(source_path_override)
        if not p.is_file():
            raise FileNotFoundError(f"Derived input file not found: {p}")
        return p, sha256_file(p)
    p = Path(ev["source_path"])
    if not p.is_file():
        raise FileNotFoundError(f"Registered evidence source not found: {p.name}")
    recorded_sha = str(ev["sha256"])
    if sha256_file(p).lower() != recorded_sha.lower():
        raise ValueError("Registered evidence source hash mismatch")
    return p, recorded_sha


def _save_preview_png(img: np.ndarray, prefix: str) -> Dict[str, Any]:
    out_dir = ARTIFACTS_DIR / "m5_m9_previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    arr = np.asarray(img)
    if arr.dtype == np.uint16:
        arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(p), arr)
    return {"path": str(p), "url": artifact_url(p), "sha256": sha256_file(p)}


# ---------------------------------------------------------------------------
# Capabilities & Model Hub
# ---------------------------------------------------------------------------

_CAPABILITIES_CACHE: Optional[Dict[str, Any]] = None


def _normalize_op_param_list(raw_schema: Any) -> List[Dict[str, Any]]:
    """Convert raw M5/M6 dict param_schema into normalized UI-ready ParameterSchema descriptors."""
    if isinstance(raw_schema, list):
        return list(raw_schema)
    if not isinstance(raw_schema, dict):
        return []
    out: List[Dict[str, Any]] = []
    for p_name, meta in raw_schema.items():
        if not isinstance(meta, dict):
            continue
        raw_type = str(meta.get("data_type") or meta.get("type") or "float").lower()
        allowed = meta.get("allowed_values") or meta.get("options") or meta.get("choices")
        if allowed is not None and raw_type in ("str", "string", "choice", "select", "enum"):
            dtype = "enum"
        elif raw_type in ("bool", "boolean"):
            dtype = "bool"
        elif raw_type in ("int", "integer"):
            dtype = "int"
        elif raw_type in ("roi", "bbox", "box"):
            dtype = "roi"
        elif raw_type in ("str", "string"):
            dtype = "enum" if allowed else "string"
        else:
            dtype = "float"

        norm_allowed: Optional[List[Dict[str, Any]]] = None
        if isinstance(allowed, list):
            norm_allowed = []
            for item in allowed:
                if isinstance(item, dict):
                    norm_allowed.append({
                        "value": item.get("value", item.get("id")),
                        "label": str(item.get("label") or item.get("value") or item.get("id")),
                    })
                else:
                    norm_allowed.append({"value": item, "label": str(item)})

        out.append({
            "name": str(p_name),
            "display_name": str(meta.get("display_name") or meta.get("label") or p_name.replace("_", " ").title()),
            "description": str(meta.get("description") or ""),
            "data_type": dtype,
            "default_value": meta.get("default_value", meta.get("default")),
            "minimum": meta.get("minimum", meta.get("min")),
            "maximum": meta.get("maximum", meta.get("max")),
            "step": meta.get("step"),
            "unit": str(meta.get("unit") or ""),
            "allowed_values": norm_allowed,
            "expert_only": bool(meta.get("expert_only", False)),
        })
    return out


def get_m5_m9_capabilities() -> Dict[str, Any]:
    global _CAPABILITIES_CACHE
    if _CAPABILITIES_CACHE is not None:
        return _CAPABILITIES_CACHE
    from m5_standalone.operations.registry import OPERATION_REGISTRY as M5_OPS
    from m6_standalone.operations import OPERATION_REGISTRY as M6_OPS
    from m7_standalone.integration.adapter import M7StandaloneAdapter
    from m8_standalone.integration.adapter import M8StandaloneAdapter
    from m9_standalone.integration.adapter import M9StandaloneAdapter

    m5_cat = []
    for item in M5_OPS.list_catalog():
        params = _normalize_op_param_list(item.get("param_schema"))
        mc = item.get("math_card") or {}
        m5_cat.append({
            **item,
            "module": "M5",
            "operation": item["name"],
            "description": str(mc.get("assumptions") or mc.get("algorithm") or item.get("display_name") or ""),
            "supported_runtimes": ["onnxruntime", "cpu"] if str(item.get("category", "")).startswith("ai") else ["cpu"],
            "requires_scope": "frame_range",
            "params": params,
        })

    m6_cat = []
    for item in M6_OPS.list_catalog():
        params = _normalize_op_param_list(item.get("param_schema"))
        mc = item.get("math_card") or {}
        m6_cat.append({
            **item,
            "module": "M6",
            "operation": item["name"],
            "description": str(mc.get("assumptions") or mc.get("algorithm") or item.get("display_name") or ""),
            "supported_runtimes": ["onnxruntime", "cpu"] if "ai" in str(item.get("name", "")) else ["cpu"],
            "requires_scope": "frame_range",
            "params": params,
        })

    m4_cat = [
        {
            "module": "M4",
            "name": "m4_stabilize",
            "operation": "m4_full_video",
            "display_name": "Stabilization & Field Correction (Full Clip)",
            "category": "geometry",
            "description": "Compensates camera shake, global motion, and interlaced fields using reliable feature tracking.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["cpu"],
            "requires_scope": "full_video",
            "params": [
                {"name": "playback_codec", "display_name": "Playback Codec", "description": "Final viewing container codec", "data_type": "enum", "default_value": "h264", "allowed_values": [{"value": "h264", "label": "H.264 MP4"}, {"value": "h265", "label": "H.265 MP4"}], "expert_only": False},
                {"name": "interlace_mode", "display_name": "Interlace Mode", "description": "Automatic or explicit field order handling", "data_type": "enum", "default_value": "auto", "allowed_values": [{"value": "auto", "label": "Auto Detect"}, {"value": "off", "label": "Off (Progressive)"}, {"value": "tff", "label": "Top Field First"}, {"value": "bff", "label": "Bottom Field First"}], "expert_only": False},
                {"name": "clahe_gamma", "display_name": "Pre-Alignment Contrast Assist", "description": "Temporarily boost contrast internally before keypoint matching", "data_type": "bool", "default_value": False, "expert_only": True},
                {"name": "infer_foreground", "display_name": "Suppress Moving Foreground", "description": "Reduce foreground motion influence during camera stabilization", "data_type": "bool", "default_value": False, "expert_only": True},
            ],
        },
        {
            "module": "M4",
            "name": "m4_p2_register",
            "operation": "m4_p2_register",
            "display_name": "Feature Registration & Alignment Check",
            "category": "geometry",
            "description": "Computes homography/affine transformation between two frames using local features.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["cpu"],
            "requires_scope": "frame_range",
            "params": [
                {"name": "detector", "display_name": "Feature Detector", "data_type": "enum", "default_value": "sift", "allowed_values": [{"value": "sift", "label": "SIFT"}, {"value": "orb", "label": "ORB"}], "expert_only": False},
                {"name": "estimator", "display_name": "Robust Estimator", "data_type": "enum", "default_value": "RANSAC", "allowed_values": [{"value": "RANSAC", "label": "RANSAC"}, {"value": "LMEDS", "label": "LMEDS"}], "expert_only": False},
                {"name": "ratio_threshold", "display_name": "Descriptor Ratio", "data_type": "float", "default_value": 0.8, "minimum": 0.5, "maximum": 0.98, "step": 0.02, "expert_only": True},
                {"name": "reproj_threshold_px", "display_name": "Reproj Error Threshold", "data_type": "float", "default_value": 3.0, "minimum": 0.5, "maximum": 10.0, "step": 0.5, "unit": "px", "expert_only": True},
            ],
        },
        {
            "module": "M4",
            "name": "m4_p5_temporal",
            "operation": "m4_p5_temporal",
            "display_name": "Temporal Continuity & Motion Check",
            "category": "geometry",
            "description": "Inspects scene cuts, duplicate frames, dropped gaps, and OSD freeze regions.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["cpu"],
            "requires_scope": "frame_range",
            "params": [
                {"name": "cut_mean_difference", "display_name": "Scene Cut Threshold", "data_type": "float", "default_value": 30.0, "minimum": 5.0, "maximum": 80.0, "step": 1.0, "expert_only": False},
                {"name": "gap_factor", "display_name": "PTS Gap Multiplier", "data_type": "float", "default_value": 1.5, "minimum": 1.1, "maximum": 4.0, "step": 0.1, "expert_only": True},
                {"name": "moving_threshold", "display_name": "Motion Delta Threshold", "data_type": "int", "default_value": 50, "minimum": 5, "maximum": 200, "step": 5, "expert_only": True},
            ],
        },
        {
            "module": "M4",
            "name": "m4_p7_interlace",
            "operation": "m4_p7_interlace",
            "display_name": "Interlace Field Separation",
            "category": "geometry",
            "description": "Separates and inspects even/odd interlaced scan fields on a single frame.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["cpu"],
            "requires_scope": "single_frame",
            "params": [
                {"name": "declared_order", "display_name": "Field Order", "data_type": "enum", "default_value": "tff", "allowed_values": [{"value": "tff", "label": "Top Field First (TFF)"}, {"value": "bff", "label": "Bottom Field First (BFF)"}], "expert_only": False},
            ],
        },
    ]

    m7_caps = M7StandaloneAdapter().get_capabilities()
    m8_caps = M8StandaloneAdapter().get_capabilities()
    m9_caps = M9StandaloneAdapter().get_capabilities()

    m7_ops = [
        {
            "module": "M7",
            "name": "m7_analyze",
            "operation": "m7_analyze",
            "display_name": "Object Detection & Multi-Object Tracking",
            "category": "objects",
            "description": "Detects and tracks people, vehicles, or custom COCO classes across frames with optional motion/flow.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["onnxruntime", "openvino", "cpu"],
            "requires_scope": "frame_range",
            "params": [
                {"name": "model_id", "display_name": "Detection Model", "data_type": "enum", "default_value": "yolox_nano", "allowed_values": [{"value": str(m), "label": str(m)} for m in (m7_caps.get("models") or ["yolox_nano"])], "expert_only": False},
                {"name": "runtime", "display_name": "Compute Runtime", "data_type": "enum", "default_value": "onnxruntime", "allowed_values": [{"value": "onnxruntime", "label": "ONNX Runtime (CPU)"}, {"value": "openvino", "label": "OpenVINO"}, {"value": "cpu", "label": "PyTorch / CPU"}], "expert_only": False},
                {"name": "target_group", "display_name": "Target Classes", "data_type": "enum", "default_value": "vehicles_and_people", "allowed_values": [{"value": "vehicles_and_people", "label": "People & Vehicles"}, {"value": "people", "label": "People Only"}, {"value": "vehicles", "label": "Vehicles Only"}, {"value": "all", "label": "All COCO Classes"}], "expert_only": False},
                {"name": "tracker_type", "display_name": "Tracker", "data_type": "enum", "default_value": "bytetrack", "allowed_values": [{"value": str(t), "label": str(t).upper()} for t in (m7_caps.get("trackers") or ["bytetrack", "botsort", "none"])], "expert_only": False},
                {"name": "conf_threshold", "display_name": "Confidence Threshold", "data_type": "float", "default_value": 0.35, "minimum": 0.1, "maximum": 0.9, "step": 0.05, "expert_only": False},
                {"name": "sample_stride", "display_name": "Frame Stride", "data_type": "int", "default_value": 1, "minimum": 1, "maximum": 30, "step": 1, "unit": "frames", "expert_only": False},
                {"name": "motion_method", "display_name": "Motion Masking", "data_type": "enum", "default_value": "none", "allowed_values": [{"value": str(m), "label": str(m)} for m in (m7_caps.get("motion_detectors") or ["none", "frame_diff", "mog2", "knn"])], "expert_only": True},
                {"name": "flow_method", "display_name": "Optical Flow", "data_type": "enum", "default_value": "none", "allowed_values": [{"value": str(m), "label": str(m)} for m in (m7_caps.get("optical_flow_methods") or ["none", "lucas_kanade", "farneback"])], "expert_only": True},
            ],
        }
    ]
    m8_ops = [
        {
            "module": "M8",
            "name": "m8_alpr",
            "operation": "m8_alpr",
            "display_name": "Number Plate Localization & India OCR",
            "category": "plates",
            "description": "Localizes plates and reads alphanumeric text with Indian format validation and multi-frame comparison.",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["onnxruntime", "cpu"],
            "requires_scope": "frame_range",
            "params": [
                {"name": "restoration_mode", "display_name": "Crop Comparison Mode", "data_type": "enum", "default_value": "compare_all", "allowed_values": [{"value": "compare_all", "label": "Compare Original vs Restored"}, {"value": "original_only", "label": "Original Crop Only"}, {"value": "restored_only", "label": "Restored Only"}], "expert_only": False},
                {"name": "ocr_engine", "display_name": "Primary OCR Engine", "data_type": "enum", "default_value": "ppocr_v4_rec", "allowed_values": [{"value": str(e), "label": str(e)} for e in (m8_caps.get("ocr_engines") or ["ppocr_v4_rec", "parseq_base", "parseq_tiny", "tesseract_classic"])], "expert_only": False},
                {"name": "sample_stride", "display_name": "Frame Stride", "data_type": "int", "default_value": 1, "minimum": 1, "maximum": 30, "step": 1, "unit": "frames", "expert_only": False},
            ],
        }
    ]
    m9_ops = [
        {
            "module": "M9",
            "name": "m9_restore",
            "operation": "m9_restore",
            "display_name": "Non-Biometric Facial Region Enhancement",
            "category": "faces",
            "description": "Detects, aligns, scores, and conservatively enhances facial regions (identity matching disabled).",
            "default_tier": "evidentiary",
            "determinism_class": "D0",
            "supported_runtimes": ["onnxruntime", "cpu"],
            "requires_scope": "frame_range",
            "params": [
                {"name": "detector_id", "display_name": "Face Detector", "data_type": "enum", "default_value": "yunet_2023mar", "allowed_values": [{"value": str(d), "label": str(d)} for d in (m9_caps.get("detectors") or ["yunet_2023mar", "scrfd_500m_bn", "manual_only"])], "expert_only": False},
                {"name": "restoration_mode", "display_name": "Restoration Policy", "data_type": "enum", "default_value": "conservative", "allowed_values": [{"value": "conservative", "label": "Conservative Only (Evidentiary)"}, {"value": "compare_with_lead", "label": "Compare Conservative + AI Lead"}], "expert_only": False},
                {"name": "enable_multiframe", "display_name": "Multi-Frame Stream Mode", "data_type": "bool", "default_value": True, "expert_only": False},
                {"name": "enable_gfpgan", "display_name": "AI Lead: GFPGAN v1.4", "description": "Produces watermarked AI-reconstructed investigative lead only", "data_type": "bool", "default_value": False, "expert_only": True},
                {"name": "gfpgan_blend", "display_name": "GFPGAN Blend Weight", "data_type": "float", "default_value": 0.80, "minimum": 0.1, "maximum": 1.0, "step": 0.05, "expert_only": True},
                {"name": "enable_codeformer", "display_name": "AI Lead: CodeFormer", "description": "Produces watermarked AI-reconstructed investigative lead only", "data_type": "bool", "default_value": False, "expert_only": True},
                {"name": "codeformer_fidelity", "display_name": "CodeFormer Fidelity", "data_type": "float", "default_value": 0.75, "minimum": 0.1, "maximum": 1.0, "step": 0.05, "expert_only": True},
            ],
        }
    ]

    _CAPABILITIES_CACHE = {
        "m4_operations": m4_cat,
        "m5_operations": m5_cat,
        "m6_operations": m6_cat,
        "m7_operations": m7_ops,
        "m8_operations": m8_ops,
        "m9_operations": m9_ops,
        "m7": m7_caps,
        "m8": m8_caps,
        "m9": m9_caps,
        "workflows": [w.value for w in WorkflowId],
        "normalized_catalog": {
            "M4": m4_cat,
            "M5": m5_cat,
            "M6": m6_cat,
            "M7": m7_ops,
            "M8": m8_ops,
            "M9": m9_ops,
        },
    }
    return _CAPABILITIES_CACHE


def get_workbench_model_hub(check_hash: bool = False) -> Dict[str, Any]:
    return get_unified_model_catalog(check_hash=check_hash)


def unload_workbench_models(target_module: Optional[str] = None) -> Dict[str, Any]:
    return unload_all_model_caches(target_module=target_module)


# ---------------------------------------------------------------------------
# M5 Photometric Restoration
# ---------------------------------------------------------------------------

def run_m5_analyze_evidence(
    session_id: str,
    evidence_id: str,
    *,
    allow_ai: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    from m5_standalone.metrics.analyzer import analyze_video_sample
    from m5_standalone.video.io import probe_video, sample_video_frames

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    if progress_cb:
        progress_cb({"stage": "Sampling representative frames", "progress_pct": 25.0, "frames_done": 1, "frames_total": 5})
    meta = probe_video(src)
    indices, frames, _ = sample_video_frames(src, max_samples=5, meta=meta)
    if progress_cb:
        progress_cb({"stage": "Evaluating photometric histograms", "progress_pct": 70.0, "frames_done": len(frames), "frames_total": len(frames)})
    return analyze_video_sample(frames, meta.to_format_info(), frame_indices=indices, allow_ai_recommendation=allow_ai)


def run_m5_preview_evidence(
    session_id: str,
    evidence_id: str,
    *,
    frame_index: int = 0,
    steps: Optional[List[Dict[str, Any]]] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
    from m5_standalone.video.io import probe_video
    from m5_standalone.video.processor import VideoEnhancementRunner

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    if progress_cb:
        progress_cb({"stage": "Decoding target frame", "progress_pct": 25.0, "frames_done": 0, "frames_total": 1})
    meta = probe_video(src)
    op_list = steps or [{"operation": "gamma", "params": {"gamma": 1.35}}, {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}}]
    recipe = PipelineRecipe(
        recipe_id=f"wb-m5-{uuid.uuid4().hex[:8]}",
        name="Workbench M5 Preview",
        steps=[OperationStepSpec(step_id=f"s{i}", operation=str(s["operation"]), params=dict(s.get("params", {}))) for i, s in enumerate(op_list)],
        allow_lead_operations=allow_lead,
        watermark_lead_outputs=watermark_lead,
    )
    prev = VideoEnhancementRunner().process_single_frame_preview(src, min(frame_index, max(0, meta.frame_count - 1)), recipe, meta=meta)
    if progress_cb:
        progress_cb({"stage": "Encoding preview image", "progress_pct": 85.0, "frames_done": 1, "frames_total": 1})
    raw_art = _save_preview_png(prev["raw_frame"], "m5_raw")
    enh_art = _save_preview_png(prev["enhanced_frame"], "m5_enh")
    return {
        "frame_index": prev["frame_index"],
        "pts_us": prev["pts_us"],
        "raw_url": raw_art["url"],
        "enhanced_url": enh_art["url"],
        "effective_tier": prev["effective_tier"],
        "effective_determinism": prev["effective_determinism"],
        "effective_provenance": prev["effective_provenance"],
        "is_ir_input": prev["is_ir_input"],
        "watermark_applied": prev["watermark_applied"],
        "warnings": prev["warnings"],
        "step_records": prev["step_records"],
    }


def run_m5_video_evidence(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    steps: Optional[List[Dict[str, Any]]] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
    from m5_standalone.video.processor import VideoEnhancementRunner

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    out_dir = ARTIFACTS_DIR / f"m5_vid_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    op_list = steps or [{"operation": "gamma", "params": {"gamma": 1.35}}, {"operation": "clahe", "params": {"clip_limit": 2.0, "tile_size": 8}}]
    recipe = PipelineRecipe(
        recipe_id=f"wb-m5vid-{uuid.uuid4().hex[:8]}",
        name="Workbench M5 Full Video",
        steps=[OperationStepSpec(step_id=f"s{i}", operation=str(s["operation"]), params=dict(s.get("params", {}))) for i, s in enumerate(op_list)],
        allow_lead_operations=allow_lead,
        watermark_lead_outputs=watermark_lead,
    )
    formats = ["h264_mp4", "ffv1_mkv"] if export_formats is None else _checked_export_formats(export_formats)
    res = VideoEnhancementRunner().process_video_job(
        job_id=f"wb_m5_{uuid.uuid4().hex[:8]}",
        source_path=src,
        output_dir=out_dir,
        recipe=recipe,
        start_frame=start_frame,
        end_frame=end_frame,
        export_formats=formats,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    arts = []
    for a in res.get("artifacts", []):
        p_s = str(a.get("path") or "")
        if not Path(p_s).is_file() and (out_dir / p_s).is_file():
            p_s = str(out_dir / p_s)
        arts.append({**a, "path": p_s, "url": _safe_url_for(p_s, base_dir=out_dir), "usable_as_input": p_s.lower().endswith((".mkv", ".mp4"))})
    vid_art = next((a for a in arts if str(a.get("path", "")).lower().endswith(".mp4")), None)
    pb_path = (vid_art.get("path") if vid_art else None) or res.get("primary_video_path")
    return {
        "video_url": _safe_url_for(pb_path, base_dir=out_dir),
        "frames_processed": res.get("frames_processed", 0),
        "frame_mapping_available": True,
        "source_frame_offset": int(start_frame),
        "effective_tier": res["effective_tier"],
        "effective_determinism": res["effective_determinism"],
        "effective_provenance": res["effective_provenance"],
        "is_ir_input": res["is_ir_input"],
        "watermark_applied": res["watermark_applied"],
        "warnings": res.get("warnings", []) + _media_derivative_warnings(src, formats, "M5"),
        "artifacts": arts,
        "manifest": res.get("manifest"),
    }


# ---------------------------------------------------------------------------
# M6 Detail Restoration
# ---------------------------------------------------------------------------

def run_m6_preview_evidence(
    session_id: str,
    evidence_id: str,
    *,
    frame_index: int = 0,
    steps: Optional[List[Dict[str, Any]]] = None,
    enable_multiframe: bool = False,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
    from m6_standalone.integration.adapter import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter
    from forensic_workbench.adapters.m4_adapter import read_frames_bgr

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    if progress_cb:
        progress_cb({"stage": "Loading frame window", "progress_pct": 25.0, "frames_done": 0, "frames_total": 1})
    start = max(0, frame_index - 1) if enable_multiframe else frame_index
    count = 3 if enable_multiframe else 1
    frames, _ = read_frames_bgr(src, start_frame=start, max_frames=count)
    c_idx = (frame_index - start) if enable_multiframe else 0
    c_idx = max(0, min(len(frames) - 1, c_idx))

    op_list = steps or [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}]
    recipe = M6PipelineRecipe(
        recipe_id=f"wb-m6-{uuid.uuid4().hex[:8]}",
        name="Workbench M6 Preview",
        steps=[M6OperationStepSpec(step_id=f"s{i}", operation=str(s["operation"]), params=dict(s.get("params", {}))) for i, s in enumerate(op_list)],
        allow_lead_operations=allow_lead,
        watermark_lead_outputs=watermark_lead,
    )
    res = M6StandaloneAdapter().restore_frame(
        M6FrameInput(
            frame=frames[c_idx],
            frame_index=frame_index,
            neighbor_frames=frames if (enable_multiframe and len(frames) >= 2) else None,
            center_index=c_idx,
            scene_ids=[0] * len(frames) if (enable_multiframe and len(frames) >= 2) else None,
        ),
        M6ExecutionConfig(recipe=recipe, apply_consistency_gate=True),
    )
    raw_art = _save_preview_png(frames[c_idx], "m6_raw")
    enh_art = _save_preview_png(res.output_frame if res.output_frame is not None else frames[c_idx], "m6_enh")
    return {
        "frame_index": frame_index,
        "raw_url": raw_art["url"],
        "enhanced_url": enh_art["url"],
        "scale_factor": res.scale_factor,
        "effective_tier": res.effective_tier,
        "effective_determinism": res.effective_determinism,
        "effective_provenance": res.effective_provenance,
        "watermark_applied": res.watermark_applied,
        "consistency": res.consistency,
        "contributors": res.contributors,
        "warnings": res.warnings,
    }


def run_m6_video_evidence(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    steps: Optional[List[Dict[str, Any]]] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
    from m6_standalone.integration.adapter import M6ExecutionConfig, M6StandaloneAdapter, M6StreamInput

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    out_dir = ARTIFACTS_DIR / f"m6_vid_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    op_list = steps or [{"operation": "edge_aware_sharpen", "params": {"amount": 0.45}}]
    recipe = M6PipelineRecipe(
        recipe_id=f"wb-m6vid-{uuid.uuid4().hex[:8]}",
        name="Workbench M6 Full Video",
        steps=[M6OperationStepSpec(step_id=f"s{i}", operation=str(s["operation"]), params=dict(s.get("params", {}))) for i, s in enumerate(op_list)],
        allow_lead_operations=allow_lead,
        watermark_lead_outputs=watermark_lead,
    )
    formats = ["h264_mp4", "ffv1_mkv"] if export_formats is None else _checked_export_formats(export_formats)
    res = M6StandaloneAdapter().restore_stream(
        M6StreamInput(
            source_path=str(src),
            output_dir=str(out_dir),
            start_frame=start_frame,
            end_frame=end_frame,
            export_formats=formats,
        ),
        M6ExecutionConfig(recipe=recipe, apply_consistency_gate=True),
        job_id=f"wb_m6_{uuid.uuid4().hex[:8]}",
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    if cancel_check and cancel_check():
        raise RuntimeError("Job cancelled by operator")
    arts = []
    for a in res.artifacts:
        raw_p = a.get("path")
        abs_p = str(out_dir / raw_p) if raw_p and not Path(str(raw_p)).is_absolute() and (out_dir / str(raw_p)).is_file() else raw_p
        arts.append({**a, "path": abs_p, "url": _safe_url_for(abs_p, base_dir=out_dir), "usable_as_input": str(abs_p or "").lower().endswith((".mkv", ".mp4"))})
    vid_art = next((a for a in arts if str(a.get("path", "")).endswith(".mp4")), None)
    return {
        "video_url": vid_art.get("url") if vid_art else None,
        "frames_processed": (res.manifest or {}).get("processed_frames", 0),
        "frame_mapping_available": True,
        "source_frame_offset": int(start_frame),
        "scale_factor": res.scale_factor,
        "effective_tier": res.effective_tier,
        "effective_determinism": res.effective_determinism,
        "effective_provenance": res.effective_provenance,
        "watermark_applied": res.watermark_applied,
        "contributors": res.contributors,
        "warnings": res.warnings + _media_derivative_warnings(src, formats, "M6"),
        "artifacts": arts,
        "manifest": res.manifest,
    }


# ---------------------------------------------------------------------------
# Stage 6 Guided Preprocessing (Automatic & Manual M4/M5/M6 Chaining)
# ---------------------------------------------------------------------------

_M5_PARAM_ALIASES: Dict[str, Dict[str, str]] = {
    "clahe": {"tile_grid": "tile_size"},
    "dark_channel_prior": {"radius": "guided_radius"},
    "shadow_enhancement": {"strength": "gain"},
    "highlight_preservation": {"knee": "threshold", "strength": "compression"},
    "gamma": {"preserve_luminance_ratios": "luminance_only"},
}


def _coerce_params_with_schema(
    raw_params: Optional[Dict[str, Any]],
    schema: Dict[str, Any],
    *,
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    src = dict(raw_params or {})
    if aliases:
        for old_k, new_k in aliases.items():
            if old_k in src and new_k not in src:
                src[new_k] = src[old_k]
    for k, meta in (schema or {}).items():
        if k not in src or src[k] is None:
            continue
        val = src[k]
        default = meta.get("default") if isinstance(meta, dict) else None
        if isinstance(default, bool):
            out[k] = bool(val)
        elif isinstance(default, int) and not isinstance(default, bool):
            try:
                num = int(round(float(val)))
                if meta.get("min") is not None:
                    num = max(int(meta["min"]), num)
                if meta.get("max") is not None:
                    num = min(int(meta["max"]), num)
                out[k] = num
            except (TypeError, ValueError):
                pass
        elif isinstance(default, float):
            try:
                num_f = float(val)
                if meta.get("min") is not None:
                    num_f = max(float(meta["min"]), num_f)
                if meta.get("max") is not None:
                    num_f = min(float(meta["max"]), num_f)
                out[k] = round(num_f, 5)
            except (TypeError, ValueError):
                pass
        else:
            out[k] = str(val) if isinstance(default, str) else val
    return out


def _plan_auto_preprocess(
    src: Path,
    *,
    allow_lead: bool = False,
    apply_detail_cleanup: bool = False,
    enable_stabilization: bool = False,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> Dict[str, Any]:
    from m5_standalone.metrics.analyzer import analyze_video_sample
    from m5_standalone.operations.registry import OPERATION_REGISTRY as M5_OPS
    from m5_standalone.video.io import probe_video, sample_video_frames
    from m6_standalone.operations import OPERATION_REGISTRY as M6_OPS

    meta = probe_video(src)
    indices, frames, _ = sample_video_frames(src, max_samples=5, meta=meta)
    analysis = analyze_video_sample(frames, meta.to_format_info(), frame_indices=indices, allow_ai_recommendation=allow_lead)
    recs = analysis.get("recommendations") or {}
    rec_steps = list(recs.get("recommended_steps") or [])
    skipped: List[Dict[str, Any]] = []
    warnings: List[str] = list(recs.get("warnings") or [])
    planned_steps: List[Dict[str, Any]] = []

    if enable_stabilization:
        if start_frame == 0 and end_frame is None:
            planned_steps.append({
                "module": "M4",
                "operation": "m4_stabilize",
                "display_name": "Stabilization & Field Alignment",
                "params": {"playback_codec": "h264"},
                "reason": "Operator enabled camera-motion stabilization in Automatic mode.",
                "tier": "evidentiary",
            })
        else:
            skipped.append({
                "module": "M4",
                "operation": "m4_stabilize",
                "reason": "Full-clip stabilization skipped because a partial frame range was requested.",
            })
            warnings.append("M4 stabilization skipped: partial frame range selected.")

    for raw_step in rec_steps:
        op_name = str(raw_step.get("operation") or "")
        if not M5_OPS.has(op_name):
            skipped.append({"module": "M5", "operation": op_name, "reason": "Operation unavailable in local M5 registry."})
            continue
        if op_name == "ai_lowlight_zerodce" and not allow_lead:
            op_name = "gamma"
            raw_params = {"gamma": 1.65, "luminance_only": True}
            reason = "Conservative gamma substitution (AI Lead restoration disabled)."
        else:
            raw_params = dict(raw_step.get("params") or {})
            reason = str(raw_step.get("reason") or "Recommended by photometric frame analysis.")
        op_obj = M5_OPS.get(op_name)
        clean_params = _coerce_params_with_schema(
            raw_params,
            op_obj.param_schema,
            aliases=_M5_PARAM_ALIASES.get(op_name),
        )
        planned_steps.append({
            "module": "M5",
            "operation": op_name,
            "display_name": op_obj.display_name,
            "params": clean_params,
            "reason": reason,
            "tier": "lead" if op_name == "ai_lowlight_zerodce" else op_obj.default_tier.value,
        })

    if not [s for s in planned_steps if s["module"] == "M5"]:
        op_obj = M5_OPS.get("clahe")
        planned_steps.append({
            "module": "M5",
            "operation": "clahe",
            "display_name": op_obj.display_name,
            "params": {"clip_limit": 1.4, "tile_size": 8, "strength": 0.35},
            "reason": "Source photometry within nominal range; applying gentle local contrast normalization preset.",
            "tier": op_obj.default_tier.value,
        })
        preset_name = "Nominal Conservative Inspection Preset"
    else:
        ops_set = {s["operation"] for s in planned_steps}
        if "gamma" in ops_set or "ai_lowlight_zerodce" in ops_set or "shadow_enhancement" in ops_set:
            preset_name = "Metric-Guided Low-Light & Contrast Preset"
        elif "dark_channel_prior" in ops_set or "highlight_preservation" in ops_set:
            preset_name = "Metric-Guided Glare & Visibility Preset"
        else:
            preset_name = "Metric-Guided Photometric Preset"

    if apply_detail_cleanup and M6_OPS.has("h26x_deblock"):
        op6 = M6_OPS.get("h26x_deblock")
        planned_steps.append({
            "module": "M6",
            "operation": "h26x_deblock",
            "display_name": op6.display_name,
            "params": {"strength": 0.55, "block_size": "8"},
            "reason": "Conservative compression artifact reduction prior to detection.",
            "tier": op6.default_tier.value,
        })

    return {
        "mode": "automatic",
        "preset_name": preset_name,
        "planned_steps": planned_steps,
        "skipped_operations": skipped,
        "warnings": warnings,
        "analysis_summary": analysis.get("summary") or {},
        "recommendation_reasons": list(recs.get("reasons") or []),
        "meta": meta,
    }


def _normalize_manual_steps(
    steps: Optional[List[Dict[str, Any]]],
    *,
    allow_lead: bool = False,
) -> Dict[str, Any]:
    from m5_standalone.operations.registry import OPERATION_REGISTRY as M5_OPS
    from m6_standalone.operations import OPERATION_REGISTRY as M6_OPS

    planned: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for idx, raw in enumerate(steps or []):
        if not isinstance(raw, dict):
            continue
        op_name = str(raw.get("operation") or "").strip()
        if not op_name:
            continue
        enabled = bool(raw.get("enabled", True))
        mod_hint = str(raw.get("module") or "").upper()
        if not enabled:
            skipped.append({"module": mod_hint or "M5", "operation": op_name, "reason": "Disabled by operator"})
            continue

        if mod_hint == "M4" or op_name in ("m4_stabilize", "m4_full_video"):
            if op_name in ("m4_stabilize", "m4_full_video", "m4_p6_stabilize"):
                planned.append({
                    "module": "M4",
                    "operation": "m4_stabilize",
                    "display_name": "Stabilization & Field Alignment",
                    "params": {"playback_codec": str((raw.get("params") or {}).get("playback_codec") or "h264")},
                    "reason": "Manual operator recipe",
                    "tier": "evidentiary",
                })
            else:
                skipped.append({
                    "module": "M4",
                    "operation": op_name,
                    "reason": f"Diagnostic M4 operation '{op_name}' runs via its dedicated M4 endpoint rather than stream preprocessing.",
                })
                warnings.append(f"Skipped diagnostic M4 step '{op_name}' in preprocessing chain.")
        elif mod_hint == "M6" or (mod_hint != "M5" and M6_OPS.has(op_name)):
            if not M6_OPS.has(op_name):
                skipped.append({"module": "M6", "operation": op_name, "reason": "Unknown M6 operation"})
                continue
            op6 = M6_OPS.get(op_name)
            tier = op6.default_tier.value
            if tier == "lead" and not allow_lead:
                skipped.append({"module": "M6", "operation": op_name, "reason": "AI Lead operation excluded while Allow AI Lead is off"})
                warnings.append(f"Skipped {op_name}: requires Allow AI Lead restoration.")
                continue
            clean_p = _coerce_params_with_schema(raw.get("params"), op6.param_schema)
            planned.append({
                "module": "M6",
                "operation": op_name,
                "display_name": op6.display_name,
                "params": clean_p,
                "reason": f"Manual step {idx + 1}",
                "tier": tier,
            })
        elif M5_OPS.has(op_name):
            op5 = M5_OPS.get(op_name)
            tier = op5.default_tier.value
            if tier == "lead" and not allow_lead:
                skipped.append({"module": "M5", "operation": op_name, "reason": "AI Lead operation excluded while Allow AI Lead is off"})
                warnings.append(f"Skipped {op_name}: requires Allow AI Lead restoration.")
                continue
            clean_p = _coerce_params_with_schema(raw.get("params"), op5.param_schema, aliases=_M5_PARAM_ALIASES.get(op_name))
            planned.append({
                "module": "M5",
                "operation": op_name,
                "display_name": op5.display_name,
                "params": clean_p,
                "reason": f"Manual step {idx + 1}",
                "tier": tier,
            })
        else:
            skipped.append({"module": mod_hint or "UNKNOWN", "operation": op_name, "reason": f"Operation '{op_name}' is not supported by the backend registry"})
            warnings.append(f"Ignored unsupported operation '{op_name}'.")

    return {
        "mode": "manual",
        "preset_name": "Manual Operator Configuration",
        "planned_steps": planned,
        "skipped_operations": skipped,
        "warnings": warnings,
    }


def _execute_preprocess_plan(
    ev: Dict[str, Any],
    src: Path,
    plan: Dict[str, Any],
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    export_formats: Optional[List[str]] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
) -> Dict[str, Any]:
    from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
    from m5_standalone.video.io import probe_video
    from m5_standalone.video.processor import VideoEnhancementRunner
    from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
    from m6_standalone.integration.adapter import M6ExecutionConfig, M6StandaloneAdapter, M6StreamInput

    formats = _checked_export_formats(export_formats)
    planned = list(plan.get("planned_steps") or [])
    skipped = list(plan.get("skipped_operations") or [])
    warnings = list(plan.get("warnings") or [])
    if not planned:
        raise ValueError("No eligible preprocessing steps configured.")

    src_meta = plan.get("meta") or probe_video(src)
    src_frames = int(getattr(src_meta, "frame_count", 0) or 0)
    applied: List[Dict[str, Any]] = []
    out_root = ARTIFACTS_DIR / f"prep_{uuid.uuid4().hex[:8]}"
    out_root.mkdir(parents=True, exist_ok=True)

    cur_src = src
    cur_start = max(0, int(start_frame))
    cur_end = end_frame
    last_video_url: Optional[str] = None
    last_frames_processed = 0
    all_artifacts: List[Dict[str, Any]] = []
    manifests: List[Dict[str, Any]] = []
    eff_tier = "EVIDENTIARY"
    eff_det = "D0"
    eff_prov = "P0"
    is_ir = False
    wm_applied = False
    frame_mapping_available = True

    # Group consecutive same-module steps cleanly so operator order is honored without redundant passes
    stages: List[Dict[str, Any]] = []
    for st in planned:
        if stages and stages[-1]["module"] == st["module"] and st["module"] in ("M5", "M6"):
            stages[-1]["steps"].append(st)
        else:
            stages.append({"module": st["module"], "steps": [st]})

    total_stages = max(1, len(stages))
    for idx, st_group in enumerate(stages):
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled by operator")
        mod = st_group["module"]
        stage_steps = st_group["steps"]
        base_pct = (idx / total_stages) * 100.0
        span_pct = 100.0 / total_stages

        def _stage_cb(ev_prog: Dict[str, Any], _b: float = base_pct, _s: float = span_pct, _m: str = mod) -> None:
            if not progress_cb:
                return
            p = float(ev_prog.get("progress_pct") or 0.0)
            progress_cb({
                **ev_prog,
                "stage": f"{_m}: {ev_prog.get('stage') or 'Processing'}",
                "progress_pct": round(min(99.0, _b + (p / 100.0) * _s), 1),
            })

        if mod == "M4":
            if cur_start != 0 or cur_end is not None:
                skipped.append({
                    "module": "M4",
                    "operation": "m4_stabilize",
                    "reason": "Full-clip M4 stabilization only supports full recording (frame 0..end); continuing with remaining steps.",
                })
                warnings.append("M4 stabilization skipped for trimmed frame range.")
                continue
            try:
                from forensic_workbench.adapters.full_video_adapter import (
                    cancel_full_video_job,
                    get_full_video_job,
                    start_full_video_job,
                )
                m4_st = start_full_video_job(
                    cur_src,
                    sha256_file(cur_src),
                    codec=str(stage_steps[0].get("params", {}).get("playback_codec") or "h264"),
                    clahe_gamma=False,
                )
                m4_jid = m4_st["job_id"]
                m4_res: Optional[Dict[str, Any]] = None
                while True:
                    if (cancel_check and cancel_check()) or (cancel_event is not None and cancel_event.is_set()):
                        try:
                            cancel_full_video_job(m4_jid)
                        except Exception:
                            pass
                        raise RuntimeError("Job cancelled by operator")
                    cur = get_full_video_job(m4_jid)
                    st_val = cur.get("status")
                    pct = float(cur.get("progress_percent") or 0.0)
                    _stage_cb({"stage": cur.get("stage") or "M4 video stabilization", "progress_pct": pct})
                    if st_val == "COMPLETE":
                        m4_res = cur
                        break
                    elif st_val in ("FAILED", "CANCELLED", "INTERRUPTED"):
                        raise RuntimeError(cur.get("error") or cur.get("reason") or f"M4 ended with {st_val}")
                    time.sleep(0.35)
                playback_name = m4_res.get("playback_file") if isinstance(m4_res, dict) else None
                if playback_name not in {"playback_h264.mp4", "playback_h265.mp4"}:
                    raise RuntimeError("M4 returned an invalid playback artifact name")
                derived_dir = WORKSPACE_DIR / "full_video_jobs" / m4_jid / "derived"
                pb_path = derived_dir / playback_name
                lossless_path = derived_dir / "processing_lossless_ffv1.mkv"
                if (not pb_path.is_file() or not lossless_path.is_file()
                        or sha256_file(pb_path) != m4_res.get("playback_sha256")
                        or sha256_file(lossless_path) != m4_res.get("lossless_sha256")):
                    raise RuntimeError("M4 playback or lossless artifact failed hash verification")
                if m4_res.get("verification", {}).get("status") not in {
                    "VERIFIED_SOURCE_AND_DERIVED", "INTEGRITY_VERIFIED_TIME_NOT_INDEPENDENT"
                }:
                    raise RuntimeError("M4 source and derivative verification was not confirmed")
                cur_src = lossless_path
                last_video_url = m4_res.get("playback_url") or _safe_url_for(pb_path)
                last_frames_processed = int(m4_res.get("frame_count") or 0)
                if src_frames > 0 and last_frames_processed != src_frames:
                    frame_mapping_available = False
                applied.append({**stage_steps[0], "status": "applied"})
                all_artifacts.append({"role": "M4_STABILIZED_MP4", "path": str(pb_path), "url": last_video_url, "sha256": m4_res["playback_sha256"], "usable_as_input": False})
                all_artifacts.append({"role": "M4_STABILIZED_LOSSLESS_FFV1", "path": str(lossless_path), "url": m4_res.get("lossless_url") or _safe_url_for(lossless_path), "sha256": m4_res["lossless_sha256"], "usable_as_input": True})
            except RuntimeError as exc:
                if "cancelled" in str(exc).lower():
                    raise
                skipped.append({"module": "M4", "operation": "m4_stabilize", "reason": str(exc)})
                warnings.append(f"Stabilization failed ({exc}); continuing with photometric/detail steps.")
            except Exception as exc:
                skipped.append({"module": "M4", "operation": "m4_stabilize", "reason": str(exc)})
                warnings.append(f"Stabilization failed ({exc}); continuing with remaining preprocessing steps.")

        elif mod == "M5":
            stage_dir = out_root / f"stage_{idx}_m5"
            stage_dir.mkdir(parents=True, exist_ok=True)
            is_last_stage = (idx == len(stages) - 1)
            # Intermediate stages use lossless FFV1 MKV to prevent repeated MP4 re-compression.
            stage_formats = (
                (list(dict.fromkeys([*formats, "ffv1_mkv"])) if export_formats is None else formats)
                if is_last_stage
                else ["ffv1_mkv"]
            )
            recipe = PipelineRecipe(
                recipe_id=f"wb-prep-m5-{uuid.uuid4().hex[:8]}",
                name=plan.get("preset_name") or "Workbench Preprocessing M5",
                steps=[
                    OperationStepSpec(
                        step_id=f"s{idx}_{si}",
                        operation=str(s["operation"]),
                        params=dict(s.get("params") or {}),
                    )
                    for si, s in enumerate(stage_steps)
                ],
                allow_lead_operations=allow_lead,
                watermark_lead_outputs=watermark_lead,
            )
            res = VideoEnhancementRunner().process_video_job(
                job_id=f"wb_pm5_{uuid.uuid4().hex[:8]}",
                source_path=cur_src,
                output_dir=stage_dir,
                recipe=recipe,
                start_frame=cur_start,
                end_frame=cur_end,
                export_formats=stage_formats,
                progress_cb=_stage_cb,
                cancel_event=cancel_event,
            )
            stage_arts = []
            for a in res.get("artifacts", []):
                raw_p = a.get("path")
                abs_p = str(stage_dir / raw_p) if raw_p and not Path(str(raw_p)).is_absolute() and (stage_dir / str(raw_p)).is_file() else raw_p
                stage_arts.append({
                    **a,
                    "path": abs_p,
                    "url": _safe_url_for(abs_p, base_dir=stage_dir),
                    "usable_as_input": str(abs_p or "").lower().endswith((".mkv", ".mp4")),
                })
            mkv_art = next((a for a in stage_arts if str(a.get("path", "")).lower().endswith(".mkv")), None)
            mp4_art = next((a for a in stage_arts if str(a.get("path", "")).lower().endswith(".mp4")), None)
            vid_path = (mkv_art.get("path") if mkv_art else None) or res.get("primary_video_path") or (mp4_art.get("path") if mp4_art else None)
            if not vid_path or not Path(vid_path).is_file():
                raise RuntimeError("M5 preprocessing did not produce a valid video output.")
            pb_path = (mp4_art.get("path") if mp4_art else None) or res.get("primary_video_path") or vid_path
            pb_url = _safe_url_for(pb_path, base_dir=stage_dir)
            cur_src = Path(vid_path)
            cur_start = 0
            cur_end = None
            last_video_url = pb_url if str(pb_path).lower().endswith(".mp4") else last_video_url
            last_frames_processed = int(res.get("frames_processed") or 0)
            eff_tier = str(res.get("effective_tier") or eff_tier)
            eff_det = str(res.get("effective_determinism") or eff_det)
            eff_prov = str(res.get("effective_provenance") or eff_prov)
            is_ir = bool(res.get("is_ir_input", is_ir))
            wm_applied = wm_applied or bool(res.get("watermark_applied"))
            warnings.extend(res.get("warnings") or [])
            if not is_last_stage and str(vid_path).lower().endswith(".mkv"):
                warnings.append("INTERMEDIATE_LOSSLESS_FFV1: M5 -> next stage chained via lossless FFV1 MKV intermediate (zero intermediate MP4 recompression).")
            if res.get("manifest"):
                manifests.append(res["manifest"])
            all_artifacts.extend(stage_arts)
            for s in stage_steps:
                applied.append({**s, "status": "applied"})

        elif mod == "M6":
            stage_dir = out_root / f"stage_{idx}_m6"
            stage_dir.mkdir(parents=True, exist_ok=True)
            is_last_stage = (idx == len(stages) - 1)
            stage_formats = (
                (list(dict.fromkeys([*formats, "ffv1_mkv"])) if export_formats is None else formats)
                if is_last_stage
                else ["ffv1_mkv"]
            )
            recipe6 = M6PipelineRecipe(
                recipe_id=f"wb-prep-m6-{uuid.uuid4().hex[:8]}",
                name=plan.get("preset_name") or "Workbench Preprocessing M6",
                steps=[
                    M6OperationStepSpec(
                        step_id=f"s{idx}_{si}",
                        operation=str(s["operation"]),
                        params=dict(s.get("params") or {}),
                    )
                    for si, s in enumerate(stage_steps)
                ],
                allow_lead_operations=allow_lead,
                watermark_lead_outputs=watermark_lead,
            )
            res6 = M6StandaloneAdapter().restore_stream(
                M6StreamInput(
                    source_path=str(cur_src),
                    output_dir=str(stage_dir),
                    start_frame=cur_start,
                    end_frame=cur_end,
                    export_formats=stage_formats,
                ),
                M6ExecutionConfig(recipe=recipe6, apply_consistency_gate=True),
                job_id=f"wb_pm6_{uuid.uuid4().hex[:8]}",
                progress_cb=_stage_cb,
                cancel_check=cancel_check,
            )
            stage_arts = []
            for a in res6.artifacts:
                raw_p = a.get("path")
                abs_p = str(stage_dir / raw_p) if raw_p and not Path(str(raw_p)).is_absolute() and (stage_dir / str(raw_p)).is_file() else raw_p
                stage_arts.append({
                    **a,
                    "path": abs_p,
                    "url": _safe_url_for(abs_p, base_dir=stage_dir),
                    "usable_as_input": str(abs_p or "").lower().endswith((".mkv", ".mp4")),
                })
            mp4_art = next((a for a in stage_arts if str(a.get("path", "")).lower().endswith(".mp4")), None)
            mkv_art = next((a for a in stage_arts if str(a.get("path", "")).lower().endswith(".mkv")), None)
            chain_art = mkv_art or mp4_art
            if not chain_art or not chain_art.get("path") or not Path(str(chain_art["path"])).is_file():
                raise RuntimeError("M6 preprocessing did not produce a valid video output.")
            cur_src = Path(str(chain_art["path"]))
            cur_start = 0
            cur_end = None
            if mp4_art and mp4_art.get("url"):
                last_video_url = mp4_art.get("url")
            last_frames_processed = int((res6.manifest or {}).get("processed_frames") or last_frames_processed or 0)
            if str(res6.effective_tier).upper() == "LEAD":
                eff_tier = "LEAD"
            wm_applied = wm_applied or bool(res6.watermark_applied)
            warnings.extend(res6.warnings or [])
            if res6.manifest:
                manifests.append(res6.manifest)
            all_artifacts.extend(stage_arts)
            for s in stage_steps:
                applied.append({**s, "status": "applied"})

    # Deduplicate warnings preserving order and prioritize final video_url first in artifacts
    dedup_warnings = list(dict.fromkeys(str(w) for w in warnings if w)) + _media_derivative_warnings(src, formats, "M5")
    ordered_arts: List[Dict[str, Any]] = []
    pb_art = next((a for a in reversed(all_artifacts) if a.get("url") == last_video_url and str(a.get("path", "")).lower().endswith(".mp4")), None)
    final_chain_str = str(cur_src) if cur_src != src else None
    if pb_art:
        ordered_arts.append({"role": "PREPROCESSED_VIDEO", "path": pb_art["path"], "url": pb_art["url"], "usable_as_input": not bool(final_chain_str and final_chain_str.lower().endswith(".mkv"))})
    if final_chain_str and (not pb_art or final_chain_str != pb_art.get("path")):
        ordered_arts.append({"role": "PREPROCESSED_LOSSLESS_FFV1" if final_chain_str.lower().endswith(".mkv") else "PREPROCESSED_VIDEO", "path": final_chain_str, "url": _safe_url_for(final_chain_str), "usable_as_input": True})
    for a in all_artifacts:
        if not any(existing.get("path") == a.get("path") for existing in ordered_arts):
            ordered_arts.append(a)

    eligible = bool(applied and last_video_url and final_chain_str and Path(final_chain_str).is_file() and last_frames_processed > 0)
    return {
        "mode": plan.get("mode"),
        "preset_name": plan.get("preset_name"),
        "video_url": last_video_url,
        "frames_processed": last_frames_processed,
        "source_frame_offset": int(start_frame),
        "frame_mapping_available": bool(frame_mapping_available and eligible),
        "effective_tier": eff_tier,
        "effective_determinism": eff_det,
        "effective_provenance": eff_prov,
        "is_ir_input": is_ir,
        "watermark_applied": wm_applied,
        "applied_operations": applied,
        "skipped_operations": skipped,
        "warnings": list(dict.fromkeys(dedup_warnings)),
        "analysis_summary": plan.get("analysis_summary") or {},
        "recommendation_reasons": plan.get("recommendation_reasons") or [],
        "eligible_for_detection": eligible,
        "artifacts": ordered_arts,
        "manifest": manifests[-1] if manifests else None,
    }


def run_auto_preprocess_evidence(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    apply_detail_cleanup: bool = False,
    enable_stabilization: bool = False,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
    precomputed_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    if progress_cb:
        progress_cb({"stage": "Analyzing recording photometry", "progress_pct": 8.0})
    if precomputed_plan is None:
        plan = _plan_auto_preprocess(
            src,
            allow_lead=allow_lead,
            apply_detail_cleanup=apply_detail_cleanup,
            enable_stabilization=enable_stabilization,
            start_frame=start_frame,
            end_frame=end_frame,
        )
    else:
        selected = precomputed_plan.get("planned_steps")
        if not isinstance(selected, list) or not selected:
            raise ValueError("Automatic preprocessing plan has no executable steps")
        plan = _normalize_manual_steps(selected, allow_lead=allow_lead)
        if plan["skipped_operations"]:
            raise ValueError("Automatic preprocessing plan contains an unsupported or unavailable operation")
        plan.update({
            "mode": "automatic",
            "preset_name": "Measured Automatic Processing Plan",
            "analysis_summary": precomputed_plan.get("analysis_summary") or {},
            "recommendation_reasons": [str(precomputed_plan.get("reason") or "")],
        })
    return _execute_preprocess_plan(
        ev,
        src,
        plan,
        start_frame=start_frame,
        end_frame=end_frame,
        allow_lead=allow_lead,
        watermark_lead=watermark_lead,
        export_formats=export_formats,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        cancel_check=cancel_check,
    )


def run_manual_preprocess_evidence(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    steps: Optional[List[Dict[str, Any]]] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    plan = _normalize_manual_steps(steps, allow_lead=allow_lead)
    return _execute_preprocess_plan(
        ev,
        src,
        plan,
        start_frame=start_frame,
        end_frame=end_frame,
        allow_lead=allow_lead,
        watermark_lead=watermark_lead,
        export_formats=export_formats,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        cancel_check=cancel_check,
    )


def run_preprocess_preview_evidence(
    session_id: str,
    evidence_id: str,
    *,
    frame_index: int = 0,
    mode: str = "automatic",
    steps: Optional[List[Dict[str, Any]]] = None,
    allow_lead: bool = False,
    watermark_lead: bool = True,
    apply_detail_cleanup: bool = False,
    source_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    from m5_standalone.core.types import FrameContext, OperationStepSpec, PipelineRecipe
    from m5_standalone.pipeline.engine import PhotometricPipelineEngine
    from m5_standalone.video.io import decode_single_frame, iter_video_frames, probe_video
    from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
    from m6_standalone.integration.adapter import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    meta = probe_video(src)
    target = max(0, min(max(0, meta.frame_count - 1), int(frame_index)))

    if str(mode).lower() == "automatic":
        plan = _plan_auto_preprocess(src, allow_lead=allow_lead, apply_detail_cleanup=apply_detail_cleanup)
    else:
        plan = _normalize_manual_steps(steps, allow_lead=allow_lead)

    raw_frame, fmt, pts_us = decode_single_frame(src, target, meta=meta)
    cur_frame = np.array(raw_frame, copy=True)
    applied: List[Dict[str, Any]] = []
    skipped = list(plan.get("skipped_operations") or [])
    warnings = list(plan.get("warnings") or [])
    eff_tier = "EVIDENTIARY"
    wm_applied = False

    engine5 = PhotometricPipelineEngine()
    adapter6 = M6StandaloneAdapter()

    for st in plan.get("planned_steps") or []:
        mod = st["module"]
        if mod == "M4":
            skipped.append({"module": "M4", "operation": st["operation"], "reason": "Full-clip stabilization requires full video execution; single-frame preview shows spatial/photometric ops."})
            warnings.append("Single-frame preview excludes temporal M4 stabilization.")
            continue
        if mod == "M5":
            buf = [cur_frame]
            c_idx = 0
            if st["operation"] == "temporal_scene_aware":
                s_idx = max(0, target - 2)
                e_idx = min(max(0, meta.frame_count - 1), target + 2)
                buf = []
                for idx, _, arr in iter_video_frames(src, start_frame=s_idx, end_frame=e_idx, meta=meta):
                    if idx == target:
                        c_idx = len(buf)
                    buf.append(arr)
                if not buf:
                    buf = [cur_frame]
                    c_idx = 0
            rec = PipelineRecipe(
                recipe_id=f"wb-prev5-{uuid.uuid4().hex[:6]}",
                name="Preview M5",
                steps=[OperationStepSpec(step_id="p0", operation=st["operation"], params=dict(st.get("params") or {}))],
                allow_lead_operations=allow_lead,
                watermark_lead_outputs=watermark_lead,
            )
            r5 = engine5.execute_frame(cur_frame, rec, fmt=fmt, temporal_window=buf, temporal_center_index=c_idx, ctx=FrameContext(frame_index=target, pts=pts_us))
            cur_frame = r5.frame
            if r5.effective_tier.value.upper() == "LEAD":
                eff_tier = "LEAD"
            wm_applied = wm_applied or bool(r5.watermark_applied)
            warnings.extend(r5.warnings or [])
            applied.append({**st, "status": "applied"})
        elif mod == "M6":
            rec6 = M6PipelineRecipe(
                recipe_id=f"wb-prev6-{uuid.uuid4().hex[:6]}",
                name="Preview M6",
                steps=[M6OperationStepSpec(step_id="p6", operation=st["operation"], params=dict(st.get("params") or {}))],
                allow_lead_operations=allow_lead,
                watermark_lead_outputs=watermark_lead,
            )
            r6 = adapter6.restore_frame(M6FrameInput(frame=cur_frame, frame_index=target), M6ExecutionConfig(recipe=rec6, apply_consistency_gate=True))
            if r6.output_frame is not None:
                cur_frame = r6.output_frame
            if str(r6.effective_tier).upper() == "LEAD":
                eff_tier = "LEAD"
            wm_applied = wm_applied or bool(r6.watermark_applied)
            warnings.extend(r6.warnings or [])
            applied.append({**st, "status": "applied"})

    raw_art = _save_preview_png(raw_frame, "prep_raw")
    enh_art = _save_preview_png(cur_frame, "prep_enh")
    return {
        "frame_index": target,
        "pts_us": pts_us,
        "mode": plan.get("mode"),
        "preset_name": plan.get("preset_name"),
        "preview_scope": "single_frame",
        "raw_url": raw_art["url"],
        "processed_url": enh_art["url"],
        "effective_tier": eff_tier,
        "watermark_applied": wm_applied,
        "applied_operations": applied,
        "skipped_operations": skipped,
        "warnings": list(dict.fromkeys(str(w) for w in warnings if w)),
        "analysis_summary": plan.get("analysis_summary") or {},
    }


# ---------------------------------------------------------------------------
# M7 Object Detection, Tracking & Motion Analysis
# ---------------------------------------------------------------------------

def run_m7_analysis_evidence(
    session_id: str,
    evidence_id: str,
    *,
    model_id: str = "yolox_nano",
    tracker_type: str = "bytetrack",
    motion_method: str = "none",
    flow_method: str = "lucas_kanade",
    conf_threshold: float = 0.25,
    target_group: str = "all",
    custom_classes: Optional[List[str]] = None,
    runtime: str = "onnxruntime",
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from m7_standalone.integration.adapter import M7DetectionConfig, M7StandaloneAdapter

    ev = get_evidence(session_id, evidence_id)
    src, _ = _resolve_source(ev, source_path_override)
    out_dir = ARTIFACTS_DIR / f"m7_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = M7StandaloneAdapter()
    cfg_pub = M7DetectionConfig(
        model_id=model_id,
        runtime=runtime,
        target_group=target_group,
        custom_classes=list(custom_classes or []),
        tracker_type=tracker_type,
        motion_method=motion_method,
        flow_method=flow_method,
        conf_threshold=conf_threshold,
        sample_stride=sample_stride,
    )
    cfg = cfg_pub.to_internal(source_artifact_tier="evidentiary")
    formats = _checked_export_formats(export_formats)
    jid = f"wb_m7_{uuid.uuid4().hex[:8]}"
    res = adapter._runner.process_video(
        job_id=jid,
        source_path=str(src),
        output_dir=str(out_dir),
        cfg=cfg,
        start_frame=start_frame,
        end_frame=end_frame,
        export_formats=formats,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    all_dets = []
    for fsum in res.get("per_frame_summary", {}).values():
        all_dets.extend(fsum.get("detections", []))
    all_tracks = list(res.get("tracks", []))
    person_dets = [d for d in all_dets if str(d.get("class_name", "")).lower() == "person"]
    person_tracks = [t for t in all_tracks if str(t.get("class_name", "")).lower() == "person"]
    arts = [{**a, "url": _safe_url_for(a.get("path"), base_dir=out_dir), "usable_as_input": False, "is_annotated_overlay": True} for a in res.get("artifacts", [])]
    vid_art = next((a for a in arts if str(a.get("path", "")).endswith(".mp4")), None)
    return {
        "job_id": jid,
        "target_group": target_group,
        "runtime": runtime,
        "video_url": vid_art.get("url") if vid_art else None,
        "is_annotated_overlay": True,
        "usable_as_input": False,
        "comparison_metadata": {
            "is_crop": False,
            "source_frame_offset": int(start_frame),
            "frame_mapping_available": True,
        },
        "detection_count": len(all_dets),
        "track_count": len(all_tracks),
        "person_detection_count": len(person_dets),
        "person_track_count": len(person_tracks),
        "detections": all_dets[:250],
        "tracks": all_tracks[:100],
        "events": (res.get("events") or {}).get("events", [])[:40],
        "artifacts": arts,
        "warnings": _media_derivative_warnings(src, formats, "M7"),
        "telemetry": {"summary": res.get("summary", {}), "stage_timings_ms": res.get("stage_timings_ms", {})},
    }


# ---------------------------------------------------------------------------
# M8 Automatic License Plate Recognition (ALPR)
# ---------------------------------------------------------------------------

def run_m8_alpr_evidence(
    session_id: str,
    evidence_id: str,
    *,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    sample_stride: int = 1,
    restoration_mode: str = "compare_all",
    ocr_engine: str = "ppocr_v4_rec",
    manual_bbox_xyxy: Optional[List[float]] = None,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from m8_standalone.integration.adapter import M8PlateInput, M8RecognitionConfig, M8StandaloneAdapter
    from m8_standalone.core.validation import ensure_bgr_uint8, safe_crop_xyxy
    from m8_standalone.video.io import iter_decoded_frames, probe_video

    ev = get_evidence(session_id, evidence_id)
    src, src_sha = _resolve_source(ev, source_path_override)
    cfg_pub = M8RecognitionConfig(
        restoration_mode=restoration_mode,
        ocr_engine=ocr_engine,
        manual_bbox_xyxy=manual_bbox_xyxy,
    )
    adapter = M8StandaloneAdapter()
    if manual_bbox_xyxy is not None:
        if export_formats is not None:
            raise ValueError("Manual ROI mode does not export video")
        if sample_stride < 1:
            raise ValueError("sample_stride must be positive")
        if start_frame < 0 or (end_frame is not None and end_frame < start_frame):
            raise ValueError("Invalid manual ROI frame range")
        if len(manual_bbox_xyxy) != 4 or not all(np.isfinite(manual_bbox_xyxy)):
            raise ValueError("Manual ROI must contain four finite coordinates")
        x1, y1, x2, y2 = [float(v) for v in manual_bbox_xyxy]
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Manual ROI has no area")
        if progress_cb:
            progress_cb({"stage": "Decoding ROI burst frames", "progress_pct": 25.0, "frames_done": 0, "frames_total": 1})
        meta = probe_video(src)
        if meta.sha256.lower() != src_sha.lower():
            raise ValueError("Manual ROI source hash differs from registered evidence")
        last_frame = min(meta.frame_count - 1, end_frame) if end_frame is not None else meta.frame_count - 1
        if start_frame > last_frame:
            raise ValueError("Manual ROI frame range has no decodable frames")
        stride_f = max(sample_stride, (last_frame - start_frame + 24) // 24)
        crops, selected_indices, selected_pts = [], [], []
        for idx, pts_us, raw_frame in iter_decoded_frames(src, meta, start_frame=start_frame, end_frame=last_frame):
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Job cancelled by operator")
            if (idx - start_frame) % stride_f:
                continue
            bgr8, _ = ensure_bgr_uint8(raw_frame, bit_depth=meta.bit_depth)
            crop = safe_crop_xyxy(bgr8, (x1, y1, x2, y2), pad_ratio=0.0)
            if crop.size == 0:
                raise ValueError("Manual ROI is outside the decoded frame")
            crops.append(crop)
            selected_indices.append(idx)
            selected_pts.append(pts_us)
        if not crops:
            raise ValueError("Manual ROI frame range has no decodable frames")
        if progress_cb:
            progress_cb({"stage": "Running multi-frame plate OCR", "progress_pct": 70.0, "frames_done": len(crops), "frames_total": len(crops)})
        res = adapter.recognize_plate_crop(
            M8PlateInput(burst_frames=crops, crop_bgr=crops[0], frame_index=start_frame,
                         frame_indices=selected_indices, frame_pts_us=selected_pts, source_sha256=src_sha),
            cfg_pub,
        )
        if sha256_file(src).lower() != src_sha.lower():
            raise ValueError("Manual ROI source changed during analysis")
        return {
            "mode": "manual_roi_burst",
            "frames_analyzed": len(crops),
            "frame_indices_analyzed": selected_indices,
            "observations": [o.model_dump() for o in res.observations],
            "artifacts": [],
        }

    out_dir = ARTIFACTS_DIR / f"m8_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_pub.to_internal().model_copy(update={"sample_stride": sample_stride})
    formats = _checked_export_formats(export_formats)
    res = adapter._runner.process_video(
        job_id=f"wb_m8_{uuid.uuid4().hex[:8]}",
        source_path=str(src),
        output_dir=str(out_dir),
        cfg=cfg,
        start_frame=start_frame,
        end_frame=end_frame,
        export_formats=formats,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    source_evidence = res.get("manifest", {}).get("source_evidence", {})
    if (str(source_evidence.get("sha256_before", "")).lower() != src_sha.lower()
            or str(source_evidence.get("sha256_after", "")).lower() != src_sha.lower()):
        raise ValueError("M8 processed source hash differs from registered evidence")
    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Job cancelled by operator")
    arts = [{**a, "url": _safe_url_for(a.get("path"), base_dir=out_dir)} for a in res.get("artifacts", [])]
    return {
        "mode": "video_stream",
        "observations": res.get("observations", [])[:40],
        "artifacts": arts,
        "warnings": _media_derivative_warnings(src, formats, "M8"),
        "manifest": res.get("manifest"),
    }


# ---------------------------------------------------------------------------
# M9 Facial Region Enhancement & Restoration (Zero Biometrics)
# ---------------------------------------------------------------------------

def _extract_precomputed_m7_person_boxes(session_id: str, evidence_id: str) -> Optional[Dict[int, List[List[float]]]]:
    """Reuse persisted M7 person detections for M9 person-ROI zoom without rerunning whole-frame detection."""
    try:
        from forensic_workbench.backend.results_store import list_results

        rows = [r for r in list_results(session_id=session_id, evidence_id=evidence_id, operation="m7_analyze") if r.get("status") in ("COMPLETED", "SUCCEEDED")]
        if not rows:
            return None
        payload = rows[0].get("payload") or rows[0].get("result") or {}
        if isinstance(payload.get("m7_result"), dict):
            payload = payload["m7_result"]
        by_frame: Dict[int, List[List[float]]] = {}
        for tr in payload.get("tracks") or []:
            if str(tr.get("class_name", "")).lower() != "person":
                continue
            for obs in tr.get("observations") or []:
                if obs.get("is_predicted") or not obs.get("bbox_xyxy"):
                    continue
                fi = int(obs["frame_index"])
                by_frame.setdefault(fi, []).append(list(obs["bbox_xyxy"]))
        for det in payload.get("detections") or []:
            if str(det.get("class_name", "")).lower() == "person" and det.get("bbox_xyxy"):
                fi = int(det.get("frame_index", 0))
                by_frame.setdefault(fi, []).append(list(det["bbox_xyxy"]))
        return by_frame or None
    except Exception:
        return None


def run_m9_face_evidence(
    session_id: str,
    evidence_id: str,
    *,
    frame_index: int = 0,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    restoration_mode: str = "conservative",
    detector_id: str = "yunet_2023mar",
    enable_gfpgan: bool = False,
    gfpgan_blend: float = 0.80,
    enable_codeformer: bool = False,
    codeformer_fidelity: float = 0.75,
    enable_multiframe: bool = True,
    manual_bbox_xyxy: Optional[List[float]] = None,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    export_formats: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from m9_standalone.integration.adapter import M9FaceInput, M9RestorationConfig, M9StandaloneAdapter, M9StreamInput
    from forensic_workbench.adapters.m4_adapter import read_frames_bgr

    ev = get_evidence(session_id, evidence_id)
    src, src_sha = _resolve_source(ev, source_path_override)
    m7_boxes_by_frame = _extract_precomputed_m7_person_boxes(session_id, evidence_id) if manual_bbox_xyxy is None else None
    cfg = M9RestorationConfig(
        restoration_mode=restoration_mode,
        detector_id=detector_id,
        enable_gfpgan=enable_gfpgan,
        gfpgan_blend=gfpgan_blend,
        enable_codeformer=enable_codeformer,
        fidelity_weight=codeformer_fidelity,
        enable_multiframe_fusion=enable_multiframe,
        enable_m7_person_zoom=True,
        prefer_m7_person_rois=bool(m7_boxes_by_frame),
    )
    adapter = M9StandaloneAdapter()
    if not enable_multiframe:
        if export_formats is not None:
            raise ValueError("Single-frame mode does not export video")
        if cancel_check and cancel_check():
            raise RuntimeError("Job cancelled by operator")
        if progress_cb:
            progress_cb({"stage": "Detecting facial region on frame", "progress_pct": 30.0, "frames_done": 0, "frames_total": 1})
        frames, timestamps_s = read_frames_bgr(src, start_frame=frame_index, max_frames=1)
        pts_us = int(round(timestamps_s[0] * 1_000_000)) if timestamps_s else None
        res = adapter.enhance_face(
            M9FaceInput(
                frame=frames[0],
                frame_index=frame_index,
                pts_us=pts_us,
                manual_bbox_xyxy=manual_bbox_xyxy,
                m7_person_boxes=(m7_boxes_by_frame or {}).get(frame_index),
                source_sha256=src_sha,
            ),
            cfg,
        )
        observations = [o.model_dump() for o in res.observations]
        artifacts: List[Dict[str, Any]] = []
        comparisons: List[Dict[str, Any]] = []
        if observations:
            image_dir = ARTIFACTS_DIR / f"m9_still_{uuid.uuid4().hex[:8]}"
            image_dir.mkdir(parents=True, exist_ok=False)
        else:
            source_preview = _save_preview_png(frames[0], "m9_no_face")
            artifacts.append({"role": "SOURCE_FRAME_NO_FACE_DETECTED", **source_preview})
        for index, observation in enumerate(observations):
            image_urls: Dict[str, str] = {}
            alts_dict = observation.get("alternatives", {}) or {}
            # Save source & conservative first, then any generated neural/GFPGAN/CodeFormer variants
            for variant, alternative in alts_dict.items():
                encoded = alternative.get("image_b64")
                if not encoded:
                    continue
                prefix = "data:image/png;base64,"
                if not encoded.startswith(prefix):
                    raise RuntimeError("M9 comparison image has an unexpected encoding")
                image_bytes = base64.b64decode(encoded[len(prefix):], validate=True)
                if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise RuntimeError("M9 comparison image is not PNG")
                path = image_dir / f"region_{index}_{variant}.png"
                path.write_bytes(image_bytes)
                url = artifact_url(path)
                image_urls[variant] = url
                alternative["image_b64"] = None
                alternative["image_url"] = url
                if variant == "original_crop":
                    role = "SOURCE_FACE_CROP"
                elif variant == "conservative":
                    role = "RESTORED_FACE"
                elif alternative.get("effective_tier") == "lead":
                    role = f"AI_RECONSTRUCTED_LEAD_{variant.upper()}"
                else:
                    role = f"FACE_VARIANT_{variant.upper()}"
                artifacts.append({"role": role, "variant": variant, "path": str(path), "url": url, "sha256": sha256_file(path)})
            if "original_crop" not in image_urls or "conservative" not in image_urls:
                raise RuntimeError("M9 did not provide both original_crop and conservative comparison images")
            lead_urls = {k: v for k, v in image_urls.items() if k not in ("original_crop", "aligned_source", "conservative")}
            comparisons.append({
                "source_url": image_urls["original_crop"],
                "restored_url": image_urls["conservative"],
                "is_crop": True,
                "source_frame_index": int(frame_index),
                "bbox_xyxy": observation.get("bbox_xyxy"),
                **({"lead_urls": lead_urls} if lead_urls else {}),
            })
        if progress_cb:
            progress_cb({"stage": "Restored facial region", "progress_pct": 92.0, "frames_done": 1, "frames_total": 1})
        if enable_gfpgan or enable_codeformer:
            adapter.unload_models("gfpgan_v1_4")
            adapter.unload_models("codeformer_v0_1")
        primary_comp = comparisons[0] if comparisons else {}
        return {
            "biometric_identity_enabled": False,
            "mode": "single_frame",
            "frame_mapping_available": True,
            "source_frame_offset": int(frame_index),
            "comparison_metadata": {
                "is_crop": bool(comparisons),
                "source_frame_index": int(frame_index),
                "source_frame_offset": int(frame_index),
                "frame_mapping_available": True,
                "crop_bbox_xyxy": primary_comp.get("bbox_xyxy"),
                "original_crop_url": primary_comp.get("source_url"),
                "processed_crop_url": primary_comp.get("restored_url"),
            },
            "observations": observations,
            "artifacts": artifacts,
            "comparison_images": comparisons,
        }

    out_dir = ARTIFACTS_DIR / f"m9_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = _checked_export_formats(export_formats)
    res = adapter.restore_stream(
        M9StreamInput(
            source_path=str(src),
            output_dir=str(out_dir),
            start_frame=start_frame,
            end_frame=end_frame,
            export_formats=formats,
            manual_bbox_xyxy=manual_bbox_xyxy,
            m7_person_boxes_by_frame=m7_boxes_by_frame,
        ),
        cfg,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    if enable_gfpgan or enable_codeformer:
        adapter.unload_models("gfpgan_v1_4")
        adapter.unload_models("codeformer_v0_1")
    arts = [{**a, "url": _safe_url_for(a.get("path"), base_dir=out_dir)} for a in res.artifacts]
    frame_count = next((int(a.get("frames_written", 0)) for a in res.artifacts if str(a.get("role", "")).startswith("annotated_video_")), 0)
    return {
        "biometric_identity_enabled": False,
        "mode": "multiframe_stream",
        "frames_processed": frame_count,
        "frames_total": frame_count,
        "observations": [o.model_dump() for o in res.observations[:30]],
        "artifacts": arts,
        "warnings": _media_derivative_warnings(src, formats, "M9"),
        "manifest": res.manifest,
    }


# ---------------------------------------------------------------------------
# Unified End-to-End Workflows A-F
# ---------------------------------------------------------------------------

def run_integrated_workbench_workflow(
    session_id: str,
    evidence_id: str,
    config: IntegratedWorkflowConfig,
    *,
    source_path_override: Optional[str] = None,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
) -> Dict[str, Any]:
    if progress_cb:
        progress_cb({"stage": "Ingesting source reference", "progress_pct": 12.0})
    ev_ref = _ensure_single_intake_ref(session_id, evidence_id, source_path_override=source_path_override)
    if cancel_check and cancel_check():
        raise RuntimeError("Job cancelled by operator")
    if progress_cb:
        progress_cb({"stage": f"Executing integrated workflow ({config.workflow.value})", "progress_pct": 45.0})
    with _SessionLocal() as db:
        res = execute_integrated_workflow(
            db,
            ev_ref,
            config,
            _INT_RUNS_DIR,
            operator="Workbench Analyst",
        )
    if cancel_check and cancel_check():
        raise RuntimeError("Job cancelled by operator")
    if progress_cb:
        progress_cb({"stage": "Collecting stage artifacts", "progress_pct": 90.0})
    data = res.model_dump()
    for art in data.get("artifacts", []):
        art["url"] = _safe_url_for(art.get("storage_path"))
    data["manifest_url"] = _safe_url_for(data.get("manifest_path"))
    return data
