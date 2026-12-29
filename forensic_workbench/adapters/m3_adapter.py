"""Isolated M3 Enhancement Engine Adapter (Registry, Params, Pipeline, Math Cards, Replay)."""

from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from forensic_workbench.adapters.media_proxy import build_mp4_from_frames, inspect_media_readonly, read_frames_bgr, save_png_artifact
from forensic_workbench.backend.config import ARTIFACTS_DIR


os.environ.setdefault("JWT_SECRET", "workbench-readonly-dev-secret-minimum-32-chars")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")


_PARAM_SCHEMAS: Dict[str, List[Dict[str, Any]]] = {
    "clahe_gamma": [
        {"name": "clip_limit", "type": "float", "default": 2.0, "min": 0.5, "max": 12.0, "step": 0.5, "help": "CLAHE contrast clipping threshold (>0)."},
        {"name": "gamma", "type": "float", "default": 1.2, "min": 0.2, "max": 4.0, "step": 0.1, "help": "Power-law L-channel gamma correction (>0)."},
        {"name": "tile_size", "type": "int", "default": 8, "min": 2, "max": 32, "step": 2, "help": "Tile grid size for LAB CLAHE (>=2)."},
    ],
    "deinterlace": [
        {"name": "mode", "type": "select", "default": "linear", "options": ["linear", "line_double", "bob"], "help": "Spatial scanline reconstruction mode."},
    ],
    "temporal_median_denoise": [
        {"name": "window_radius", "type": "int", "default": 1, "min": 1, "max": 10, "step": 1, "help": "Half-window radius in adjacent frames (1..10)."},
    ],
    "homography_stabilize": [
        {"name": "ref_frame_index", "type": "int", "default": 0, "min": 0, "max": 50, "step": 1, "help": "Reference frame index in clip window (>=0)."},
    ],
    "lead_generative_sr_stub": [
        {"name": "scale", "type": "int", "default": 2, "min": 2, "max": 4, "step": 1, "help": "Synthetic upscaling factor (LEAD-tier only; non-evidentiary)."},
    ],
    "m4_detect_interlacing": [
        {"name": "comb_threshold", "type": "float", "default": 0.85, "min": 0.1, "max": 5.0, "step": 0.05, "help": "Field parity comb energy threshold."},
    ],
    "m4_deinterlace_evidentiary": [],
    "m4_deinterlace_interpolated": [],
    "m4_stabilize_estimate": [
        {"name": "ref_frame_index", "type": "int", "default": 0, "min": 0, "max": 50, "step": 1, "help": "Reference frame index."},
    ],
    "m4_compose_warp": [],
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def list_m3_operations() -> List[Dict[str, Any]]:
    from cctv_forensics.m3_engine.registry import registry

    items = []
    for name, op in sorted(registry._ops.items(), key=lambda item: item[0]):
        items.append({
            "name": op.name,
            "version": op.version,
            "determinism_class": op.determinism_class.value,
            "default_tier": op.default_tier.value,
            "math_card": op.math_card,
            "params_schema": _PARAM_SCHEMAS.get(op.name, []),
            "workbench_interactive_supported": op.name in {
                "clahe_gamma",
                "deinterlace",
                "temporal_median_denoise",
                "homography_stabilize",
                "lead_generative_sr_stub",
                "m4_detect_interlacing",
                "m4_deinterlace_evidentiary",
                "m4_deinterlace_interpolated",
                "m4_stabilize_estimate",
            },
        })
    return items


def execute_m3_single_operation(
    video_path: Path,
    *,
    operation: str,
    params: Dict[str, Any],
    tier: str,
    start_frame: int = 0,
    max_frames: Optional[int] = None,
    seed: int = 42,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute one registered M3 operation through DAG/Taint enforcement across the entire video (or explicit slice)."""
    from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
    from cctv_forensics.m3_engine.dag import DAGPlanner
    from cctv_forensics.m3_engine.registry import registry
    from cctv_forensics.m3_engine.replay import ReplayManager
    from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
    from cctv_forensics.m3_engine.taint import TaintEngine
    from cctv_forensics.shared.types import DeterminismClass, OperationalTier

    t0 = time.perf_counter()
    op = registry.get(operation)
    req_tier = OperationalTier(tier.lower())

    node = RecipeNode(
        node_id="n1",
        operation=operation,
        params=params,
        inputs=["SOURCE_EVIDENCE"],
        tier=op.default_tier,
        determinism_class=op.determinism_class,
        seed=seed,
    )
    recipe = RecipeDAG(
        recipe_id=f"REC-WB-{uuid.uuid4().hex[:8].upper()}",
        case_id="WB-DEMO",
        evidence_id="WB-EVID",
        name=f"Workbench {operation}",
        tier=req_tier,
        determinism_class=op.determinism_class,
        nodes=[node],
    )
    ordered = DAGPlanner.validate_and_sort(recipe)
    TaintEngine.apply_taint_and_validate(recipe, ordered)
    op.validate_params(params)

    if progress_cb:
        progress_cb({"stage": "Decoding video frames", "progress_pct": 15.0})
    frames, _ = read_frames_bgr(video_path, start_frame=start_frame, max_frames=max_frames)
    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Job cancelled by operator")
    if progress_cb:
        progress_cb({"stage": f"Applying M3 {operation}", "progress_pct": 45.0, "frames_total": len(frames)})
    out_frames = op.execute(frames, params, seed=seed)
    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Job cancelled by operator")
    if progress_cb:
        progress_cb({"stage": "Encoding processed output video", "progress_pct": 85.0, "frames_done": len(out_frames), "frames_total": len(frames)})
    if not out_frames:
        raise RuntimeError(f"Operation '{operation}' returned zero frames")

    replay_check = None
    if op.determinism_class in {DeterminismClass.D0, DeterminismClass.D1}:
        sample_n = min(len(frames), 12)
        out_repeat = op.execute(frames[:sample_n], params, seed=seed)
        replay_check = _json_safe(ReplayManager.compare_frames(out_frames[:sample_n], out_repeat, op.determinism_class))

    orig_info = save_png_artifact(frames[0], f"m3_{operation}_orig")
    show_idx = min(len(out_frames) - 1, len(frames) // 2 if operation == "temporal_median_denoise" else 0)
    if show_idx != 0:
        orig_info = save_png_artifact(frames[show_idx], f"m3_{operation}_orig_f{start_frame + show_idx}")
    proc_img = out_frames[show_idx]
    proc_info = save_png_artifact(proc_img, f"m3_{operation}_out")
    fps_val = float(inspect_media_readonly(video_path).get("fps") or 25.0)
    out_mp4 = build_mp4_from_frames(out_frames, fps=fps_val, prefix=f"m3_{operation}_video")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "operation": operation,
        "version": op.version,
        "requested_tier": tier,
        "effective_tier": recipe.tier.value,
        "determinism_class": op.determinism_class.value,
        "math_card": op.math_card,
        "params_used": params,
        "frames_processed": len(out_frames),
        "displayed_frame_index": start_frame + show_idx,
        "original_image": orig_info,
        "processed_image": proc_info,
        "processed_video": out_mp4,
        "original_pixel_sha256": hash_decoded_frame(frames[show_idx]),
        "processed_pixel_sha256": hash_decoded_frame(proc_img),
        "in_process_replay_check": replay_check,
        "duration_ms": round(elapsed_ms, 2),
        "recipe_hash": recipe.compute_recipe_hash(),
        "provenance_note": "Executed in isolated workbench adapter via cctv_forensics.m3_engine; full-sequence real pixel output.",
    }


def execute_m3_pipeline(
    video_path: Path,
    *,
    tier: str,
    nodes_spec: List[Dict[str, Any]],
    start_frame: int = 0,
    max_frames: Optional[int] = None,
    seed: int = 42,
    progress_cb: Optional[Any] = None,
    cancel_event: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute an ordered M3 DAG recipe and capture per-node intermediate PNGs + Math Cards."""
    from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
    from cctv_forensics.m3_engine.dag import DAGPlanner
    from cctv_forensics.m3_engine.registry import registry
    from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
    from cctv_forensics.m3_engine.taint import TaintEngine
    from cctv_forensics.shared.types import OperationalTier

    t0 = time.perf_counter()
    req_tier = OperationalTier(tier.lower())
    recipe_nodes: List[RecipeNode] = []
    for raw in nodes_spec:
        op = registry.get(raw["operation"])
        recipe_nodes.append(
            RecipeNode(
                node_id=raw["node_id"],
                operation=raw["operation"],
                params=raw.get("params") or {},
                inputs=raw.get("inputs") or ["SOURCE_EVIDENCE"],
                tier=op.default_tier,
                determinism_class=op.determinism_class,
                seed=seed,
            )
        )

    recipe = RecipeDAG(
        recipe_id=f"REC-PIPE-{uuid.uuid4().hex[:8].upper()}",
        case_id="WB-DEMO",
        evidence_id="WB-EVID",
        name="Workbench Multi-Node Pipeline",
        tier=req_tier,
        nodes=recipe_nodes,
    )
    ordered = DAGPlanner.validate_and_sort(recipe)
    TaintEngine.apply_taint_and_validate(recipe, ordered)

    if progress_cb:
        progress_cb({"stage": "Decoding source frames", "progress_pct": 12.0})
    frames, _ = read_frames_bgr(video_path, start_frame=start_frame, max_frames=max_frames)
    source_hash = hashlib.sha256(video_path.read_bytes()[:1024 * 1024]).hexdigest()
    frame_map: Dict[str, List[np.ndarray]] = {"SOURCE_EVIDENCE": frames}
    hash_map: Dict[str, str] = {"SOURCE_EVIDENCE": source_hash}

    orig_info = save_png_artifact(frames[0], "m3_pipe_source")
    step_results: List[Dict[str, Any]] = []

    total_nodes = max(1, len(ordered))
    for n_idx, node in enumerate(ordered):
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Job cancelled by operator")
        if progress_cb:
            progress_cb({
                "stage": f"Executing step {n_idx + 1}/{total_nodes}: {node.operation}",
                "progress_pct": round(18.0 + (n_idx / total_nodes) * 65.0, 1),
                "frames_total": len(frames),
            })
        op = registry.get(node.operation)
        op.validate_params(node.params)
        step_t0 = time.perf_counter()
        parent_id = node.inputs[0]
        out_frames = op.execute(frame_map[parent_id], node.params, seed=node.seed)
        frame_map[node.node_id] = out_frames
        node_hash = node.compute_node_hash(hash_map)
        hash_map[node.node_id] = node_hash
        art_info = save_png_artifact(out_frames[0], f"m3_pipe_{node.node_id}_{node.operation}")
        step_results.append({
            "node_id": node.node_id,
            "operation": node.operation,
            "inputs": node.inputs,
            "params": node.params,
            "tier": node.tier.value,
            "determinism_class": node.determinism_class.value,
            "node_hash": node_hash,
            "pixel_sha256": hash_decoded_frame(out_frames[0]),
            "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 2),
            "artifact": art_info,
            "math_card": op.math_card,
        })

    last_frames = frame_map[ordered[-1].node_id] if ordered else frames
    fps_val = float(inspect_media_readonly(video_path).get("fps") or 25.0)
    pipe_mp4 = build_mp4_from_frames(last_frames, fps=fps_val, prefix="m3_pipeline_video")

    return {
        "recipe_id": recipe.recipe_id,
        "recipe_hash": recipe.compute_recipe_hash(),
        "effective_tier": recipe.tier.value,
        "effective_determinism_class": recipe.determinism_class.value,
        "frames_processed": len(last_frames),
        "source_image": orig_info,
        "steps": step_results,
        "final_image": step_results[-1]["artifact"] if step_results else orig_info,
        "processed_video": pipe_mp4,
        "total_duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
