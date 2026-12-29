"""Command-line interface for Standalone M10 Multi-Camera Vehicle Re-ID."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from m10_standalone.core.types import CameraTopologyEdge, ClockOffsetConfig
from m10_standalone.export.exporter import export_candidates_csv, export_case_json
from m10_standalone.models.extractor import unload_all_m10_models
from m10_standalone.pipeline.runner import M10PipelineRunner
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.timeline.engine import build_cross_camera_timeline


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PS-09 Standalone M10 Multi-Camera Vehicle Re-ID CLI")
    parser.add_argument("--workspace", default=None, help="M10 workspace directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_case = sub.add_parser("create-case")
    p_case.add_argument("--name", required=True)
    p_case.add_argument("--case-id", default=None)

    p_cam = sub.add_parser("add-camera")
    p_cam.add_argument("--case-id", required=True)
    p_cam.add_argument("--name", required=True)
    p_cam.add_argument("--camera-id", default=None)
    p_cam.add_argument("--offset-s", type=float, default=0.0)
    p_cam.add_argument("--drift-ppm", type=float, default=0.0)
    p_cam.add_argument("--clock-mode", default="manual_offset")

    p_rec = sub.add_parser("add-recording")
    p_rec.add_argument("--case-id", required=True)
    p_rec.add_argument("--camera-id", required=True)
    p_rec.add_argument("--file", required=True)
    p_rec.add_argument("--start-iso", default=None)

    p_topo = sub.add_parser("add-topology")
    p_topo.add_argument("--case-id", required=True)
    p_topo.add_argument("--from-cam", required=True)
    p_topo.add_argument("--to-cam", required=True)
    p_topo.add_argument("--min-s", type=float, default=1.0)
    p_topo.add_argument("--max-s", type=float, default=60.0)

    p_run = sub.add_parser("run")
    p_run.add_argument("--case-id", required=True)
    p_run.add_argument("--profile", default="balanced", choices=["fast", "balanced", "maximum_recovery"])
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--stride", type=int, default=2)
    p_run.add_argument("--force", action="store_true")

    p_cands = sub.add_parser("list-candidates")
    p_cands.add_argument("--case-id", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--case-id", required=True)
    p_exp.add_argument("--fmt", default="json", choices=["json", "csv"])
    p_exp.add_argument("--out", required=True)

    sub.add_parser("unload-models")

    args = parser.parse_args(argv)
    ws = Path(args.workspace) if args.workspace else (Path(__file__).resolve().parent / "workspace")
    store = M10CaseStore(ws / "m10_cases.db")
    runner = M10PipelineRunner(store=store, workspace_dir=ws)

    if args.cmd == "create-case":
        c = store.create_case(name=args.name, case_id=args.case_id)
        print(json.dumps(c.model_dump(), indent=2))
        return 0
    if args.cmd == "add-camera":
        cam = store.add_camera(
            case_id=args.case_id,
            name=args.name,
            camera_id=args.camera_id,
            clock_config=ClockOffsetConfig(mode=args.clock_mode, offset_seconds=args.offset_s, drift_rate_ppm=args.drift_ppm),
        )
        print(json.dumps(cam.model_dump(), indent=2))
        return 0
    if args.cmd == "add-recording":
        rec = store.add_recording(
            case_id=args.case_id,
            camera_id=args.camera_id,
            file_path=args.file,
            recording_start_iso=args.start_iso,
        )
        print(json.dumps(rec.model_dump(exclude={"pts_timestamps_s"}), indent=2))
        return 0
    if args.cmd == "add-topology":
        edge = store.upsert_topology_edge(
            CameraTopologyEdge(
                edge_id=f"edge_{args.from_cam}_{args.to_cam}",
                case_id=args.case_id,
                from_camera_id=args.from_cam,
                to_camera_id=args.to_cam,
                min_travel_seconds=args.min_s,
                max_travel_seconds=args.max_s,
            )
        )
        print(json.dumps(edge.model_dump(), indent=2))
        return 0
    if args.cmd == "run":
        res = runner.run_full_pipeline(
            case_id=args.case_id,
            profile=args.profile,
            model_id=args.model,
            sample_stride=args.stride,
            force_recompute=args.force,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "list-candidates":
        cands = store.list_candidates(args.case_id)
        print(json.dumps([c.model_dump() for c in cands], indent=2))
        return 0
    if args.cmd == "export":
        case = store.get_case(args.case_id)
        if not case:
            print(json.dumps({"error": "Case not found"}))
            return 1
        tracks = store.list_vehicle_tracks(args.case_id)
        cands = store.list_candidates(args.case_id)
        out_p = Path(args.out)
        if args.fmt == "csv":
            export_candidates_csv(out_p, cands, {t.global_track_uid: t for t in tracks})
        else:
            tl = build_cross_camera_timeline(args.case_id, store.list_cameras(args.case_id), tracks, cands, store.list_sync_anchors(args.case_id), store.list_person_bookmarks(args.case_id))
            export_case_json(out_p, case, store.list_cameras(args.case_id), tracks, cands, store.list_review_history(args.case_id), store.list_person_bookmarks(args.case_id), store.list_topology_edges(args.case_id), tl)
        print(json.dumps({"exported": str(out_p)}))
        return 0
    if args.cmd == "unload-models":
        print(json.dumps({"unloaded_sessions": unload_all_m10_models()}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
