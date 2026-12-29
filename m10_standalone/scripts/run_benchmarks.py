"""CPU benchmark suite for M10 models (`osnet_ain` & `siglip2_naflex`) and profiles (`fast`, `balanced`, `maximum_recovery`)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("LOCALAPPDATA", tempfile.gettempdir())

from m10_standalone.clock.synchronizer import iso_to_epoch
from m10_standalone.core.types import CameraTopologyEdge, ClockOffsetConfig
from m10_standalone.models.extractor import VehicleReIDExtractor, unload_all_m10_models
from m10_standalone.pipeline.runner import M10PipelineRunner
from m10_standalone.registry.case_store import M10CaseStore
from m10_standalone.tests.test_m10_standalone import _build_precomputed_m7_dict, _make_synthetic_camera_video


def _eval_retrieval_metrics(ranks: List[int]) -> Dict[str, float]:
    if not ranks:
        return {"rank1": 0.0, "rank5": 0.0, "map": 0.0}
    r1 = sum(1 for r in ranks if r == 1) / len(ranks)
    r5 = sum(1 for r in ranks if r <= 5) / len(ranks)
    ap = sum(1.0 / r for r in ranks) / len(ranks)
    return {"rank1": round(r1, 4), "rank5": round(r5, 4), "map": round(ap, 4)}


def main() -> None:
    proc = psutil.Process()
    out_report: Dict[str, Any] = {
        "hardware": {
            "cpu_count": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "profile_benchmarks": {},
        "real_cctv_split_clip_benchmark": {},
    }

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        # 1. Multi-vehicle controlled cross-camera corpus (6 distinct vehicles across 2 cameras with severe blue/dim lighting shift)
        specs = [
            {"id": f"veh_{i}", "class_name": "car" if i % 2 == 0 else "truck", "start_x": 50 + (i * 15) % 80, "end_x": 380, "cy": 70 + (i % 3) * 75, "w": 110 + i * 6, "h": 66 + i * 4, "body_bgr": ((30 * i + 40) % 230, (90 * i + 20) % 230, (210 - 30 * i) % 230), "stripe_bgr": ((240 - 35 * i) % 255, (50 * i) % 255, 220), "label": f"KL0{i}"}
            for i in range(6)
        ]
        # Make separate passes per vehicle to avoid overlap occlusion
        ws = root / "ws"
        v1_paths: List[Path] = []
        v2_paths: List[Path] = []
        gt1_all: Dict[int, Dict[str, List[float]]] = {}
        gt2_all: Dict[int, Dict[str, List[float]]] = {}

        for idx, sp in enumerate(specs):
            p1 = root / f"c1_{idx}.mp4"
            p2 = root / f"c2_{idx}.mp4"
            _make_synthetic_camera_video(p1, 25.0, 12, 480, 300, [sp], lighting_gain=1.0, blue_tint=0.0)
            _make_synthetic_camera_video(p2, 15.0, 10, 480, 300, [sp], lighting_gain=0.65, blue_tint=24.0)
            v1_paths.append(p1)
            v2_paths.append(p2)

        for profile in ["fast", "balanced", "maximum_recovery"]:
            unload_all_m10_models()
            p_ws = ws / profile
            store = M10CaseStore(p_ws / "m10.db")
            runner = M10PipelineRunner(store=store, workspace_dir=p_ws)
            case = store.create_case(f"Bench {profile}", case_id=f"bench_{profile}")
            c1 = store.add_camera(case.case_id, "Cam1", camera_id="cam1")
            c2 = store.add_camera(case.case_id, "Cam2", camera_id="cam2")
            m7_map = {}
            for idx, sp in enumerate(specs):
                r1 = store.add_recording(case.case_id, c1.camera_id, v1_paths[idx], recording_start_iso=f"2026-12-05T10:0{idx}:00Z")
                r2 = store.add_recording(case.case_id, c2.camera_id, v2_paths[idx], recording_start_iso=f"2026-12-05T10:0{idx}:08Z")
                g1 = _make_synthetic_camera_video(v1_paths[idx], 25.0, 12, 480, 300, [sp], lighting_gain=1.0, blue_tint=0.0)
                g2 = _make_synthetic_camera_video(v2_paths[idx], 15.0, 10, 480, 300, [sp], lighting_gain=0.65, blue_tint=24.0)
                m7_map[r1.recording_id] = _build_precomputed_m7_dict(g1, [sp])
                m7_map[r2.recording_id] = _build_precomputed_m7_dict(g2, [sp])

            store.upsert_topology_edge(CameraTopologyEdge(edge_id="e12", case_id=case.case_id, from_camera_id="cam1", to_camera_id="cam2", min_travel_seconds=3.0, max_travel_seconds=15.0))
            t0 = time.perf_counter()
            res = runner.run_full_pipeline(case_id=case.case_id, profile=profile, precomputed_m7_by_recording=m7_map)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rss_mb = proc.memory_info().rss / (1024 ** 2)

            # Check Rank-1 across paired Cam1->Cam2 recordings
            recs = store.list_recordings(case.case_id)
            cam1_tracks = store.list_vehicle_tracks(case.case_id, camera_id="cam1")
            ranks = []
            for qt in cam1_tracks:
                cands = store.list_candidates(case.case_id, query_global_track_uid=qt.global_track_uid)
                # True partner shares same recording start minute index
                q_suffix = qt.recording_id
                q_rec_idx = [i for i, r in enumerate(recs) if r.recording_id == q_suffix][0]
                expected_rec = recs[q_rec_idx + 1].recording_id
                found_rank = 99
                for rank_i, cand in enumerate(cands, start=1):
                    if expected_rec in cand.target_global_track_uid:
                        found_rank = rank_i
                        break
                ranks.append(found_rank)

            out_report["profile_benchmarks"][profile] = {
                "model_id": res["model_id"],
                "runtime_used": res["runtime_used"],
                "track_count": res["track_count"],
                "candidate_count": res["candidate_count"],
                "timings_ms": res["timings_ms"],
                "wall_ms": round(elapsed_ms, 2),
                "rss_mb": round(rss_mb, 1),
                "retrieval_metrics": _eval_retrieval_metrics(ranks),
            }

        # 2. Honest Real CCTV Sample Segment Split Benchmark using real project CCTV traffic clip + real M7 YOLOX-s
        sample_candidates = list(Path("./m5_standalone/workspace_data/uploads").glob("*.mp4")) + list(Path("./forensic_workbench/workspace/uploads").glob("*.mp4"))
        real_clip = next((p for p in sample_candidates if "licence-plate" in p.name or "5977704" in p.name or p.stat().st_size > 200_000), None)
        if real_clip is not None:
            # Create Camera A (frames 100..220) and Camera B (frames 130..250 cooler/dimmer) from real CCTV video
            cap = cv2.VideoCapture(str(real_clip))
            frames = []
            for fi in range(260):
                ok, frm = cap.read()
                if not ok:
                    break
                if fi >= 60:
                    frames.append(frm)
            cap.release()
            if len(frames) >= 80:
                seg_a = root / "real_cam_a.mp4"
                seg_b = root / "real_cam_b.mp4"
                h, w = frames[0].shape[:2]
                wa = cv2.VideoWriter(str(seg_a), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
                wb = cv2.VideoWriter(str(seg_b), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
                for f in frames[:60]:
                    wa.write(f)
                for f in frames[30:90]:
                    fb = np.clip(f.astype(np.float32) * 0.78 + np.array([15, 2, -5]), 0, 255).astype(np.uint8)
                    wb.write(fb)
                wa.release()
                wb.release()

                r_ws = root / "real_ws"
                r_store = M10CaseStore(r_ws / "m10.db")
                r_runner = M10PipelineRunner(store=r_store, workspace_dir=r_ws)
                r_case = r_store.create_case("Real CCTV Split Segment Eval", case_id="real_cctv")
                rc1 = r_store.add_camera(r_case.case_id, "Real Clip Cam A", camera_id="rc1")
                rc2 = r_store.add_camera(r_case.case_id, "Real Clip Cam B (Shifted Lighting)", camera_id="rc2")
                r_store.add_recording(r_case.case_id, rc1.camera_id, seg_a, recording_start_iso="2026-12-05T14:00:00Z")
                r_store.add_recording(r_case.case_id, rc2.camera_id, seg_b, recording_start_iso="2026-12-05T14:00:01Z")
                r_sum = r_runner.run_full_pipeline(r_case.case_id, profile="balanced", detector_id="yolox_s", sample_stride=3, conf_threshold=0.25)
                cands_r = r_store.list_candidates(r_case.case_id)
                out_report["real_cctv_split_clip_benchmark"] = {
                    "source_clip": real_clip.name,
                    "note": "Honest authorized real CCTV video overlapping segment split with cool lighting shift (NOT an independent external multi-camera dataset).",
                    "track_count": r_sum["track_count"],
                    "candidate_count": r_sum["candidate_count"],
                    "timings_ms": r_sum["timings_ms"],
                    "top_raw_similarity": cands_r[0].score.raw_appearance_similarity if cands_r else None,
                    "top_norm_similarity": cands_r[0].score.normalized_appearance_similarity if cands_r else None,
                }

    out_dir = Path("./reports/M10_IMPLEMENTATION")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "benchmark_results.json"
    out_file.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(json.dumps(out_report, indent=2))


if __name__ == "__main__":
    main()
