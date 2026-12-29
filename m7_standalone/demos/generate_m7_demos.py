"""Generate verified real-footage M7 demonstration artifacts & runtime benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import time
import cv2
import numpy as np

from m7_standalone.core.types import CountingLineConfig, M7AnalysisConfig, RegionConfig
from m7_standalone.detection.comparator import compare_original_vs_enhanced
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.inference.manager import get_inference_manager
from m7_standalone.motion.analyzer import MotionAndFlowAnalyzer
from m7_standalone.segmentation.segmenter import M7InstanceSegmenter
from m7_standalone.video.io import decode_single_frame
from m7_standalone.video.processor import M7VideoRunner, render_annotated_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "reports" / "m7_demo_outputs"
LOREX_MP4 = REPO_ROOT / "vendor_samples" / "consolidated_by_format" / "MP4" / "T1P1-Lorex-D862A8_ch1_main_20210814190730_20210814190754.mp4"


def run_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mgr = get_inference_manager()
    det = M7ObjectDetector(mgr)
    runner = M7VideoRunner()

    # 1. Runtime Benchmarks across resolutions & engines
    bench_rows = []
    for (w, h) in [(640, 480), (1280, 720), (1920, 1080)]:
        synth = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        for model_id, runtime in [
            ("yolox_nano", "onnxruntime"),
            ("yolox_nano", "openvino"),
            ("yolox_s", "onnxruntime"),
            ("yolox_s", "openvino"),
            ("ssdlite320_mobilenet_v3", "pytorch"),
            ("rtmdet_ins_tiny", "onnxruntime"),
        ]:
            cfg = M7AnalysisConfig(
                model_id=model_id,
                runtime=runtime,
                device="cpu",
                enable_segmentation=(model_id == "rtmdet_ins_tiny"),
                input_size=416 if model_id == "yolox_nano" else 640,
                target_group="all",
            )
            det.detect_frame(synth, cfg)  # warmup
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                det.detect_frame(synth, cfg)
                times.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(times))
            bench_rows.append(
                {
                    "resolution": f"{w}x{h}",
                    "model_id": model_id,
                    "runtime": runtime,
                    "median_ms": round(med_ms, 2),
                    "mean_ms": round(float(np.mean(times)), 2),
                    "fps": round(1000.0 / max(0.01, med_ms), 2),
                }
            )
    (OUT_DIR / "m7_benchmarks.json").write_text(
        json.dumps({"hardware": mgr.detect_hardware(), "benchmarks": bench_rows}, indent=2),
        encoding="utf-8",
    )

    if LOREX_MP4.is_file():
        f120, pts120, _ = decode_single_frame(LOREX_MP4, 120)
        f122, pts122, _ = decode_single_frame(LOREX_MP4, 122)
        cv2.imwrite(str(OUT_DIR / "lorex_frame120_raw.png"), f120)

        # Detection + Tiling overlay
        cfg_det = M7AnalysisConfig(model_id="yolox_s", runtime="onnxruntime", conf_threshold=0.28, target_group="vehicles_and_people")
        dets_std, tel_std = det.detect_frame(f120, cfg_det, frame_index=120, pts_us=pts120)
        cv2.imwrite(str(OUT_DIR / "lorex_frame120_det_overlay.png"), render_annotated_frame(f120, dets_std, [], [], cfg_det, frame_index=120, examined=True))

        cfg_tile = cfg_det.model_copy(update={"enable_tiling": True, "tile_size": 640, "tile_overlap": 128})
        dets_tile, tel_tile = det.detect_frame(f120, cfg_tile, frame_index=120, pts_us=pts120)
        cv2.imwrite(str(OUT_DIR / "lorex_frame120_tiled_overlay.png"), render_annotated_frame(f120, dets_tile, [], [], cfg_tile, frame_index=120, examined=True))

        # Instance Segmentation overlay
        cfg_seg = M7AnalysisConfig(model_id="rtmdet_ins_tiny", runtime="onnxruntime", enable_segmentation=True, conf_threshold=0.35, target_group="vehicles_and_people")
        seg_dets, seg_tel = M7InstanceSegmenter(det).segment_frame(f120, cfg_seg, frame_index=120, pts_us=pts120)
        seg_img = M7InstanceSegmenter.render_masks_overlay(f120, seg_dets, alpha=0.40)
        cv2.imwrite(str(OUT_DIR / "lorex_frame120_seg_overlay.png"), render_annotated_frame(seg_img, seg_dets, [], [], cfg_seg, frame_index=120, examined=True))

        # Motion + Dense Flow overlay
        mf = MotionAndFlowAnalyzer(motion_method="frame_diff", flow_method="farneback", min_area=120)
        mf.process_frame(f120, 120, pts120)
        mf_res = mf.process_frame(f122, 122, pts122)
        cv2.imwrite(
            str(OUT_DIR / "lorex_motion_flow_overlay.png"),
            render_annotated_frame(f122, [], [], mf_res["motion_regions"], cfg_det, frame_index=122, examined=True),
        )

        # Original vs Simulated Enhanced Comparison Guard
        darkened = np.clip(f120.astype(np.float32) * 0.08, 0, 255).astype(np.uint8)
        cmp_res = compare_original_vs_enhanced(darkened, f120, cfg_det, detector=det, frame_index=120, enhanced_is_lead=True)
        (OUT_DIR / "lorex_enhancement_comparison.json").write_text(json.dumps(cmp_res, indent=2), encoding="utf-8")

        # Full Video Tracking + H.264/H.265 Export (frames 110..139)
        cfg_vid = M7AnalysisConfig(
            model_id="yolox_s",
            runtime="onnxruntime",
            conf_threshold=0.28,
            tracker_type="bytetrack",
            motion_method="mog2",
            flow_method="lucas_kanade",
            regions=[RegionConfig(region_id="r_road", name="StreetLane", shape="polygon", zone_type="analytics", points=[[200, 350], [1750, 350], [1750, 950], [200, 950]])],
            counting_lines=[CountingLineConfig(line_id="ln_mid", name="Crosswalk", p1=(950, 350), p2=(950, 950))],
        )
        job_dir = OUT_DIR / "lorex_video_run"
        vid_res = runner.process_video(
            job_id="demo_lorex_110_139",
            source_path=LOREX_MP4,
            output_dir=job_dir,
            cfg=cfg_vid,
            start_frame=110,
            end_frame=139,
            export_formats=["h264_mp4", "h265_mp4"],
        )
        (OUT_DIR / "lorex_demo_summary.json").write_text(
            json.dumps(
                {
                    "std_detections": len(dets_std),
                    "tiled_detections": len(dets_tile),
                    "seg_detections": len(seg_dets),
                    "motion_regions": len(mf_res["motion_regions"]),
                    "flow_vectors": len(mf_res["flow_vectors"]),
                    "comparison_enhancement_only": cmp_res["enhancement_only_count"],
                    "video_summary": vid_res["summary"],
                    "video_stage_timings_ms": vid_res["stage_timings_ms"],
                    "video_artifacts": vid_res["artifacts"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    run_all()
