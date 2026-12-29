"""Command-Line Interface for M7 Standalone Object Detection & Tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np

from m7_standalone.core.types import M7AnalysisConfig
from m7_standalone.detection.comparator import compare_original_vs_enhanced
from m7_standalone.detection.detector import M7ObjectDetector
from m7_standalone.inference.manager import get_inference_manager
from m7_standalone.models.verifier import verify_all_models, write_manifest_json
from m7_standalone.video.processor import M7VideoRunner, render_annotated_frame


def main() -> int:
    parser = argparse.ArgumentParser(description="M7 Standalone Object Detection & Tracking CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-models", help="Verify SHA-256 checksums for all staged M7 models")

    p_img = sub.add_parser("detect-image", help="Run detection/segmentation on a single image")
    p_img.add_argument("--image", required=True)
    p_img.add_argument("--model", default="yolox_s")
    p_img.add_argument("--runtime", default="onnxruntime", choices=["pytorch", "onnxruntime", "openvino"])
    p_img.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    p_img.add_argument("--conf", type=float, default=0.30)
    p_img.add_argument("--seg", action="store_true")
    p_img.add_argument("--tiled", action="store_true")
    p_img.add_argument("--out-image", default="")
    p_img.add_argument("--out-json", default="")

    p_vid = sub.add_parser("analyze-video", help="Run full detection, tracking, motion & exports on a video")
    p_vid.add_argument("--video", required=True)
    p_vid.add_argument("--out-dir", required=True)
    p_vid.add_argument("--model", default="yolox_s")
    p_vid.add_argument("--runtime", default="onnxruntime", choices=["pytorch", "onnxruntime", "openvino"])
    p_vid.add_argument("--tracker", default="bytetrack", choices=["none", "bytetrack", "botsort"])
    p_vid.add_argument("--motion", default="none", choices=["none", "frame_diff", "mog2", "knn"])
    p_vid.add_argument("--flow", default="lucas_kanade", choices=["none", "lucas_kanade", "farneback"])
    p_vid.add_argument("--seg", action="store_true")
    p_vid.add_argument("--tiled", action="store_true")
    p_vid.add_argument("--start-frame", type=int, default=0)
    p_vid.add_argument("--end-frame", type=int, default=None)
    p_vid.add_argument("--stride", type=int, default=1)
    p_vid.add_argument("--export", default="h264_mp4", help="Comma-separated formats: h264_mp4,h265_mp4,ffv1_mkv")

    p_cmp = sub.add_parser("compare-frames", help="Compare detections on original vs enhanced frame")
    p_cmp.add_argument("--original", required=True)
    p_cmp.add_argument("--enhanced", required=True)
    p_cmp.add_argument("--model", default="yolox_s")
    p_cmp.add_argument("--runtime", default="onnxruntime")
    p_cmp.add_argument("--enhanced-is-lead", action="store_true")
    p_cmp.add_argument("--out-json", default="")

    p_bm = sub.add_parser("benchmark", help="Benchmark M7 runtimes across CPU/GPU & resolutions")
    p_bm.add_argument("--repeats", type=int, default=10)

    args = parser.parse_args()

    if args.cmd == "verify-models":
        from m7_standalone.models.registry import MANIFEST_PATH
        res = verify_all_models()
        write_manifest_json()
        print(json.dumps({"manifest_path": str(MANIFEST_PATH), "models": res}, indent=2))
        return 0 if all(r["verified"] for r in res.values()) else 2

    if args.cmd == "detect-image":
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(args.image)
        cfg = M7AnalysisConfig(
            model_id=args.model,
            runtime=args.runtime,
            device=args.device,
            conf_threshold=args.conf,
            enable_segmentation=args.seg,
            enable_tiling=args.tiled,
            target_group="all",
        )
        det = M7ObjectDetector()
        dets, tel = det.detect_frame(img, cfg)
        payload = {"telemetry": tel, "detections": [d.model_dump() for d in dets]}
        if args.out_image:
            ann = render_annotated_frame(img, dets, [], [], cfg, frame_index=0, examined=True)
            Path(args.out_image).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.out_image, ann)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "analyze-video":
        cfg = M7AnalysisConfig(
            model_id=args.model,
            runtime=args.runtime,
            enable_segmentation=args.seg,
            enable_tiling=args.tiled,
            tracker_type=args.tracker,
            motion_method=args.motion,
            flow_method=args.flow,
            sample_stride=args.stride,
        )
        runner = M7VideoRunner()
        formats = [x.strip() for x in args.export.split(",") if x.strip()]
        res = runner.process_video(
            job_id=f"cli_{int(time.time())}",
            source_path=args.video,
            output_dir=args.out_dir,
            cfg=cfg,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            export_formats=formats,
        )
        print(json.dumps({"summary": res["summary"], "manifest_path": res["manifest_path"]}, indent=2))
        return 0

    if args.cmd == "compare-frames":
        o = cv2.imread(args.original, cv2.IMREAD_COLOR)
        e = cv2.imread(args.enhanced, cv2.IMREAD_COLOR)
        if o is None or e is None:
            raise FileNotFoundError("Could not load original or enhanced image")
        cfg = M7AnalysisConfig(model_id=args.model, runtime=args.runtime, target_group="all")
        res = compare_original_vs_enhanced(o, e, cfg, enhanced_is_lead=args.enhanced_is_lead)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ["original_count", "enhanced_count", "confirmed_count", "enhancement_only_count", "original_only_count"]}, indent=2))
        return 0

    if args.cmd == "benchmark":
        mgr = get_inference_manager()
        det = M7ObjectDetector(mgr)
        rows = []
        for (w, h) in [(640, 480), (1280, 720), (1920, 1080)]:
            frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            for model_id, runtime in [("yolox_nano", "onnxruntime"), ("yolox_nano", "openvino"), ("yolox_s", "onnxruntime"), ("yolox_s", "openvino"), ("ssdlite320_mobilenet_v3", "pytorch")]:
                cfg = M7AnalysisConfig(model_id=model_id, runtime=runtime, device="cpu", target_group="all")
                det.detect_frame(frame, cfg)  # warmup
                times = []
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    det.detect_frame(frame, cfg)
                    times.append((time.perf_counter() - t0) * 1000.0)
                rows.append(
                    {
                        "resolution": f"{w}x{h}",
                        "model_id": model_id,
                        "runtime": runtime,
                        "median_ms": round(float(np.median(times)), 2),
                        "mean_ms": round(float(np.mean(times)), 2),
                        "fps": round(1000.0 / float(np.median(times)), 2),
                    }
                )
        print(json.dumps({"benchmarks": rows, "devices": mgr.detect_hardware()}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
