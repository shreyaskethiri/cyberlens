"""CLI for M8 Standalone ALPR Module."""

from __future__ import annotations

import argparse
import json
import time
import cv2
import numpy as np

from m8_standalone.core.types import M8AnalysisConfig
from m8_standalone.inference.manager import get_inference_manager
from m8_standalone.models.registry import MANIFEST_PATH
from m8_standalone.models.verifier import check_supporting_assets, verify_all_models, write_manifest_json
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
from m8_standalone.video.processor import M8AlprVideoRunner, analyze_frame_alpr


def main() -> int:
    parser = argparse.ArgumentParser(description="M8 Standalone ALPR CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-models", help="Verify M8 model SHA-256 checksums & assets")

    p_f = sub.add_parser("recognize-image", help="Detect & recognize plates in an image")
    p_f.add_argument("--image", required=True)
    p_f.add_argument("--detector", default="yolov9_t384_plate")
    p_f.add_argument("--ocr", default="ppocr_v4_rec")
    p_f.add_argument("--runtime", default="onnxruntime")
    p_f.add_argument("--dual", action="store_true")

    p_v = sub.add_parser("analyze-video", help="Run full ALPR video pipeline")
    p_v.add_argument("--video", required=True)
    p_v.add_argument("--out-dir", required=True)
    p_v.add_argument("--start-frame", type=int, default=0)
    p_v.add_argument("--end-frame", type=int, default=None)

    p_bm = sub.add_parser("benchmark", help="Benchmark M8 plate detectors & OCR engines")
    p_bm.add_argument("--repeats", type=int, default=5)

    args = parser.parse_args()

    if args.cmd == "verify-models":
        res = verify_all_models()
        write_manifest_json()
        print(json.dumps({"manifest_path": str(MANIFEST_PATH), "assets": check_supporting_assets(), "models": res}, indent=2))
        return 0 if all(r["verified"] for r in res.values()) else 2

    if args.cmd == "recognize-image":
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(args.image)
        cfg = M8AnalysisConfig(detector_id=args.detector, detector_runtime=args.runtime, ocr_engine=args.ocr, use_dual_ocr=args.dual)
        out = analyze_frame_alpr(img, cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "analyze-video":
        cfg = M8AnalysisConfig()
        res = M8AlprVideoRunner().process_video(
            job_id=f"m8_cli_{int(time.time())}",
            source_path=args.video,
            output_dir=args.out_dir,
            cfg=cfg,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
        )
        print(json.dumps({"summary": res["summary"], "manifest_path": res["manifest_path"]}, indent=2))
        return 0

    if args.cmd == "benchmark":
        mgr = get_inference_manager()
        suite = M8OcrEngineSuite(mgr)
        from m8_standalone.detection.detector import M8PlateDetector
        det = M8PlateDetector(mgr)
        img_hd = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        crop = np.full((64, 256, 3), 240, dtype=np.uint8)
        cv2.putText(crop, "KA09AB1234", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 3)
        rows = []
        for did, rt in [("yolov9_t384_plate", "onnxruntime"), ("yolov9_t384_plate", "openvino"), ("plate_rtdetr", "onnxruntime")]:
            cfg = M8AnalysisConfig(detector_id=did, detector_runtime=rt, use_m7_vehicle_proposals=False)
            det.detect_plates_in_frame(img_hd, cfg)
            ts = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                det.detect_plates_in_frame(img_hd, cfg)
                ts.append((time.perf_counter() - t0) * 1000.0)
            rows.append({"stage": "detector", "model": did, "runtime": rt, "median_ms": round(float(np.median(ts)), 2)})
        for eid, rt in [("ppocr_v4_rec", "onnxruntime"), ("ppocr_v4_rec", "openvino"), ("parseq_tiny", "pytorch"), ("parseq_base", "pytorch")]:
            suite.run_single_engine(crop, eid, runtime=rt)
            ts = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                suite.run_single_engine(crop, eid, runtime=rt)
                ts.append((time.perf_counter() - t0) * 1000.0)
            rows.append({"stage": "ocr", "model": eid, "runtime": rt, "median_ms": round(float(np.median(ts)), 2)})
        print(json.dumps({"hardware": mgr.detect_hardware(), "benchmarks": rows}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
