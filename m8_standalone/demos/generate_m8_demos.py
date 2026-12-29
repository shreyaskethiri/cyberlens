"""Generate M8 ALPR Real/Sample Demonstration Videos, All 12 Outputs & Hardware Benchmarks."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import time
import av
import cv2
import numpy as np

from m8_standalone.core.types import M8AnalysisConfig
from m8_standalone.detection.detector import M8PlateDetector
from m8_standalone.inference.manager import get_inference_manager
from m8_standalone.recognition.ocr_engines import M8OcrEngineSuite
from m8_standalone.video.io import decode_single_frame
from m8_standalone.video.processor import M8AlprVideoRunner, analyze_frame_alpr, evaluate_plate_candidates

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "reports" / "m8_demo_outputs"
DARK_DEMO = REPO_ROOT / "reports" / "m5_demo_outputs" / "demo_dark_source.mp4"


def _encode_clip(frames: list[np.ndarray], out_path: Path, codec: str = "libx264", fps: int = 15) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(out_path), mode="w", format="mp4") as cont:
        st = cont.add_stream(codec, rate=Fraction(fps, 1))
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        st.time_base = Fraction(1, fps * 1000)
        for fi, img in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            vf.pts = fi * 1000
            vf.time_base = Fraction(1, fps * 1000)
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return out_path


def run_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mgr = get_inference_manager()
    det = M8PlateDetector(mgr)
    suite = M8OcrEngineSuite(mgr)
    runner = M8AlprVideoRunner(det, suite)

    # 1. Generate realistic sample test videos (`demo_indian_plates_h264.mp4` + `demo_skewed_double_line_h264.mp4`)
    std_frames = []
    for fi in range(15):
        img = np.full((360, 640, 3), 105, dtype=np.uint8)
        dx = fi * 3
        cv2.rectangle(img, (130 + dx, 70), (500 + dx, 295), (42, 46, 54), -1)
        cv2.rectangle(img, (215 + dx, 195), (420 + dx, 250), (242, 242, 242), -1)
        cv2.rectangle(img, (215 + dx, 195), (420 + dx, 250), (25, 25, 25), 2)
        cv2.putText(img, "22BH4567CD", (224 + dx, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (20, 20, 20), 2, cv2.LINE_AA)
        std_frames.append(img)
    clip_bh = _encode_clip(std_frames, OUT_DIR / "demo_indian_plates_h264.mp4")

    dl_frames = []
    for fi in range(10):
        img = np.full((360, 640, 3), 115, dtype=np.uint8)
        cv2.rectangle(img, (180, 60), (460, 310), (50, 58, 66), -1)
        plate = np.full((104, 156, 3), 240, dtype=np.uint8)
        cv2.putText(plate, "MH12", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
        cv2.putText(plate, "DE1433", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
        M = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [155, 0], [155, 103], [0, 103]]),
            np.float32([[12, 8], [152, 0], [144, 98], [4, 103]]),
        )
        warped_p = cv2.warpPerspective(plate, M, (160, 110), borderValue=(50, 58, 66))
        img[165:275, 240:400] = warped_p
        dl_frames.append(img)
    clip_dl = _encode_clip(dl_frames, OUT_DIR / "demo_skewed_double_line_h264.mp4")

    # 2. Benchmarks across detectors & OCR engines
    bm_rows = []
    img_hd = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    crop = np.full((64, 256, 3), 240, dtype=np.uint8)
    cv2.putText(crop, "KA09AB1234", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 3)
    for did, rt in [("yolov9_t384_plate", "onnxruntime"), ("yolov9_t384_plate", "openvino"), ("plate_rtdetr", "onnxruntime")]:
        cfg = M8AnalysisConfig(detector_id=did, detector_runtime=rt, use_m7_vehicle_proposals=False)
        det.detect_plates_in_frame(img_hd, cfg)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            det.detect_plates_in_frame(img_hd, cfg)
            ts.append((time.perf_counter() - t0) * 1000.0)
        bm_rows.append({"stage": "detector", "model": did, "runtime": rt, "median_ms": round(float(np.median(ts)), 2)})

    for eid, rt in [("ppocr_v4_rec", "onnxruntime"), ("ppocr_v4_rec", "openvino"), ("parseq_tiny", "pytorch"), ("parseq_base", "pytorch"), ("tesseract_classic", "cpu")]:
        suite.run_single_engine(crop, eid, runtime=rt)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            suite.run_single_engine(crop, eid, runtime=rt)
            ts.append((time.perf_counter() - t0) * 1000.0)
        bm_rows.append({"stage": "ocr", "model": eid, "runtime": rt, "median_ms": round(float(np.median(ts)), 2)})

    (OUT_DIR / "m8_benchmarks.json").write_text(json.dumps({"hardware": mgr.detect_hardware(), "benchmarks": bm_rows}, indent=2), encoding="utf-8")

    # 3. Full video burst runs producing H.264/H.265 outputs, crops, CSV/JSON/manifests
    res_bh = runner.process_video(
        job_id="demo_bh_burst",
        source_path=clip_bh,
        output_dir=OUT_DIR / "demo_bh_run",
        cfg=M8AnalysisConfig(ocr_engine="ppocr_v4_rec", use_dual_ocr=True, restoration_mode="compare_all", enable_multiframe_fusion=True),
        start_frame=0,
        end_frame=9,
        export_formats=["h264_mp4", "h265_mp4"],
    )
    res_dl = runner.process_video(
        job_id="demo_dl_skewed",
        source_path=clip_dl,
        output_dir=OUT_DIR / "demo_double_line_run",
        cfg=M8AnalysisConfig(ocr_engine="parseq_base", use_dual_ocr=True, force_layout="double_line", rectification_interpolation="lanczos4", enable_multiframe_fusion=True),
        start_frame=0,
        end_frame=5,
        export_formats=["h264_mp4"],
    )

    dark_summary = None
    if DARK_DEMO.is_file():
        res_dark = runner.process_video(
            job_id="demo_dark_vehicle",
            source_path=DARK_DEMO,
            output_dir=OUT_DIR / "demo_dark_run",
            cfg=M8AnalysisConfig(detector_id="yolov9_t384_plate", detector_conf=0.15, ocr_engine="parseq_base", restoration_mode="compare_all", enable_multiframe_fusion=True),
            start_frame=0,
            end_frame=6,
            export_formats=["h264_mp4"],
        )
        dark_summary = {
            "tracks": len(res_dark["observations"]),
            "top_read": res_dark["observations"][0]["candidates"][0]["text"] if res_dark["observations"] and res_dark["observations"][0]["candidates"] else None,
            "status": res_dark["observations"][0]["status"] if res_dark["observations"] else "NO_PLATE",
        }

    (OUT_DIR / "m8_demo_summary.json").write_text(
        json.dumps(
            {
                "bh_burst_tracks": len(res_bh["observations"]),
                "bh_top_read": res_bh["observations"][0]["candidates"][0]["text"] if res_bh["observations"] and res_bh["observations"][0]["candidates"] else None,
                "bh_route_reads": res_bh["observations"][0]["route_comparison"] if res_bh["observations"] else {},
                "dl_top_read": res_dl["observations"][0]["candidates"][0]["text"] if res_dl["observations"] and res_dl["observations"][0]["candidates"] else None,
                "dark_demo": dark_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    run_all()
