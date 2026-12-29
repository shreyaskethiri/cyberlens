"""Generate real CPU/OpenVINO/ORT 720p benchmarks & visual before/after forensic demos."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT_INIT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT_INIT not in sys.path:
    sys.path.insert(0, REPO_ROOT_INIT)

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")

import cv2
import numpy as np
import psutil

import m5_standalone.inference.runners  # noqa: F401
from m5_standalone.core.types import FrameFormatInfo, OperationStepSpec, PipelineRecipe
from m5_standalone.inference.manager import get_inference_manager
from m5_standalone.metrics.quality import compare_before_after
from m5_standalone.pipeline.engine import PhotometricPipelineEngine
from m5_standalone.video.io import StreamingVideoWriter
from m5_standalone.video.processor import VideoEnhancementRunner


REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "reports" / "m5_demo_outputs"


def _make_side_by_side_png(raw: np.ndarray, enh: np.ndarray, label_left: str, label_right: str, out_path: Path) -> None:
    comp = np.concatenate([raw, enh], axis=1)
    cv2.putText(comp, label_left, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
    cv2.putText(comp, label_right, (raw.shape[1] + 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (34, 211, 238), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), comp)


def run_demos_and_benchmarks() -> dict:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    mgr = get_inference_manager()
    engine = PhotometricPipelineEngine()
    runner = VideoEnhancementRunner()
    fmt8 = FrameFormatInfo(bit_depth=8, color_space="BGR")

    rng = np.random.default_rng(2026)

    # Scene A: Very Dark Night Parking Lot
    dark = np.full((360, 640, 3), 12, dtype=np.uint8)
    dark[180:, :] = 18
    cv2.rectangle(dark, (170, 130), (470, 270), (26, 28, 32), -1)
    cv2.rectangle(dark, (255, 215), (385, 248), (38, 38, 38), -1)
    cv2.putText(dark, "KA-09-Z-4812", (264, 239), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (52, 54, 58), 2, cv2.LINE_AA)
    dark_noisy = np.clip(dark.astype(np.int32) + rng.normal(0, 6, dark.shape).astype(np.int32), 0, 255).astype(np.uint8)

    r_dark_ev = PipelineRecipe(
        recipe_id="demo_dark_ev",
        name="Demo Dark Evidentiary",
        steps=[
            OperationStepSpec(step_id="s1", operation="gamma", enabled=True, params={"gamma": 1.85, "preserve_luminance_ratios": True}),
            OperationStepSpec(step_id="s2", operation="shadow_enhancement", enabled=True, params={"strength": 0.45}),
            OperationStepSpec(step_id="s3", operation="clahe", enabled=True, params={"clip_limit": 1.8, "tile_grid": 8}),
        ],
    )
    res_dark_ev = engine.execute_frame(dark_noisy, r_dark_ev, fmt=fmt8)
    _make_side_by_side_png(dark_noisy, res_dark_ev.frame, "RAW DARK", "EVIDENTIARY (Gamma+CLAHE)", DEMO_DIR / "demo_1_dark_evidentiary.png")

    r_dark_ai = PipelineRecipe(
        recipe_id="demo_dark_ai",
        name="Demo Dark Zero-DCE++",
        steps=[OperationStepSpec(step_id="s1", operation="ai_lowlight_zerodce", enabled=True, params={"strength": 0.9, "runtime": "openvino", "device": "cpu"})],
        watermark_lead_outputs=True,
    )
    res_dark_ai = engine.execute_frame(dark_noisy, r_dark_ai, fmt=fmt8)
    _make_side_by_side_png(dark_noisy, res_dark_ai.frame, "RAW DARK", "LEAD AI (Zero-DCE++ OpenVINO)", DEMO_DIR / "demo_2_dark_zerodce_lead.png")

    # Scene B: Retinexformer LOL-v2 Low-Light
    r_rf = PipelineRecipe(
        recipe_id="demo_rf",
        name="Demo Retinexformer",
        steps=[OperationStepSpec(step_id="s1", operation="ai_lowlight_retinexformer", enabled=True, params={"strength": 0.95, "runtime": "onnxruntime", "device": "cpu", "tile_size": 256})],
    )
    res_rf = engine.execute_frame(dark_noisy, r_rf, fmt=fmt8)
    _make_side_by_side_png(dark_noisy, res_rf.frame, "RAW DARK", "LEAD AI (Retinexformer ORT)", DEMO_DIR / "demo_3_retinexformer_lead.png")

    # Scene C: 5-frame Noisy Video -> FastDVDnet
    noisy_frames = [
        np.clip(
            cv2.putText(
                np.full((360, 640, 3), 95, dtype=np.uint8),
                "SENSOR NOISE BENCHMARK 19:42",
                (70, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (205, 205, 205),
                2,
            ).astype(np.int32)
            + rng.normal(0, 22, (360, 640, 3)).astype(np.int32),
            0,
            255,
        ).astype(np.uint8)
        for _ in range(5)
    ]
    r_fdvd = PipelineRecipe(
        recipe_id="demo_fdvd",
        name="Demo FastDVDnet",
        steps=[OperationStepSpec(step_id="s1", operation="ai_denoise_fastdvdnet", enabled=True, params={"strength": 1.0, "noise_sigma": 22.0, "runtime": "onnxruntime", "device": "cpu", "tile_size": 320})],
    )
    res_fdvd = engine.execute_frame(noisy_frames[2], r_fdvd, fmt=fmt8, temporal_window=noisy_frames, temporal_center_index=2)
    _make_side_by_side_png(noisy_frames[2], res_fdvd.frame, "RAW NOISY (sigma=22)", "LEAD AI (FastDVDnet 5f)", DEMO_DIR / "demo_4_fastdvdnet_lead.png")

    # Scene D: Atmospheric Haze -> DCP & AOD-Net
    clean_haze_bg = np.full((360, 640, 3), 45, dtype=np.uint8)
    cv2.rectangle(clean_haze_bg, (100, 90), (540, 290), (35, 95, 165), -1)
    cv2.putText(clean_haze_bg, "GATE-04 HAZE", (175, 205), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (220, 220, 40), 3)
    hazy = np.clip(clean_haze_bg.astype(np.float32) * 0.42 + 215.0 * 0.58, 0, 255).astype(np.uint8)
    res_dcp = engine.execute_frame(hazy, PipelineRecipe(recipe_id="dcp", name="DCP", steps=[OperationStepSpec(step_id="s1", operation="dark_channel_prior", enabled=True, params={"omega": 0.85, "t0": 0.15})]), fmt=fmt8)
    res_aod = engine.execute_frame(hazy, PipelineRecipe(recipe_id="aod", name="AOD", steps=[OperationStepSpec(step_id="s1", operation="ai_dehaze_aodnet", enabled=True, params={"runtime": "openvino", "device": "cpu"})]), fmt=fmt8)
    _make_side_by_side_png(hazy, res_dcp.frame, "HAZY INPUT", "EVIDENTIARY (Dark Channel Prior)", DEMO_DIR / "demo_5_haze_dcp.png")
    _make_side_by_side_png(hazy, res_aod.frame, "HAZY INPUT", "LEAD AI (AOD-Net OpenVINO)", DEMO_DIR / "demo_6_haze_aodnet.png")

    # Scene E: Rain Streaks -> Restormer Deraining
    rainy = clean_haze_bg.copy()
    for rx in range(20, 620, 18):
        cv2.line(rainy, (rx, (rx * 7) % 120), (rx - 14, ((rx * 7) % 120) + 65), (235, 240, 245), 2)
    res_rain = engine.execute_frame(rainy, PipelineRecipe(recipe_id="rain", name="Derain", steps=[OperationStepSpec(step_id="s1", operation="ai_derain_restormer", enabled=True, params={"runtime": "onnxruntime", "device": "cpu", "tile_size": 256})]), fmt=fmt8)
    _make_side_by_side_png(rainy, res_rain.frame, "RAIN STREAKS", "LEAD AI (Restormer Derain)", DEMO_DIR / "demo_7_restormer_derain.png")

    # Scene F: IR Monochrome Bloom
    ir_y = np.full((360, 640), 52, dtype=np.uint8)
    cv2.circle(ir_y, (320, 180), 55, 252, -1)
    cv2.putText(ir_y, "IR-CAM-02 PLATE 778", (140, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 105, 2)
    ir_bgr = np.stack([ir_y, ir_y, ir_y], axis=-1)
    res_ir = engine.execute_frame(
        ir_bgr,
        PipelineRecipe(
            recipe_id="ir_safe",
            name="IR Safe",
            steps=[
                OperationStepSpec(step_id="s1", operation="gray_world", enabled=True, params={"strength": 1.0}),
                OperationStepSpec(step_id="s2", operation="exposure_select_fuse", enabled=True, params={"dark_gamma": 1.4, "bright_gamma": 0.72, "blend_weight": 0.55}),
                OperationStepSpec(step_id="s3", operation="clahe", enabled=True, params={"clip_limit": 1.7, "tile_grid": 8}),
            ],
        ),
        fmt=fmt8,
    )
    _make_side_by_side_png(ir_bgr, res_ir.frame, "RAW IR BLOOM", "IR SAFE (Color Refused + Fuse)", DEMO_DIR / "demo_8_ir_bloom_safe.png")

    # Scene G: Sample End-to-End Enhanced MP4 Clip
    dark_src_mp4 = DEMO_DIR / "demo_dark_source.mp4"
    sw = StreamingVideoWriter(dark_src_mp4, format_kind="h264_mp4", width=640, height=360, fps=15.0)
    for fi in range(15):
        fr = np.clip(dark_noisy.astype(np.int32) + rng.normal(0, 5, dark_noisy.shape).astype(np.int32), 0, 255).astype(np.uint8)
        sw.write_frame(fr, pts_us=fi * 66667)
    sw.close()
    job_demo = runner.process_video_job(
        job_id="demo_dark_clip",
        source_path=dark_src_mp4,
        output_dir=DEMO_DIR / "demo_mp4_output",
        recipe=r_dark_ev,
        export_formats=["h264_mp4"],
    )

    # 2. Systematic Performance Benchmarks on 1280x720 HD Frame
    hd720_bgr = np.full((720, 1280, 3), 28, dtype=np.uint8)
    hd720_rgb01 = np.full((720, 1280, 3), 0.14, dtype=np.float32)
    hd_win = [hd720_rgb01] * 5

    benchmarks = {}
    t0 = time.perf_counter()
    engine.execute_frame(hd720_bgr, r_dark_ev, fmt=fmt8)
    benchmarks["classical_gamma_shadow_clahe_720p_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    mgr.unload_all()
    for mid, rt, kw in [
        ("zerodce_pp", "pytorch", {"tile_size": 0}),
        ("zerodce_pp", "onnxruntime", {"tile_size": 0}),
        ("zerodce_pp", "openvino", {"tile_size": 0}),
        ("aodnet_dehaze", "openvino", {"tile_size": 0}),
        ("fastdvdnet", "onnxruntime", {"tile_size": 320, "tile_overlap": 32, "window_rgb_float01": hd_win}),
        ("retinexformer", "onnxruntime", {"tile_size": 384, "tile_overlap": 48}),
    ]:
        mgr.load_model(mid, runtime=rt, device="cpu")
        t_s = time.perf_counter()
        _, tel = mgr.infer_image(mid, hd720_rgb01, runtime=rt, device="cpu", **kw)
        benchmarks[f"{mid}_{rt}_720p_ms"] = round((time.perf_counter() - t_s) * 1000.0, 2)
        benchmarks[f"{mid}_{rt}_720p_rss_mb"] = tel["rss_mb"]
        mgr.unload_all()

    summary = {
        "hardware": mgr.detect_hardware(),
        "demo_dark_ev_deltas": compare_before_after(dark_noisy, res_dark_ev.frame)["deltas"],
        "demo_dark_ai_deltas": compare_before_after(dark_noisy, res_dark_ai.frame)["deltas"],
        "demo_mp4_job_fps": job_demo["fps"],
        "demo_mp4_peak_rss_mb": job_demo["peak_rss_mb"],
        "benchmarks_720p": benchmarks,
        "process_peak_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
    }
    (DEMO_DIR / "benchmark_and_demo_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_demos_and_benchmarks()
