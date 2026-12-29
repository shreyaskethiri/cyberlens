"""Standalone CLI Entrypoint for M9 Facial Region Enhancement & Restoration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.inference.manager import get_inference_manager
from m9_standalone.models import verify_all_models
from m9_standalone.pipeline.job_manager import load_presets
from m9_standalone.video.io import probe_video
from m9_standalone.video.processor import process_video_face_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="m9-cli", description="PS-09 M9 Standalone Facial Enhancement CLI (No Facial Recognition)")
    sub = p.add_subparsers(dest="command", required=True)

    vm = sub.add_parser("verify-models", help="Verify all M9 ONNX/PyTorch weights & write manifest.json")
    vm.add_argument("--no-hash", action="store_true", help="Skip full SHA-256 check")
    vm.add_argument("--write-manifest", action="store_true", help="Write models/manifest.json")

    sub.add_parser("runtime-status", help="Inspect available CPU/ONNX/OpenVINO/PyTorch runtimes")
    sub.add_parser("list-presets", help="List built-in M9 forensic facial enhancement presets")

    pr = sub.add_parser("probe", help="Probe H.264/H.265 video metadata")
    pr.add_argument("--input", required=True)

    runp = sub.add_parser("process-video", help="Run standalone M9 facial pipeline on a video file")
    runp.add_argument("--input", required=True)
    runp.add_argument("--output-dir", required=True)
    runp.add_argument("--preset", default=None, help="Preset ID from configs/presets.json")
    runp.add_argument("--mode", default=None, choices=["conservative", "general_neural", "ai_lead", "generative_lead", "compare_all"])
    runp.add_argument("--detector", default="yunet_2023mar", choices=["yunet_2023mar", "scrfd_500m_bn", "manual_only"])
    runp.add_argument("--gfpgan", action="store_true")
    runp.add_argument("--codeformer", action="store_true")
    runp.add_argument("--multiframe", action="store_true")
    runp.add_argument("--stride", type=int, default=1)
    runp.add_argument("--start-frame", type=int, default=0)
    runp.add_argument("--end-frame", type=int, default=None)
    runp.add_argument("--export-format", action="append", dest="export_formats", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "verify-models":
        rep = verify_all_models(check_hash=not args.no_hash, write_manifest=args.write_manifest)
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_verified"] else 2

    if args.command == "runtime-status":
        print(json.dumps(get_inference_manager().status(), indent=2))
        return 0

    if args.command == "list-presets":
        print(json.dumps(load_presets(), indent=2))
        return 0

    if args.command == "probe":
        print(json.dumps(probe_video(Path(args.input)).to_dict(), indent=2))
        return 0

    if args.command == "process-video":
        cfg_kwargs = {
            "sample_stride": args.stride,
            "start_frame": args.start_frame,
            "end_frame": args.end_frame,
        }
        if args.mode is not None:
            cfg_kwargs["restoration_mode"] = args.mode
        if args.detector != "yunet_2023mar":
            cfg_kwargs["detector_id"] = args.detector
        if args.gfpgan:
            cfg_kwargs["enable_gfpgan"] = True
        if args.codeformer:
            cfg_kwargs["enable_codeformer"] = True
        if args.multiframe:
            cfg_kwargs["enable_multiframe_fusion"] = True

        if args.preset:
            presets = {p["preset_id"]: p for p in load_presets()}
            if args.preset not in presets:
                print(f"Unknown preset: {args.preset}", file=sys.stderr)
                return 2
            preset_item = presets[args.preset]
            preset_cfg = dict(preset_item.get("config", {})) if isinstance(preset_item.get("config"), dict) else {
                k: v for k, v in preset_item.items() if k not in ("preset_id", "name", "description")
            }
            for k, v in cfg_kwargs.items():
                if v is not None:
                    preset_cfg[k] = v
            cfg = M9AnalysisConfig(**preset_cfg)
        else:
            cfg_kwargs.setdefault("restoration_mode", "conservative")
            cfg_kwargs.setdefault("detector_id", args.detector)
            cfg = M9AnalysisConfig(**cfg_kwargs)

        res = process_video_face_pipeline(
            job_id=f"cli_{uuid.uuid4().hex[:8]}",
            input_path=Path(args.input),
            output_dir=Path(args.output_dir),
            config=cfg,
            export_formats=args.export_formats or ["h264_mp4"],
        )
        summary = {
            "job_id": res["job_id"],
            "tracks": len(res["observations"]),
            "artifacts": len(res["artifacts"]),
            "source_unmodified": res["manifest"]["source_evidence"]["source_unmodified"],
            "biometric_identity_enabled": res["manifest"]["biometric_identity_enabled"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
