"""Generate seeded Track A OSD/clock/continuity fixtures via OpenCV -> FFmpeg.

All output is synthetic and constrained to tests/fixtures/track_a_ground_truth.
Encoded files are disposable validation outputs; expected.json and source frame
hashes contain the portable ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = (ROOT / "cctv_forensics" / "tests" / "fixtures" / "track_a_ground_truth").resolve()
SPEC_PATH = FIXTURE_ROOT / "spec.json"
IST = timezone(timedelta(hours=5, minutes=30))
UTC_START = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
BASE_SEED = 20261120
MAX_FILE_BYTES = 3 * 1024 * 1024


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _version(executable: str, args: list[str]) -> str:
    result = subprocess.run([executable, *args], capture_output=True, text=True, check=True, timeout=20)
    return result.stdout.splitlines()[0] if result.stdout else result.stderr.splitlines()[0]


def _base_scene(width: int, height: int) -> np.ndarray:
    """Stable synthetic camera view with high-contrast scene geometry."""
    frame = np.full((height, width, 3), (52, 66, 72), dtype=np.uint8)
    cv2.rectangle(frame, (0, height * 2 // 3), (width, height), (72, 80, 76), -1)
    cv2.rectangle(frame, (width // 2, height // 4), (width * 3 // 4, height * 2 // 3), (92, 100, 108), -1)
    cv2.line(frame, (width // 2, height // 4), (width * 5 // 8, height // 9), (180, 180, 180), 3)
    cv2.line(frame, (width * 5 // 8, height // 9), (width * 3 // 4, height // 4), (180, 180, 180), 3)
    for x in range(24, width, 64):
        cv2.line(frame, (x, height * 2 // 3), (x, height - 1), (82, 88, 82), 1)
    return frame


def _overlay(frame: np.ndarray, text: str) -> None:
    x, y = 16, 16
    cv2.putText(frame, text, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def _time_text(index: int, fps: int, offset: float, drift_ppm: float = 0.0, jump_s: float = 0.0,
               date_format: str = "iso", elapsed_seconds: float | None = None) -> str:
    if date_format == "ddmmyyyy":
        elapsed = elapsed_seconds if elapsed_seconds is not None else index / fps
        local = datetime(2026, 6, 5, 15, 35, 12, tzinfo=IST) + timedelta(seconds=elapsed)
        return local.strftime("%d-%m-%Y %H:%M:%S")
    elapsed = elapsed_seconds if elapsed_seconds is not None else index / fps
    true_time = UTC_START + timedelta(seconds=elapsed)
    device_time = true_time + timedelta(seconds=offset + elapsed * drift_ppm / 1_000_000 + jump_s)
    local = device_time.astimezone(IST)
    return local.strftime("%Y-%m-%d %H:%M:%S")


def _pts_for_frames(count: int, scenario: str, source_indices: list[int]) -> list[int]:
    if scenario == "variable_frame_rate":
        return [int(((i // 2) * 120 + (i % 2) * 40) * 1000) for i in range(count)]
    if scenario == "duplicate":
        return [i * 40_000 for i in range(count)]
    return [int(round(source_index * 1_000_000 / 25)) for source_index in source_indices]


def _source_indices(scenario: str, frames: int) -> list[int]:
    if scenario == "gap":
        return [i for i in range(frames) if not 100 <= i <= 124]
    indices = list(range(frames))
    if scenario == "duplicate":
        indices[151] = 150
        indices[152] = 150
    return indices


def _render_frames(scenario: str, width: int, height: int, indices: list[int], seed: int,
                   total_frames: int) -> tuple[list[bytes], list[str], dict]:
    rng = np.random.default_rng(seed)
    base = _base_scene(width, height)
    rendered: list[bytes] = []
    frame_hashes: list[str] = []
    params: dict = {}
    if scenario == "noise":
        params.update(noise_sigma=8)
    elif scenario == "low_light":
        params.update(gamma=2.2, gain=0.25, noise_sigma=6)
    elif scenario == "osd_degraded":
        params.update(post_overlay_noise_sigma=8, post_overlay_gaussian_blur_kernel=5)
    elif scenario == "osd_unreadable":
        params.update(osd_text="unreadable", unreadable_roi_occlusion=True)

    for out_index, source_index in enumerate(indices):
        frame = base.copy()
        if scenario == "noise":
            noise = rng.normal(0, 8, frame.shape).round().astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif scenario == "low_light":
            normalized = frame.astype(np.float32) / 255.0
            frame = np.clip(np.power(normalized, 2.2) * 0.25 * 255.0, 0, 255).astype(np.uint8)
            noise = rng.normal(0, 6, frame.shape).round().astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if scenario == "clock_drift_and_jump":
            jump = 3600.0 if source_index / 25 >= 45 else 0.0
            text = _time_text(source_index, 25, 0, drift_ppm=20000, jump_s=jump)
        elif scenario == "noise":
            text = _time_text(source_index, 25, -45)
        elif scenario == "low_light":
            text = _time_text(source_index, 25, 120)
        elif scenario == "osd_format_ddmmyyyy":
            text = "05-06-2026 15:35:12" if source_index == 0 else _time_text(source_index, 25, 0, date_format="ddmmyyyy")
        elif scenario == "osd_unreadable":
            text = "unreadable"
        else:
            offsets = {"clean_static": 312, "clean_static_1280x720": 312, "osd_degraded": 0, "gap": 0,
                       "duplicate": 0, "corrupt_packet": 0, "variable_frame_rate": 0}
            elapsed = ((out_index // 2) * 0.12 + (out_index % 2) * 0.04) if scenario == "variable_frame_rate" else None
            text = _time_text(source_index, 25, offsets.get(scenario, 0), elapsed_seconds=elapsed)

        # For the unreadable scenario, a deterministic opaque panel covers the ROI.
        if scenario == "osd_unreadable":
            cv2.rectangle(frame, (16, 16), (346, 48), (0, 0, 0), -1)
        else:
            _overlay(frame, text)

        # The approved exception degrades the already-rendered overlay.
        if scenario == "osd_degraded":
            noise = rng.normal(0, 8, frame.shape).round().astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            frame = cv2.GaussianBlur(frame, (5, 5), 0)

        # Repeat exact source pixels for duplicate frames; encode timestamps separately.
        if scenario == "duplicate" and out_index in (151, 152):
            # Keep OSD pixels identical too, reflecting a repeated camera frame.
            previous = rendered[150]
            rendered.append(previous)
            frame_hashes.append(_sha256(previous))
            continue

        raw = np.ascontiguousarray(frame).tobytes()
        rendered.append(raw)
        frame_hashes.append(_sha256(raw))

    if scenario == "osd_format_ddmmyyyy":
        params["ambiguous_date_sample"] = "05-06-2026"
        params["declared_date_format"] = "DD-MM-YYYY"
        params["interpreted_date"] = "2026-06-05"
    return rendered, frame_hashes, params


def _encode(ffmpeg: str, output: Path, frames: list[bytes], width: int, height: int,
            scenario: str, bitrate: str = "1500k") -> tuple[list[str], str | None]:
    args = [ffmpeg, "-hide_banner", "-loglevel", "info", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}", "-r", "25", "-i", "pipe:0"]
    filters = []
    if scenario == "gap":
        filters.append(r"setpts=if(gte(N\,100)\,N+25\,N)")
    elif scenario == "variable_frame_rate":
        filters.extend(["settb=1/1000", r"setpts=floor(N/2)*120+mod(N\,2)*40"])
    if filters:
        args += ["-vf", ",".join(filters)]
    args += ["-an", "-c:v", "libx264", "-preset", "ultrafast", "-b:v", bitrate,
             "-maxrate", bitrate, "-bufsize", "3000k", "-g", "50", "-bf", "2",
             "-threads", "1", "-pix_fmt", "yuv420p", "-fps_mode", "vfr", str(output)]
    if scenario == "duplicate":
        # Lossless coding ensures the repeated source frame decodes pixel-identically;
        # the MP4 PTS remain sequential and duplicate-PTS detection is not expected.
        args[-1:-1] = ["-qp", "0"]
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for frame in frames:
            try:
                process.stdin.write(frame)
            except BrokenPipeError:
                break
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        stderr = process.stderr.read() if process.stderr else b""
        code = process.wait(timeout=180)
    except BaseException:
        process.kill()
        process.wait()
        raise
    if code:
        raise RuntimeError(f"FFmpeg encode failed with exit {code}: {stderr.decode(errors='replace')[-1000:]}")
    log_lines = stderr.decode(errors="replace").splitlines()
    x264_build = next((line.split("] ", 1)[-1].strip() for line in log_lines if " - core " in line and "264" in line), None)
    return args, x264_build


def _probe(ffprobe: str, path: Path) -> dict:
    run = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
                         "-show_entries", "frame=pts,pts_time,pkt_dts,pkt_pos,pkt_size", "-of", "json", str(path)],
                        capture_output=True, text=True, check=True, timeout=60)
    data = json.loads(run.stdout)
    return {"command": [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
                         "-show_entries", "frame=pts,pts_time,pkt_dts,pkt_pos,pkt_size", "-of", "json", str(path)],
            "frames": data.get("frames", [])}


def _decoded_frame_hashes(path: Path) -> list[str]:
    capture = cv2.VideoCapture(str(path))
    hashes = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            hashes.append(_sha256(np.ascontiguousarray(frame).tobytes()))
    finally:
        capture.release()
    return hashes


def _event(kind: str, start: int, end: int, pts: list[int]) -> dict:
    return {"type": kind, "start_frame": start, "end_frame": end,
            "start_pts": pts[start] if start < len(pts) else None,
            "end_pts": pts[end] if end < len(pts) else None}


def generate(output_dir: Path, ffmpeg: str | None = None, ffprobe: str | None = None,
             selected_scenarios: list[str] | None = None) -> Path:
    ffmpeg = ffmpeg or shutil.which("ffmpeg")
    ffprobe = ffprobe or shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Both FFmpeg and FFprobe must be available; no clips were generated.")
    output_dir = output_dir.resolve()
    if FIXTURE_ROOT not in output_dir.parents:
        raise ValueError(f"Output must be a new child directory under {FIXTURE_ROOT}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    build = {
        "python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
        "ffmpeg": _version(ffmpeg, ["-version"]), "libx264": None,
        "platform": platform.platform(), "machine": platform.machine(), "threads": 1,
    }
    required = [s for s in spec["scenarios"] if s.get("required")]
    if selected_scenarios is not None:
        missing = set(selected_scenarios) - {s["id"] for s in required}
        if missing:
            raise ValueError(f"Unknown or optional scenario IDs: {sorted(missing)}")
        required = [s for s in required if s["id"] in selected_scenarios]
    records = []
    all_required = [s for s in spec["scenarios"] if s.get("required")]
    seed_indexes = {s["id"]: i for i, s in enumerate(all_required)}
    for scenario in required:
        n = seed_indexes[scenario["id"]]
        sid = scenario["id"]
        width, height = (1280, 720) if sid == "clean_static_1280x720" else (704, 576)
        frame_count = 2250 if sid == "clock_drift_and_jump" else 250
        indices = _source_indices(sid, frame_count)
        frames, frame_hashes, params = _render_frames(sid, width, height, indices, BASE_SEED + n, frame_count)
        encoded = output_dir / f"{sid}.mp4"
        rate = "500k" if sid in {"noise", "low_light", "osd_degraded"} else "1500k"
        args, x264_build = _encode(ffmpeg, encoded, frames, width, height, sid, rate)
        if x264_build:
            build["libx264"] = x264_build
        byte_count = encoded.stat().st_size
        if byte_count >= MAX_FILE_BYTES:
            raise RuntimeError(f"Generated clip {sid} is {byte_count} bytes (must be under {MAX_FILE_BYTES}).")
        probe = _probe(ffprobe, encoded)
        pts_records = probe["frames"]
        decoded_hashes = _decoded_frame_hashes(encoded)
        if len(decoded_hashes) != len(pts_records):
            raise RuntimeError(
                f"OpenCV decoded {len(decoded_hashes)} frames while FFprobe reported {len(pts_records)} for {sid}."
            )
        actual_pts_us = [int(round(float(row.get("pts_time", 0)) * 1_000_000)) for row in pts_records]
        expected_pts = _pts_for_frames(len(indices), sid, indices)
        if sid == "variable_frame_rate":
            expected_pts = [int(((i // 2) * 120 + (i % 2) * 40) * 1000) for i in range(len(indices))]
        events = []
        if sid == "gap":
            events.append(_event("frame_gap", 99, 100, actual_pts_us))
        if sid == "duplicate":
            events.append(_event("duplicate_decoded_pixels", 150, 152, actual_pts_us))
        if sid == "clock_drift_and_jump":
            events.append(_event("clock_jump", 1125, 1125, actual_pts_us))

        scenario_true_start = ("2026-06-05T10:05:12Z" if sid == "osd_format_ddmmyyyy"
                               else UTC_START.isoformat().replace("+00:00", "Z"))
        record = {
            "schema_version": "1.0", "scenario_id": sid, "seed": BASE_SEED + n,
            "true_start_utc": scenario_true_start,
            "device_clock_offset_seconds": scenario.get("offset_seconds", 0),
            "device_clock_drift_ppm": scenario.get("drift_ppm", 0),
            "clock_jump_seconds": scenario.get("jump_seconds", 0),
            "clock_jump_at_seconds": scenario.get("jump_at_seconds"),
            "frame_count": len(indices), "source_frame_count": frame_count,
            "fps_nominal": 25, "width": width, "height": height,
            "osd_format": scenario.get("format", "YYYY-MM-DD HH:MM:SS"),
            "osd_timezone": "UTC+05:30", "osd_roi": {"x":16,"y":16,"w":330,"h":32},
            "osd_text_by_frame": ["unreadable" if sid == "osd_unreadable" else
                                   ("05-06-2026 15:35:12" if sid == "osd_format_ddmmyyyy" and i == 0 else
                                    _time_text(source_idx, 25,
                                        scenario.get("offset_seconds", 0),
                                        scenario.get("drift_ppm", 0),
                                        scenario.get("jump_seconds", 0) if sid == "clock_drift_and_jump" and source_idx / 25 >= 45 else 0,
                                        "ddmmyyyy" if sid == "osd_format_ddmmyyyy" else "iso"))
                                   for i, source_idx in enumerate(indices)],
            "source_frame_sha256": frame_hashes,
            "decoded_frame_sha256": decoded_hashes,
            "pts_by_frame": actual_pts_us,
            "expected_pts_by_frame": expected_pts,
            "expected_clock_correction": {
                "offset_seconds": -scenario.get("offset_seconds", 0),
                "drift_ppm": -scenario.get("drift_ppm", 0),
                "uncertainty_bounds_seconds": [0.5, 2.0],
                "formula": "true_time = OSD_time + correction_offset; OSD = true_time + device_offset",
            },
            "acceptance_thresholds": spec["clock_acceptance"],
            "event_schema": ["type","start_frame","end_frame","start_pts","end_pts"],
            "expected_continuity_events": events,
            "injected_defects": params,
            "encoding": {"container":"mp4","codec":"h264","bitrate":rate,
                          "maxrate":rate,"bufsize":"3000k","gop":50,"b_frames":2,
                          "effective_rate_control":("lossless QP 0 override for exact decoded-pixel duplicate detection"
                                                     if sid == "duplicate" else "ABR target with VBV maxrate/bufsize"),
                          "arguments":args,"actual_file_bytes":byte_count,
                          "sha256":_sha256(encoded.read_bytes()),"libx264_build":x264_build},
            "build": build,
            "ffprobe": {"frame_count":len(pts_records),"pts_by_frame_us":actual_pts_us,
                        "command":probe["command"]},
            "limitations": ["Encoded output hashes are build-specific.",
                            "OCR/clock acceptance is tested separately against this expected data."],
        }

        if sid == "gap":
            deltas = [b-a for a,b in zip(actual_pts_us, actual_pts_us[1:])]
            record["gap_pts_verification"] = {"largest_delta_us":max(deltas),
                                                "gap_survived_encoding":max(deltas) > 1_000_000,
                                                "asserted":max(deltas) > 1_000_000}
            if not record["gap_pts_verification"]["asserted"]:
                raise RuntimeError("The intended PTS gap did not survive encoding; refusing fixture PASS.")

        if sid == "corrupt_packet":
            packet_probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_packets",
                "-show_entries", "packet=pos,size,pts", "-of", "json", str(encoded)],
                capture_output=True, text=True, check=True, timeout=60)
            packets = json.loads(packet_probe.stdout)["packets"]
            if len(packets) <= 120:
                raise RuntimeError("Encoded corruption fixture has no packet 120.")
            packet = packets[120]
            offset = int(packet["pos"]) + int(packet["size"]) // 2
            encoded_bytes = encoded.read_bytes()
            packet_ranges = []
            for packet_index, item in enumerate(packets):
                packet_pos, packet_size = int(item["pos"]), int(item["size"])
                packet_bytes = encoded_bytes[packet_pos:packet_pos + packet_size]
                packet_ranges.append({"frame_index":packet_index,"packet_offset":packet_pos,
                                      "packet_size":packet_size,"pts":int(item["pts"]),
                                      "packet_hash":_sha256(packet_bytes)})
            (output_dir / "corrupt_packet.pristine_packet_manifest.json").write_text(
                json.dumps({"source_hash_sha256":_sha256(encoded_bytes),"packet_ranges":packet_ranges}, indent=2) + "\n",
                encoding="utf-8")
            pristine = encoded.with_name("corrupt_packet_pristine.mp4")
            mutated = encoded.with_name("corrupt_packet_mutated.mp4")
            shutil.copyfile(encoded, pristine)
            data = bytearray(pristine.read_bytes())
            data[offset] ^= 0xFF
            mutated.write_bytes(data)
            decode = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "warning", "-i", str(mutated),
                                     "-map", "0:v:0", "-f", "null", "-"], capture_output=True, text=True, timeout=120)
            record["corruption_observation"] = {
                "packet_index":120,"packet_pos":int(packet["pos"]),"packet_size":int(packet["size"]),
                "byte_offset":offset,"xor_byte_hex":"ff","pristine_sha256":_sha256(pristine.read_bytes()),
                "mutated_sha256":_sha256(mutated.read_bytes()),"decoder_exit_code":decode.returncode,
                "decoder_stderr_sha256":_sha256(decode.stderr.encode()),
                "decoder_stderr_redacted_summary":decode.stderr[-1000:],
                "behavior_observed_not_predicted":True,
            }
            record["source_hash_sha256"] = record["corruption_observation"]["pristine_sha256"]
        else:
            record["source_hash_sha256"] = record["encoding"]["sha256"]

        (output_dir / f"{sid}.expected.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        (output_dir / f"{sid}.source_frame_hashes.json").write_text(json.dumps(frame_hashes, indent=2) + "\n", encoding="utf-8")
        records.append({"scenario_id":sid,"path":encoded.name,"expected":f"{sid}.expected.json",
                        "sha256":record["encoding"]["sha256"],"bytes":byte_count})

    inventory = {"schema_version":"1.0","synthetic_only":True,
                 "spec_path":str(SPEC_PATH.relative_to(ROOT)).replace("\\", "/"),
                 "build":build,"fixtures":records}
    (output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return output_dir / "inventory.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Must be a new child directory under tests/fixtures/track_a_ground_truth")
    parser.add_argument("--scenario", action="append", dest="scenarios",
                        help="Generate a selected required scenario; repeat option to select more than one.")
    args = parser.parse_args()
    print(generate(args.output_dir, selected_scenarios=args.scenarios))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
