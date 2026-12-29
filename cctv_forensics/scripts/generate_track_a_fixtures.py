"""Generate isolated synthetic M1 format fixtures with the local FFmpeg build.

This creates codec/container samples only. It does not generate ground-truth
clock/defect scenes; those remain gated on owner approval of the separate spec.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = ROOT / "cctv_forensics" / "tests" / "fixtures"
DEFAULT_OUTPUT = FIXTURE_ROOT / "track_a_generated_v2"
SPECS: list[tuple[str, list[str], str]] = []


def _specs() -> list[tuple[str, list[str], str]]:
    lavfi_704 = "testsrc2=size=704x576:rate=25:duration=1.2"
    lavfi_720 = "testsrc2=size=1280x720:rate=25:duration=1.2"
    lavfi_1080 = "testsrc2=size=1920x1080:rate=25:duration=1.2"
    common = ["-threads", "1"]
    items = [
        ("h264_bframes_704x576.mp4", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "3", "-g", "25", "-pix_fmt", "yuv420p", *common], "H.264 B-frames"),
        ("h265_bframes_1280x720.mp4", ["-f", "lavfi", "-i", lavfi_720, "-c:v", "libx265", "-bf", "3", "-g", "25", "-x265-params", "pools=1:frame-threads=1", "-pix_fmt", "yuv420p", *common], "H.265 B-frames"),
        ("interlaced_h264_704x576.mkv", ["-f", "lavfi", "-i", lavfi_704, "-vf", "setfield=tff", "-c:v", "libx264", "-flags", "+ilme+ildct", "-x264-params", "tff=1", "-bf", "2", "-pix_fmt", "yuv420p", *common], "interlaced H.264"),
        ("raw_annexb_h264_704x576.h264", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "3", "-g", "25", "-pix_fmt", "yuv420p", "-f", "h264"], "raw Annex-B H.264"),
        ("raw_annexb_h265_704x576.hevc", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx265", "-bf", "3", "-g", "25", "-x265-params", "pools=1:frame-threads=1", "-pix_fmt", "yuv420p", "-f", "hevc"], "raw Annex-B H.265"),
        ("sample_mkv_h264.mkv", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", *common], "MKV"),
        ("sample_avi_mpeg4.avi", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "mpeg4", "-q:v", "3", *common], "AVI"),
        ("sample_mpegts_h264.ts", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-f", "mpegts", *common], "MPEG-TS"),
        ("mpeg4_part2.mp4", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "mpeg4", "-q:v", "3", *common], "MPEG-4 Part 2"),
        ("variable_frame_rate.mp4", ["-f", "lavfi", "-i", "testsrc2=size=704x576:rate=50:duration=1.2", "-vf", "select='not(eq(mod(n,5),1))'", "-fps_mode", "vfr", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", *common], "variable frame rate"),
        ("mp4_edit_list.mp4", ["-itsoffset", "0.4", "-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "2", "-use_editlist", "1", "-pix_fmt", "yuv420p", *common], "MP4 edit list"),
        ("audio_present.mp4", ["-f", "lavfi", "-i", lavfi_704, "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=1.2", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-bf", "2", "-c:a", "aac", "-shortest", *common], "audio present"),
        ("audio_absent.mp4", ["-f", "lavfi", "-i", lavfi_704, "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", *common], "audio absent"),
        ("resolution_1280x720.mp4", ["-f", "lavfi", "-i", lavfi_720, "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", *common], "1280x720"),
        ("resolution_1920x1080.mp4", ["-f", "lavfi", "-i", lavfi_1080, "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", *common], "1920x1080"),
        ("main_sub_streams.mp4", ["-f", "lavfi", "-i", lavfi_720, "-f", "lavfi", "-i", "testsrc2=size=352x288:rate=12:duration=1.2", "-map", "0:v:0", "-map", "1:v:0", "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", *common], "main plus sub-stream"),
    ]
    # 704x576 is exercised by the base H.264 sample; add a second resolution
    # matrix row for explicit inventory coverage without duplicating the 720p/1080p clips.
    return items


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=180)


def _mp4_edit_list_entries(path: Path) -> int | None:
    """Count a real moov/trak/edts/elst hierarchy, avoiding loose byte hits."""
    data = path.read_bytes()

    def children(start: int, end: int, ancestors: tuple[str, ...] = ()) -> int | None:
        offset = start
        while offset + 8 <= end:
            size = int.from_bytes(data[offset:offset + 4], "big")
            kind = data[offset + 4:offset + 8].decode("latin1")
            header = 8
            if size == 1:
                if offset + 16 > end:
                    return None
                size = int.from_bytes(data[offset + 8:offset + 16], "big")
                header = 16
            elif size == 0:
                size = end - offset
            if size < header or offset + size > end:
                return None
            box_start, box_end = offset + header, offset + size
            path_types = ancestors + (kind,)
            if kind == "elst" and "edts" in ancestors and "trak" in ancestors and "moov" in ancestors:
                if box_start + 8 > box_end:
                    return 0
                return int.from_bytes(data[box_start + 4:box_start + 8], "big")
            if kind in {"moov", "trak", "edts", "mdia", "minf", "stbl"}:
                found = children(box_start, box_end, path_types)
                if found is not None:
                    return found
            offset += size
        return None

    return children(0, len(data))


def _probe(ffprobe: str, path: Path) -> dict:
    result = _run([
        ffprobe, "-v", "error", "-count_frames", "-show_format", "-show_streams",
        "-of", "json", str(path),
    ])
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    raw = path.read_bytes()
    return {
        "container": data.get("format", {}).get("format_name"),
        "format_long_name": data.get("format", {}).get("format_long_name"),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "video_codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "pixel_format": video.get("pix_fmt"),
        "frame_rate": video.get("avg_frame_rate") or video.get("r_frame_rate"),
        "frame_count": video.get("nb_read_frames") or video.get("nb_frames"),
        "duration_seconds": (video.get("duration") or data.get("format", {}).get("duration")),
        "has_b_frames": video.get("has_b_frames"),
        "field_order": video.get("field_order"),
        "stream_start_time": video.get("start_time"),
        "edit_list_entry_count": _mp4_edit_list_entries(path),
        "audio_stream_count": sum(s.get("codec_type") == "audio" for s in streams),
        "video_stream_count": sum(s.get("codec_type") == "video" for s in streams),
    }


def generate(output_dir: Path, resume: bool = False) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Both ffmpeg and ffprobe must be available; no fixtures were generated.")
    output_dir = output_dir.resolve()
    required_parent = FIXTURE_ROOT.resolve()
    if required_parent not in output_dir.parents:
        raise ValueError(f"Output must be isolated under {required_parent}")
    specs = _specs()
    allowed_names = {name for name, _, _ in specs} | {"fixture_inventory.json"}
    unexpected = (
        {child.name for child in output_dir.iterdir()} - allowed_names
        if output_dir.exists() else set()
    )
    if unexpected:
        raise FileExistsError(f"Refusing to use output directory with unexpected files: {sorted(unexpected)}")
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Refusing to overwrite existing generated data: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_version = _run([ffmpeg, "-version"]).stdout.splitlines()[0]
    records = []
    for filename, args, scenario in specs:
        target = output_dir / filename
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args, str(target)]
        if not target.exists():
            _run(command)
        if scenario.startswith("raw Annex-B"):
            intake_expectation = {
                "outcome": "FAIL_CLOSED_NOT_SUPPORTED",
                "reason": "Raw-stream timestamp reconstruction is Tier B; owner says Tier B is NOT_SUPPORTED until implemented and tested.",
            }
        elif scenario == "main plus sub-stream":
            intake_expectation = {
                "outcome": "FAIL_CLOSED_NOT_SUPPORTED",
                "reason": "M1 must not silently discard a second video stream; multi-stream intake is not implemented yet.",
            }
        else:
            intake_expectation = {
                "outcome": "SUPPORTED_WITH_METADATA_VERIFICATION",
                "reason": "Tier A standard format or explicit M1 stream/resolution/audio case; verify all applicable probed properties and preserve original bytes.",
            }
        records.append({
            "path": filename,
            "scenario": scenario,
            "command": command,
            "probe_command": [ffprobe, "-v", "error", "-count_frames", "-show_format", "-show_streams", "-of", "json", str(target)],
            "properties": _probe(ffprobe, target),
            "intake_expectation": intake_expectation,
        })

    manifest = {
        "kind": "synthetic_container_codec_fixtures",
        "not_original_evidence": True,
        "generated_by": "cctv_forensics/scripts/generate_track_a_fixtures.py",
        "ffmpeg_version": ffmpeg_version,
        "supersedes": [
            "track_a_generated (incomplete first run)",
            "track_a_generated_complete (superseded metadata probe and audio mapping)",
            "track_a_generated_final (superseded edit-list metadata probe)",
        ],
        "fixtures": records,
        "limitations": [
            "Does not contain approved OSD/clock ground truth or injected continuity defects.",
            "The edit-list indicator is a byte marker and does not prove full edit-list semantics.",
            "Fixture generation and probing do not prove M1 intake acceptance.",
        ],
    }
    manifest_path = output_dir / "fixture_inventory.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true", help="Fill missing known fixture files without overwriting existing files.")
    args = parser.parse_args()
    print(generate(args.output_dir, resume=args.resume))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

