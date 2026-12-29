"""
Phase 6: Format Recognition and Media Analysis Script for B-06 Dataset Samples.
Executes bounded FFprobe inspection, magic-byte header analysis, stream enumeration,
timestamp extraction, and records decoder warnings into reports/b06_media_analysis/.
"""

import os
import sys
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = BASE_DIR / "reports" / "B06_DATASET_ACQUISITION_MANIFEST.json"
ANALYSIS_DIR = BASE_DIR / "reports" / "b06_media_analysis"

def analyze_all():
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.exists():
        print(f"Manifest {MANIFEST_PATH} not found!")
        return

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    summary_records = []

    for record in manifest.get("records", []):
        rel_path = record.get("relative_path")
        if not rel_path:
            continue
        file_path = BASE_DIR / rel_path
        if not file_path.exists():
            continue

        filename = record["filename"]
        # Skip pure text/pem metadata files for video stream analysis
        if filename.endswith(".txt") or filename.endswith(".desc") or filename.endswith(".pem"):
            continue

        print(f"Analyzing: {filename} ({rel_path})...")

        # 1. Magic bytes & header inspection (first 64 bytes)
        with open(file_path, "rb") as f_bin:
            head_bytes = f_bin.read(64)
        hex_head = head_bytes[:32].hex()
        ascii_head = "".join(chr(b) if 32 <= b <= 126 else "." for b in head_bytes[:32])

        # Magic classification
        container_hint = "UNKNOWN_OR_PROPRIETARY"
        if head_bytes.startswith(b"DHAV"):
            container_hint = "DAHUA_DHAV_MAGIC"
        elif head_bytes.startswith(b"DXA") or head_bytes.startswith(b"DXZ") or head_bytes.startswith(b"dvr"):
            container_hint = "BOSCH_DIVAR_DXA_OR_DXZ"
        elif head_bytes.startswith(b"RIFF") and b"AVI " in head_bytes[:16]:
            container_hint = "RIFF_AVI"
        elif b"ftyp" in head_bytes[:16]:
            container_hint = "ISO_BMFF_MP4"
        elif head_bytes.startswith(b"\x1a\x45\xdf\xa3"):
            container_hint = "MATROSKA_MKV"
        elif head_bytes.startswith(b"\x00\x00\x00\x01") or head_bytes.startswith(b"\x00\x00\x01"):
            container_hint = "ANNEXB_ELEMENTARY_STREAM"
        elif b"DYN" in head_bytes[:16] or b"DYNA" in head_bytes[:16]:
            container_hint = "DYNACOLOR_PROPRIETARY"
        elif head_bytes.startswith(b"VVF"):
            container_hint = "VVF_PROPRIETARY"
        elif head_bytes.startswith(b"AJP"):
            container_hint = "AJP_PROPRIETARY"

        # 2. Bounded ffprobe JSON probe
        ffprobe_cmd = [
            "ffprobe",
            "-v", "warning",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            "-show_error",
            str(file_path)
        ]
        probe_json = {}
        probe_stderr = ""
        try:
            res = subprocess.run(
                ffprobe_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15
            )
            probe_stderr = res.stderr.strip()
            if res.stdout:
                probe_json = json.loads(res.stdout)
        except subprocess.TimeoutExpired:
            probe_stderr = "TIMEOUT: ffprobe exceeded 15 seconds"
        except Exception as exc:
            probe_stderr = f"ERROR: {type(exc).__name__}: {str(exc)}"

        # 3. Stream summary
        streams_summary = []
        format_info = probe_json.get("format", {})
        for st in probe_json.get("streams", []):
            st_type = st.get("codec_type")
            st_codec = st.get("codec_name")
            st_w = st.get("width")
            st_h = st.get("height")
            st_fps = st.get("r_frame_rate")
            st_pix = st.get("pix_fmt")
            st_timebase = st.get("time_base")
            streams_summary.append({
                "index": st.get("index"),
                "codec_type": st_type,
                "codec_name": st_codec,
                "width": st_w,
                "height": st_h,
                "frame_rate": st_fps,
                "pixel_format": st_pix,
                "time_base": st_timebase
            })

        analysis_result = {
            "dataset_id": record["dataset_id"],
            "filename": filename,
            "relative_path": rel_path,
            "file_size_bytes": record.get("file_size_on_disk"),
            "sha256": record.get("sha256"),
            "header_hex_32": hex_head,
            "header_ascii_32": ascii_head,
            "container_detection_hint": container_hint,
            "ffprobe_format_name": format_info.get("format_name"),
            "ffprobe_format_long_name": format_info.get("format_long_name"),
            "duration_seconds": format_info.get("duration"),
            "bit_rate": format_info.get("bit_rate"),
            "stream_count": len(streams_summary),
            "streams": streams_summary,
            "ffprobe_warnings_or_errors": probe_stderr,
            "metadata_tags": format_info.get("tags", {})
        }

        out_json_path = ANALYSIS_DIR / f"{Path(filename).stem}_analysis.json"
        with open(out_json_path, "w", encoding="utf-8") as f_out:
            json.dump(analysis_result, f_out, indent=2)

        summary_records.append(analysis_result)

    summary_file = ANALYSIS_DIR / "b06_media_analysis_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f_sum:
        json.dump(summary_records, f_sum, indent=2)
    print(f"Media analysis complete for {len(summary_records)} files. Summary saved to {summary_file}")

if __name__ == "__main__":
    analyze_all()
