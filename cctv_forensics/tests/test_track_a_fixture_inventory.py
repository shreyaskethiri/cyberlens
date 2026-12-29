"""Offline checks for generated Track A format fixtures; no service access."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "track_a_generated_v2"


def test_track_a_fixture_inventory_matches_files_and_ffprobe():
    ffprobe = shutil.which("ffprobe")
    assert ffprobe, "ffprobe must be available for the recorded fixture validation"
    manifest = json.loads((FIXTURE_DIR / "fixture_inventory.json").read_text(encoding="utf-8"))
    assert manifest["not_original_evidence"] is True
    assert len(manifest["fixtures"]) == 16

    by_scenario = {}
    for record in manifest["fixtures"]:
        path = FIXTURE_DIR / record["path"]
        data = path.read_bytes()
        props = record["properties"]
        assert len(data) == props["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == props["sha256"]
        result = subprocess.run(
            [ffprobe, "-v", "error", "-count_frames", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        fresh = json.loads(result.stdout)
        video = next(stream for stream in fresh["streams"] if stream.get("codec_type") == "video")
        assert video["codec_name"] == props["video_codec"]
        assert (video["width"], video["height"]) == (props["width"], props["height"])
        assert int(video["has_b_frames"]) == int(props["has_b_frames"])
        by_scenario[record["scenario"]] = record

    assert int(by_scenario["H.264 B-frames"]["properties"]["has_b_frames"]) > 0
    assert int(by_scenario["H.265 B-frames"]["properties"]["has_b_frames"]) > 0
    assert by_scenario["interlaced H.264"]["properties"]["field_order"] in {"tt", "tb", "bt", "bb"}
    assert by_scenario["MP4 edit list"]["properties"]["edit_list_entry_count"] > 0
    assert float(by_scenario["MP4 edit list"]["properties"]["stream_start_time"]) > 0
    assert by_scenario["audio present"]["properties"]["audio_stream_count"] == 1
    assert by_scenario["audio absent"]["properties"]["audio_stream_count"] == 0
    assert by_scenario["main plus sub-stream"]["properties"]["video_stream_count"] == 2

