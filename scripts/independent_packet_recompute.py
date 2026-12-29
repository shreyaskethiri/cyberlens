#!/usr/bin/env python3
"""Independently recompute packet range hashes using only the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path


def recompute(bundle_path: Path, video_path: Path) -> dict:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    manifest = bundle.get("manifest", {})
    ranges = manifest.get("packet_ranges")
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("bundle manifest has no signed packet_ranges list")

    mismatches = []
    with video_path.open("rb") as video:
        for expected_index, packet in enumerate(ranges):
            index = int(packet["frame_index"])
            offset = int(packet["packet_offset"])
            size = int(packet["packet_size"])
            expected_hash = str(packet["packet_hash"]).lower()
            if index != expected_index or offset < 0 or size <= 0:
                raise ValueError(f"invalid packet descriptor at index {expected_index}")
            video.seek(offset)
            packet_data = video.read(size)
            actual_hash = hashlib.sha256(packet_data).hexdigest()
            if len(packet_data) != size or actual_hash != expected_hash:
                mismatches.append(
                    {
                        "first_failing_index": index,
                        "first_differing_packet_offset": offset,
                        "expected_packet_hash": expected_hash,
                        "actual_packet_hash": actual_hash,
                        "expected_packet_size": size,
                        "actual_packet_size": len(packet_data),
                    }
                )

    return {
        "packet_ranges_checked": len(ranges),
        "packet_mismatch_count": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = recompute(args.bundle, args.video)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
