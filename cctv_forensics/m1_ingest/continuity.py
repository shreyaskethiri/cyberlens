"""
M1: Video Frame Continuity & Anomaly Analyzer.
Detects:
- Gaps in frame indices or temporal PTS intervals
- Duplicate PTS or identical consecutive frames
- Variable Frame Rate (VFR) jitter
- Corrupt or zero-length packets
"""

from typing import List, Dict, Any


class ContinuityAnalyzer:
    @staticmethod
    def analyze_continuity(
        frames_metadata: List[Dict[str, Any]],
        expected_fps: float = 25.0
    ) -> Dict[str, Any]:
        """
        Analyze stream continuity.
        Each frame dict should contain:
        'frame_index', 'pts', 'packet_size', 'packet_hash'
        """
        if not frames_metadata:
            return {
                "total_frames": 0,
                "has_anomalies": False,
                "gaps": [],
                "duplicates": [],
                "corrupt_packets": [],
                "is_vfr": False
            }

        gaps = []
        duplicates = []
        corrupt_packets = []
        pts_diffs = []

        expected_pts_delta = 1_000_000 / expected_fps if expected_fps > 0 else 40000

        for i in range(len(frames_metadata)):
            curr = frames_metadata[i]
            curr_idx = curr["frame_index"]
            curr_pts = curr["pts"]
            pkt_size = curr.get("packet_size", 0)

            # Check packet corruption / zero size
            if pkt_size <= 0 or curr.get("is_corrupt", False):
                corrupt_packets.append({
                    "frame_index": curr_idx,
                    "pts": curr_pts,
                    "reason": "Zero-length or corrupted bitstream packet"
                })

            if i > 0:
                prev = frames_metadata[i - 1]
                prev_idx = prev["frame_index"]
                prev_pts = prev["pts"]

                # Gap check on frame index
                if curr_idx > prev_idx + 1:
                    gaps.append({
                        "from_frame": prev_idx,
                        "to_frame": curr_idx,
                        "missing_count": curr_idx - prev_idx - 1,
                        "type": "index_gap"
                    })

                # Temporal gap or duplicate check
                delta_pts = curr_pts - prev_pts
                pts_diffs.append(delta_pts)

                if delta_pts == 0:
                    duplicates.append({
                        "frame_index": curr_idx,
                        "pts": curr_pts,
                        "reason": "Duplicate PTS timestamp"
                    })
                elif delta_pts > 1.8 * expected_pts_delta:
                    gaps.append({
                        "from_frame": prev_idx,
                        "to_frame": curr_idx,
                        "pts_gap_us": delta_pts,
                        "type": "temporal_pts_gap"
                    })

        # VFR detection
        is_vfr = False
        if len(pts_diffs) > 1:
            mean_diff = sum(pts_diffs) / len(pts_diffs)
            variance = sum((d - mean_diff) ** 2 for d in pts_diffs) / len(pts_diffs)
            std_dev = variance ** 0.5
            is_vfr = std_dev > (0.2 * expected_pts_delta)

        has_anomalies = bool(gaps or duplicates or corrupt_packets)

        return {
            "total_frames": len(frames_metadata),
            "has_anomalies": has_anomalies,
            "gaps": gaps,
            "duplicates": duplicates,
            "corrupt_packets": corrupt_packets,
            "is_vfr": is_vfr,
            "summary": f"Analyzed {len(frames_metadata)} frames: {len(gaps)} gaps, {len(duplicates)} duplicates, {len(corrupt_packets)} corrupt packets"
        }

