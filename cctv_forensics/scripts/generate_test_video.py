"""
Synthetic Test Video Generator.
Generates deterministic synthetic CCTV test footage with:
- Burned-in OSD timestamp
- Moving objects (simulated vehicle/person)
- Frame indices
- Realistic camera noise and low-light modes
- Precise frame deletion and swapping support for disk-level tamper testing
"""

import os
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, Tuple


def generate_synthetic_cctv_video(
    output_path: str,
    num_frames: int = 30,
    fps: int = 25,
    width: int = 640,
    height: int = 480,
    is_low_light: bool = False,
    is_jittery: bool = False,
    omit_frame_index: Optional[int] = None,
    swap_frame_indices: Optional[Tuple[int, int]] = None
) -> str:
    # Enforce deterministic PRNG for synthetic pixel generation
    np.random.seed(42)

    p = Path(output_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(p), fourcc, fps, (width, height))

    base_time = datetime(2026, 11, 18, 14, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))

    # Generate raw frame arrays
    frames_list = []
    for i in range(num_frames):
        frame = np.full((height, width, 3), 30 if is_low_light else 90, dtype=np.uint8)

        jitter_x = int(np.sin(i * 0.8) * 6) if is_jittery else 0
        jitter_y = int(np.cos(i * 0.8) * 6) if is_jittery else 0

        obj_x = int(50 + (i * 12) + jitter_x)
        obj_y = int(200 + jitter_y)
        cv2.rectangle(frame, (obj_x, obj_y), (obj_x + 120, obj_y + 60), (140, 140, 140), -1)
        cv2.rectangle(frame, (obj_x + 20, obj_y + 35), (obj_x + 100, obj_y + 55), (220, 220, 220), -1)
        cv2.putText(
            frame,
            "DL01AB1234",
            (obj_x + 22, obj_y + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (20, 20, 20),
            1,
            cv2.LINE_AA
        )

        curr_time = base_time + timedelta(seconds=i / fps)
        time_str = curr_time.strftime("%Y-%m-%d %H:%M:%S")
        osd_text = f"CAM-01 [IST] {time_str} F:{i:04d}"
        cv2.putText(
            frame,
            osd_text,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            1,
            cv2.LINE_AA
        )

        noise = np.random.normal(0, 15 if is_low_light else 3, (height, width, 3)).astype(np.int16)
        noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frames_list.append((i, noisy_frame))

    # Apply swap if requested
    if swap_frame_indices:
        idx1, idx2 = swap_frame_indices
        if 0 <= idx1 < len(frames_list) and 0 <= idx2 < len(frames_list):
            frames_list[idx1], frames_list[idx2] = frames_list[idx2], frames_list[idx1]

    # Write frames to video file on disk
    for orig_idx, frame_data in frames_list:
        if omit_frame_index is not None and orig_idx == omit_frame_index:
            continue
        out.write(frame_data)

    out.release()
    return str(p)


if __name__ == "__main__":
    test_path = "storage/evidence/test_cctv_sample.mp4"
    path = generate_synthetic_cctv_video(test_path, num_frames=30)
    print(f"Generated test video: {path}")
