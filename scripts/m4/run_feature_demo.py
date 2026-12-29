"""Create a disposable, labelled Windows MP4 M1–M4 workbench demonstration.

Every source is generated from FFmpeg's test pattern. Existing files and jobs
are never reused or removed. Local signing and simulated time are explicit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from forensic_workbench.adapters import m1_adapter  # noqa: E402,F401; local demo defaults
from forensic_workbench.adapters.full_video_adapter import (  # noqa: E402
    get_full_video_job, start_full_video_job,
)
from forensic_workbench.adapters import full_video_adapter  # noqa: E402
from forensic_workbench.adapters.media_proxy import sha256_file  # noqa: E402
from forensic_workbench.backend.config import WORKSPACE_DIR  # noqa: E402


def main() -> int:
    if os.name != "nt" or os.environ.get("TSA_PROVIDER") != "SIMULATED":
        raise RuntimeError("This Windows-only development demo requires TSA_PROVIDER=SIMULATED")
    run_id = uuid.uuid4().hex
    demo_dir = WORKSPACE_DIR / "m4_synthetic_demos" / run_id
    demo_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for encoder, playback in (("libx264", "h264"), ("libx265", "h265")):
        source = demo_dir / f"synthetic_{playback}.mp4"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=12:duration=0.5",
            "-an", "-c:v", encoder, "-pix_fmt", "yuv420p", "-n", str(source),
        ], check=True, capture_output=True, timeout=90)
        digest = sha256_file(source)
        started = start_full_video_job(source, digest, codec=playback,
                                       clahe_gamma=True, subject_roi=[20, 20, 64, 48])
        deadline = time.monotonic() + 180
        while True:
            status = get_full_video_job(started["job_id"])
            if status["status"] not in {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Synthetic demonstration job exceeded 180 seconds")
            time.sleep(.25)
        if status["status"] != "COMPLETE":
            worker = full_video_adapter._FUTURES[started["job_id"]]
            worker_error = worker.exception() if worker.done() and not worker.cancelled() else None
            raise RuntimeError(
                f"Synthetic {playback} demonstration status={status['status']}; "
                f"worker_error={type(worker_error).__name__ if worker_error else 'none'}; "
                f"worker_detail={str(worker_error) if worker_error else 'none'}; "
                f"reason_type={status.get('reason_type', 'none')}"
            )
        if sha256_file(source) != digest:
            raise RuntimeError(f"Synthetic {playback} demonstration source changed")
        results.append({
            "codec": playback, "job_id": started["job_id"],
            "source_sha256": digest, "frame_count": status["frame_count"],
            "playback_sha256": status["playback_sha256"],
            "verification_status": status["verification"]["status"],
            "timestamp_verdict": status["timestamp_verdict"],
            "stage_elapsed_seconds": status["stage_elapsed_seconds"],
            "source_path": str(source),
            "derived_path": str(WORKSPACE_DIR / "full_video_jobs" / started["job_id"] / "derived"),
        })
    report = {"classification": "SYNTHETIC_DEVELOPMENT_DEMO_NOT_FORENSIC_ACCEPTANCE",
              "timestamp_provider": "SIMULATED", "storage": "LOCAL_SIMULATED_WORM",
              "run_id": run_id, "results": results}
    receipt = PROJECT / "reports" / f"M4_FEATURE_DEMO_{run_id}.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
    print(json.dumps({"receipt": str(receipt), "results": results}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
