"""Background Video Job Orchestration & Thread-Safe Status Store for M7."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from m7_standalone.core.types import M7AnalysisConfig
from m7_standalone.video.processor import M7VideoRunner


class M7JobManager:
    """Manages async video detection & tracking jobs with live progress and cancellation."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._runner = M7VideoRunner()

    def submit_job(
        self,
        *,
        source_path: str,
        config: M7AnalysisConfig,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
        m4_transforms_by_frame: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        job_id = f"m7_{uuid.uuid4().hex[:12]}"
        out_dir = self.workspace_root / "jobs" / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        cancel_ev = threading.Event()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "source_path": str(source_path),
            "output_dir": str(out_dir),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "started_at_utc": None,
            "completed_at_utc": None,
            "config": config.model_dump(),
            "progress": {
                "frames_done": 0,
                "frames_total": 0,
                "progress_pct": 0.0,
                "current_frame_index": start_frame,
                "elapsed_sec": 0.0,
                "fps": 0.0,
                "eta_sec": 0.0,
                "rss_mb": 0.0,
                "peak_rss_mb": 0.0,
            },
            "error": None,
            "result": None,
        }

        with self._lock:
            self._jobs[job_id] = record
            self._cancel_events[job_id] = cancel_ev

        def _worker() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at_utc"] = datetime.now(timezone.utc).isoformat()

            def _on_progress(prog: Dict[str, Any]) -> None:
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["progress"] = prog

            try:
                res = self._runner.process_video(
                    job_id=job_id,
                    source_path=source_path,
                    output_dir=out_dir,
                    cfg=config,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    export_formats=export_formats or ["h264_mp4"],
                    m4_transforms_by_frame=m4_transforms_by_frame,
                    cancel_event=cancel_ev,
                    progress_cb=_on_progress,
                )
                with self._lock:
                    st = "cancelled" if cancel_ev.is_set() else "completed"
                    self._jobs[job_id]["status"] = st
                    self._jobs[job_id]["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
                    self._jobs[job_id]["result"] = res
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
                    self._jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"

        th = threading.Thread(target=_worker, name=f"m7-job-{job_id}", daemon=True)
        with self._lock:
            self._threads[job_id] = th
        th.start()
        return self.get_job_summary(job_id)  # type: ignore[return-value]

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] in ("queued", "running"):
                job["status"] = "cancelling"
        return self.get_job_summary(job_id)

    def get_job_summary(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            out = {
                "job_id": job["job_id"],
                "status": job["status"],
                "source_path": job["source_path"],
                "output_dir": job["output_dir"],
                "created_at_utc": job["created_at_utc"],
                "started_at_utc": job["started_at_utc"],
                "completed_at_utc": job["completed_at_utc"],
                "progress": dict(job["progress"]),
                "error": job["error"],
            }
            if job["result"] is not None:
                out["summary"] = job["result"].get("summary")
                out["coverage"] = job["result"].get("coverage")
                out["stage_timings_ms"] = job["result"].get("stage_timings_ms")
                out["artifacts"] = job["result"].get("artifacts")
            return out

    def get_job_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.get("result")

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(self._jobs.keys())
        return [self.get_job_summary(jid) for jid in reversed(ids) if self.get_job_summary(jid) is not None]  # type: ignore[misc]


_DEFAULT_MANAGER: Optional[M7JobManager] = None


def get_job_manager(workspace_root: Optional[Path] = None) -> M7JobManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        root = Path(workspace_root) if workspace_root else Path(__file__).resolve().parent.parent / "runtime_workspace"
        _DEFAULT_MANAGER = M7JobManager(root)
    return _DEFAULT_MANAGER
