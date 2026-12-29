"""Thread-Safe Background Job & Interactive Session Manager for M9."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event, RLock
from typing import Any, Dict, List, Optional
import uuid

from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.core.validation import validate_safe_id
from m9_standalone.video.processor import process_video_face_pipeline


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "runtime_data"
PRESETS_PATH = Path(__file__).resolve().parent.parent / "configs" / "presets.json"


def load_presets() -> List[Dict[str, Any]]:
    if not PRESETS_PATH.is_file():
        return []
    raw = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    return raw.get("presets", []) if isinstance(raw, dict) else list(raw)


class M9JobManager:
    def __init__(self, data_root: Path = DEFAULT_DATA_ROOT, *, max_workers: int = 2) -> None:
        self.data_root = Path(data_root)
        self.uploads_dir = self.data_root / "uploads"
        self.jobs_dir = self.data_root / "jobs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_flags: Dict[str, Event] = {}
        self._videos: Dict[str, Dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="m9-worker")

    def register_video(self, video_id: str, path: Path, meta: Dict[str, Any], browser_proxy: Path) -> Dict[str, Any]:
        vid = validate_safe_id(video_id, "video_id")
        with self._lock:
            entry = {
                "video_id": vid,
                "source_path": str(path),
                "browser_video_path": str(browser_proxy),
                "metadata": meta,
                "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self._videos[vid] = entry
            return entry

    def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        vid = validate_safe_id(video_id, "video_id")
        with self._lock:
            return self._videos.get(vid)

    def submit_video_job(
        self,
        *,
        source_path: Path,
        config: M9AnalysisConfig,
        export_formats: Optional[List[str]] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        jid = validate_safe_id(job_id or f"m9_{uuid.uuid4().hex[:10]}", "job_id")
        out_dir = self.jobs_dir / jid
        cancel_ev = Event()
        rec = {
            "job_id": jid,
            "status": "queued",
            "progress_pct": 0.0,
            "stage": "queued",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(out_dir),
            "config": config.model_dump(),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[jid] = rec
            self._cancel_flags[jid] = cancel_ev

        def _progress(info: Dict[str, Any]) -> None:
            with self._lock:
                cur = self._jobs.get(jid)
                if cur:
                    cur["stage"] = info.get("stage", cur["stage"])
                    cur["progress_pct"] = float(info.get("progress_pct", cur["progress_pct"]))
                    cur["telemetry"] = info

        def _run() -> None:
            with self._lock:
                if cancel_ev.is_set():
                    self._jobs[jid]["status"] = "cancelled"
                    return
                self._jobs[jid]["status"] = "running"
                self._jobs[jid]["stage"] = "initializing"
            try:
                res = process_video_face_pipeline(
                    job_id=jid,
                    input_path=Path(source_path),
                    output_dir=out_dir,
                    config=config,
                    export_formats=export_formats or ["h264_mp4"],
                    progress_cb=_progress,
                    cancel_check=cancel_ev.is_set,
                )
                with self._lock:
                    self._jobs[jid]["status"] = "completed"
                    self._jobs[jid]["progress_pct"] = 100.0
                    self._jobs[jid]["stage"] = "completed"
                    self._jobs[jid]["result"] = res
            except InterruptedError:
                with self._lock:
                    self._jobs[jid]["status"] = "cancelled"
                    self._jobs[jid]["stage"] = "cancelled"
            except Exception as exc:
                with self._lock:
                    self._jobs[jid]["status"] = "failed"
                    self._jobs[jid]["stage"] = "failed"
                    self._jobs[jid]["error"] = str(exc)

        self._executor.submit(_run)
        return rec

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        jid = validate_safe_id(job_id, "job_id")
        with self._lock:
            return self._jobs.get(jid)

    def cancel_job(self, job_id: str) -> bool:
        jid = validate_safe_id(job_id, "job_id")
        with self._lock:
            ev = self._cancel_flags.get(jid)
            if ev is None:
                return False
            ev.set()
            if jid in self._jobs and self._jobs[jid]["status"] == "queued":
                self._jobs[jid]["status"] = "cancelled"
            return True

    def update_continuity_confirmation(
        self,
        job_id: str,
        observation_id: str,
        *,
        confirmed: bool,
        rejected_frame_indices: Optional[List[int]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        jid = validate_safe_id(job_id, "job_id")
        with self._lock:
            job = self._jobs.get(jid)
            if not job or not job.get("result"):
                raise KeyError(f"Completed job '{jid}' not found")
            for obs in job["result"]["observations"]:
                if obs["observation_id"] == observation_id:
                    obs["operator_confirmation"] = {
                        "group_confirmed": bool(confirmed),
                        "rejected_frame_indices": sorted(set(rejected_frame_indices or [])),
                        "note": note,
                        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    return obs
            raise KeyError(f"Observation '{observation_id}' not found in '{jid}'")


_DEFAULT_JOB_MGR: Optional[M9JobManager] = None


def get_job_manager() -> M9JobManager:
    global _DEFAULT_JOB_MGR
    if _DEFAULT_JOB_MGR is None:
        _DEFAULT_JOB_MGR = M9JobManager()
    return _DEFAULT_JOB_MGR
