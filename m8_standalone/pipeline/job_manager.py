"""Background ALPR Video Job Manager for M8."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import uuid

from m8_standalone.core.types import M8AnalysisConfig, OperatorReviewRecord
from m8_standalone.video.processor import M8AlprVideoRunner


class M8JobManager:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root)
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel: Dict[str, threading.Event] = {}
        self._runner = M8AlprVideoRunner()

    def submit_job(
        self,
        *,
        source_path: str,
        config: M8AnalysisConfig,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        export_formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        jid = f"m8_{uuid.uuid4().hex[:12]}"
        out_dir = self.workspace_root / "jobs" / jid
        out_dir.mkdir(parents=True, exist_ok=True)
        ev = threading.Event()
        rec: Dict[str, Any] = {
            "job_id": jid,
            "status": "queued",
            "source_path": str(source_path),
            "output_dir": str(out_dir),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "progress": {"frames_done": 0, "frames_total": 0, "progress_pct": 0.0, "fps": 0.0},
            "error": None,
            "result": None,
        }
        with self._lock:
            self._jobs[jid] = rec
            self._cancel[jid] = ev

        def _run() -> None:
            with self._lock:
                self._jobs[jid]["status"] = "running"

            def _cb(prog: Dict[str, Any]) -> None:
                with self._lock:
                    if jid in self._jobs:
                        self._jobs[jid]["progress"] = prog

            try:
                res = self._runner.process_video(
                    job_id=jid,
                    source_path=source_path,
                    output_dir=out_dir,
                    cfg=config,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    export_formats=export_formats or ["h264_mp4"],
                    cancel_event=ev,
                    progress_cb=_cb,
                )
                with self._lock:
                    self._jobs[jid]["status"] = "cancelled" if ev.is_set() else "completed"
                    self._jobs[jid]["result"] = res
            except Exception as exc:
                with self._lock:
                    self._jobs[jid]["status"] = "failed"
                    self._jobs[jid]["error"] = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=_run, name=f"m8-{jid}", daemon=True).start()
        return self.get_summary(jid)  # type: ignore[return-value]

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._cancel.get(job_id)
            if ev:
                ev.set()
            j = self._jobs.get(job_id)
            if j and j["status"] in ("queued", "running"):
                j["status"] = "cancelling"
        return self.get_summary(job_id)

    def get_summary(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return None
            out = {
                "job_id": j["job_id"],
                "status": j["status"],
                "source_path": j["source_path"],
                "output_dir": j["output_dir"],
                "progress": dict(j["progress"]),
                "error": j["error"],
            }
            if j["result"] is not None:
                out["summary"] = j["result"].get("summary")
                out["artifacts"] = j["result"].get("artifacts")
            return out

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.get("result") if j else None

    def save_operator_review(
        self,
        job_id: str,
        plate_observation_id: str,
        *,
        edited_text: Optional[str],
        review_note: Optional[str],
        human_confirmed: bool,
        reviewer_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist human review/override strictly separately from machine OCR output."""
        with self._lock:
            j = self._jobs.get(job_id)
            if not j or not j.get("result"):
                return None
            rev = OperatorReviewRecord(
                human_confirmed=human_confirmed,
                edited_text=edited_text,
                review_note=review_note,
                reviewer_id=reviewer_id,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
            ).model_dump()
            for obs in j["result"].get("observations", []):
                if obs.get("plate_observation_id") == plate_observation_id:
                    obs["operator_review"] = rev
                    return obs
            return None


_DEFAULT_M8_JM: Optional[M8JobManager] = None


def get_job_manager(root: Optional[Path] = None) -> M8JobManager:
    global _DEFAULT_M8_JM
    if _DEFAULT_M8_JM is None:
        r = Path(root) if root else Path(__file__).resolve().parent.parent / "runtime_workspace"
        _DEFAULT_M8_JM = M8JobManager(r)
    return _DEFAULT_M8_JM
