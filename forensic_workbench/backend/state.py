"""Local persistent workbench state (strictly isolated in forensic_workbench/workspace/)."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from forensic_workbench.backend.config import CASES_DIR, LOGS_DIR, WORKSPACE_DIR


_LOCK = threading.Lock()
_STATE_FILE = WORKSPACE_DIR / "workbench_state.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_preferences() -> Dict[str, Any]:
    return {
        "left_panel_width": 268,
        "right_panel_width": 360,
        "bottom_panel_height": 230,
        "timeline_height": 116,
        "default_playback_fps": 25.0,
    }


def _default_context() -> Dict[str, Any]:
    return {
        "active_workspace": "evidence",
        "active_restore_tab": "visibility",
        "active_analyze_tab": "m7",
        "active_integrity_tab": "m1",
        "current_frame": 0,
        "roi": None,
        "selected_input_artifact_by_evidence": {},
        "selected_result_by_key": {},
        "left_panel_open": True,
        "right_panel_open": True,
        "bottom_panel_open": False,
        "timeline_open": True,
        "inspector_level2_open": False,
        "inspector_level3_open": False,
    }


def _default_state() -> Dict[str, Any]:
    return {
        "schema": "ps09.workbench.state.v2",
        "sessions": {},
        "active_session_id": None,
        "history": [],
        "annotations": [],
        "preferences": _default_preferences(),
        "context": _default_context(),
    }


def _merge_defaults(state: Dict[str, Any]) -> Dict[str, Any]:
    base = _default_state()
    for k, v in base.items():
        if k not in state or state[k] is None:
            state[k] = v
    prefs = _default_preferences()
    if isinstance(state.get("preferences"), dict):
        prefs.update(state["preferences"])
    state["preferences"] = prefs
    ctx = _default_context()
    if isinstance(state.get("context"), dict):
        ctx.update(state["context"])
    state["context"] = ctx
    return state


def load_state() -> Dict[str, Any]:
    with _LOCK:
        if not _STATE_FILE.exists():
            state = _default_state()
            _write_state_unlocked(state)
            return state
        try:
            loaded = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
            return _merge_defaults(loaded)
        except Exception:
            state = _default_state()
            _write_state_unlocked(state)
            return state


def _write_state_unlocked(state: Dict[str, Any]) -> None:
    import time
    tmp = _STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    for attempt in range(25):
        try:
            tmp.replace(_STATE_FILE)
            return
        except PermissionError:
            if attempt == 24:
                raise
            time.sleep(0.02)


def save_state(state: Dict[str, Any]) -> None:
    with _LOCK:
        _write_state_unlocked(state)


def create_session(session_name: str, case_label: Optional[str] = None, notes: str = "") -> Dict[str, Any]:
    state = load_state()
    sid = f"WB-SESS-{uuid.uuid4().hex[:8].upper()}"
    session_dir = CASES_DIR / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "session_id": sid,
        "session_name": session_name.strip(),
        "case_label": (case_label or session_name).strip(),
        "notes": notes or "",
        "created_utc": _utc_now(),
        "status": "ACTIVE_DEMO_SESSION",
        "evidence_items": [],
        "active_evidence_id": None,
    }
    state["sessions"][sid] = record
    state["active_session_id"] = sid
    save_state(state)
    return record


def add_evidence_to_session(session_id: str, evidence_record: Dict[str, Any]) -> Dict[str, Any]:
    state = load_state()
    sess = state["sessions"].get(session_id)
    if not sess:
        raise KeyError(f"Workbench session '{session_id}' not found")
    # Avoid duplicate file_path within the same session; update instead if re-imported
    existing_idx = next(
        (i for i, item in enumerate(sess["evidence_items"]) if item["source_path"] == evidence_record["source_path"]),
        None,
    )
    if existing_idx is not None:
        sess["evidence_items"][existing_idx] = evidence_record
    else:
        sess["evidence_items"].append(evidence_record)
    sess["active_evidence_id"] = evidence_record["evidence_id"]
    state["active_session_id"] = session_id
    save_state(state)
    return evidence_record


def select_active_evidence(session_id: str, evidence_id: str) -> Dict[str, Any]:
    state = load_state()
    sess = state["sessions"].get(session_id)
    if not sess:
        raise KeyError(f"Workbench session '{session_id}' not found")
    ev = next((item for item in sess["evidence_items"] if item["evidence_id"] == evidence_id), None)
    if not ev:
        raise KeyError(f"Evidence '{evidence_id}' not found in session '{session_id}'")
    sess["active_evidence_id"] = evidence_id
    state["active_session_id"] = session_id
    save_state(state)
    return ev


def get_evidence(session_id: str, evidence_id: str) -> Dict[str, Any]:
    state = load_state()
    sess = state["sessions"].get(session_id)
    if not sess:
        raise KeyError(f"Workbench session '{session_id}' not found")
    ev = next((item for item in sess["evidence_items"] if item["evidence_id"] == evidence_id), None)
    if not ev:
        raise KeyError(f"Evidence '{evidence_id}' not found in session '{session_id}'")
    return ev


def append_history_entry(
    *,
    module: str,
    operation: str,
    status: str,
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
    duration_ms: float = 0.0,
    parameters: Optional[Dict[str, Any]] = None,
    inputs: Optional[Dict[str, Any]] = None,
    outputs: Optional[Dict[str, Any]] = None,
    artifacts: Optional[List[Dict[str, Any]]] = None,
    warnings: Optional[List[str]] = None,
    logs: Optional[List[str]] = None,
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
) -> Dict[str, Any]:
    entry_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    entry = {
        "run_id": entry_id,
        "timestamp_utc": _utc_now(),
        "module": module,
        "operation": operation,
        "status": status,
        "session_id": session_id,
        "evidence_id": evidence_id,
        "duration_ms": round(duration_ms, 2),
        "parameters": parameters or {},
        "inputs": inputs or {},
        "outputs": outputs or {},
        "artifacts": artifacts or [],
        "warnings": warnings or [],
        "logs": logs or [],
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": exit_code,
    }
    log_path = LOGS_DIR / f"{entry_id}.json"
    log_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")

    state = load_state()
    state["history"].insert(0, entry)
    state["history"] = state["history"][:200]
    save_state(state)
    return entry


def add_annotation(
    *,
    session_id: str,
    evidence_id: str,
    frame_index: int,
    note: str,
    author: str,
) -> Dict[str, Any]:
    state = load_state()
    record = {
        "annotation_id": f"ANN-{uuid.uuid4().hex[:8].upper()}",
        "session_id": session_id,
        "evidence_id": evidence_id,
        "frame_index": frame_index,
        "note": note.strip(),
        "author": author.strip(),
        "created_utc": _utc_now(),
        "storage_note": "Stored locally in workbench workspace; separate from original evidence.",
    }
    state["annotations"].insert(0, record)
    save_state(state)
    return record


def list_annotations(
    *,
    session_id: Optional[str] = None,
    evidence_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    state = load_state()
    items = list(state.get("annotations") or [])
    if session_id:
        items = [a for a in items if a.get("session_id") == session_id]
    if evidence_id:
        items = [a for a in items if a.get("evidence_id") == evidence_id]
    return items


def delete_annotation(annotation_id: str) -> bool:
    with _LOCK:
        state = json.loads(_STATE_FILE.read_text(encoding="utf-8")) if _STATE_FILE.exists() else _default_state()
        anns = list(state.get("annotations") or [])
        filtered = [a for a in anns if a.get("annotation_id") != annotation_id]
        if len(filtered) == len(anns):
            return False
        state["annotations"] = filtered
        _write_state_unlocked(state)
        return True


def get_context() -> Dict[str, Any]:
    state = load_state()
    return {
        "active_session_id": state.get("active_session_id"),
        "context": state.get("context") or _default_context(),
        "preferences": state.get("preferences") or _default_preferences(),
    }


def update_context(patch: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        if not _STATE_FILE.exists():
            state = _default_state()
        else:
            try:
                state = _merge_defaults(json.loads(_STATE_FILE.read_text(encoding="utf-8")))
            except Exception:
                state = _default_state()
        ctx = state["context"]
        for k, v in patch.items():
            if k in ctx or k in (
                "active_workspace", "active_restore_tab", "active_analyze_tab",
                "active_integrity_tab", "current_frame", "roi",
                "selected_input_artifact_by_evidence", "selected_result_by_key",
                "left_panel_open", "right_panel_open", "bottom_panel_open",
                "timeline_open", "inspector_level2_open", "inspector_level3_open",
            ):
                if isinstance(v, dict) and isinstance(ctx.get(k), dict):
                    ctx[k].update(v)
                else:
                    ctx[k] = v
        if "active_session_id" in patch and patch["active_session_id"] in state.get("sessions", {}):
            state["active_session_id"] = patch["active_session_id"]
        _write_state_unlocked(state)
        return {
            "active_session_id": state.get("active_session_id"),
            "context": state["context"],
            "preferences": state["preferences"],
        }
