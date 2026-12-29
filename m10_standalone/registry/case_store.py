"""SQLite-backed M10 Case, Camera, Recording, Clock, Topology, Track, Review & Job Store.

Design guarantees:
- Read-only towards original recordings (`delete_camera` / `delete_recording` never deletes files on disk).
- Thread-safe per-connection SQLite WAL transactions for concurrent HTTP reads + background worker jobs.
- Append-only `review_history` table preserving `previous_status` and full investigator audit trail.
- Explicit `config_fingerprint` tracking on embeddings, FAISS artifacts, candidates, and pipeline runs.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from m10_standalone.clock.synchronizer import (
    epoch_to_iso,
    fit_clock_offset_and_drift,
    iso_to_epoch,
    probe_video_metadata_and_pts,
)
from m10_standalone.core.types import (
    CameraRecord,
    CameraTopologyEdge,
    CandidateAssociation,
    ClockOffsetConfig,
    InvestigatorReviewRecord,
    LocalVehicleTrackRecord,
    M10CaseRecord,
    M10PersonBookmark,
    RecordingRecord,
    ReviewDecision,
    SyncAnchorRecord,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


DEFAULT_M10_DB_PATH = Path(__file__).resolve().parent.parent / "workspace" / "m10_cases.db"


class M10CaseStore:
    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_M10_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    reference_mode TEXT DEFAULT 'utc',
                    active_profile TEXT DEFAULT 'balanced',
                    active_model_id TEXT DEFAULT 'osnet_ain_x1_0_vehicle_reid',
                    metadata_json TEXT DEFAULT '{}',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    location_label TEXT DEFAULT '',
                    zone TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    fps_nominal REAL,
                    resolution TEXT,
                    clock_config_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recordings (
                    recording_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
                    record_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_anchors (
                    anchor_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
                    recording_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    recorded_time_s REAL NOT NULL,
                    reference_time_s REAL NOT NULL,
                    note TEXT DEFAULT '',
                    residual_error_ms REAL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS topology_edges (
                    edge_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    from_camera_id TEXT NOT NULL,
                    to_camera_id TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vehicle_tracks (
                    global_track_uid TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL,
                    recording_id TEXT NOT NULL,
                    local_track_id INTEGER NOT NULL,
                    record_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vehicle_embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    global_track_uid TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    observation_id TEXT,
                    vector_blob BLOB NOT NULL,
                    record_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidate_associations (
                    candidate_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    query_global_track_uid TEXT NOT NULL,
                    target_global_track_uid TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_history (
                    review_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    candidate_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    previous_status TEXT NOT NULL,
                    status TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    evidence_checked_json TEXT DEFAULT '[]',
                    reviewed_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS person_bookmarks (
                    bookmark_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    camera_id TEXT NOT NULL,
                    recording_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    run_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    config_fingerprint TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_pct INTEGER DEFAULT 0,
                    stage TEXT DEFAULT 'queued',
                    message TEXT DEFAULT '',
                    cancel_requested INTEGER DEFAULT 0,
                    result_json TEXT,
                    error TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Cases
    # ------------------------------------------------------------------
    def create_case(
        self,
        name: str,
        description: str = "",
        reference_mode: str = "utc",
        case_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> M10CaseRecord:
        cid = case_id or f"case_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        meta_json = json.dumps(metadata or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (case_id, name, description, reference_mode, metadata_json, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, name, description, reference_mode, meta_json, now, now),
            )
        return self.get_case(cid)  # type: ignore[return-value]

    def get_or_create_case(self, case_id: str, name: Optional[str] = None) -> M10CaseRecord:
        existing = self.get_case(case_id)
        if existing is not None:
            return existing
        return self.create_case(name=name or f"Case {case_id}", case_id=case_id)

    def get_case(self, case_id: str) -> Optional[M10CaseRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            return M10CaseRecord(
                case_id=row["case_id"],
                name=row["name"],
                description=row["description"] or "",
                reference_mode=row["reference_mode"] or "utc",
                active_profile=row["active_profile"] or "balanced",
                active_model_id=row["active_model_id"] or "osnet_ain_x1_0_vehicle_reid",
                created_at_utc=row["created_at_utc"],
                updated_at_utc=row["updated_at_utc"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )

    def list_cases(self) -> List[M10CaseRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM cases ORDER BY updated_at_utc DESC").fetchall()
        return [
            M10CaseRecord(
                case_id=r["case_id"],
                name=r["name"],
                description=r["description"] or "",
                reference_mode=r["reference_mode"] or "utc",
                active_profile=r["active_profile"] or "balanced",
                active_model_id=r["active_model_id"] or "osnet_ain_x1_0_vehicle_reid",
                created_at_utc=r["created_at_utc"],
                updated_at_utc=r["updated_at_utc"],
                metadata=json.loads(r["metadata_json"] or "{}"),
            )
            for r in rows
        ]

    def update_case_settings(
        self,
        case_id: str,
        active_profile: Optional[str] = None,
        active_model_id: Optional[str] = None,
        reference_mode: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Optional[M10CaseRecord]:
        case = self.get_case(case_id)
        if not case:
            return None
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE cases
                SET active_profile = COALESCE(?, active_profile),
                    active_model_id = COALESCE(?, active_model_id),
                    reference_mode = COALESCE(?, reference_mode),
                    name = COALESCE(?, name),
                    updated_at_utc = ?
                WHERE case_id = ?
                """,
                (active_profile, active_model_id, reference_mode, name, now, case_id),
            )
        return self.get_case(case_id)

    # ------------------------------------------------------------------
    # Cameras & Recordings (Original Files Always Untouched)
    # ------------------------------------------------------------------
    def add_camera(
        self,
        case_id: str,
        name: str,
        camera_id: Optional[str] = None,
        location_label: str = "",
        zone: str = "",
        notes: str = "",
        fps_nominal: Optional[float] = None,
        resolution: Optional[str] = None,
        clock_config: Optional[ClockOffsetConfig] = None,
    ) -> CameraRecord:
        self.get_or_create_case(case_id)
        cam_id = camera_id or f"cam_{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        clock = clock_config or ClockOffsetConfig()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cameras (camera_id, case_id, name, location_label, zone, notes, fps_nominal, resolution, clock_config_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    name=excluded.name,
                    location_label=excluded.location_label,
                    zone=excluded.zone,
                    notes=excluded.notes,
                    fps_nominal=COALESCE(excluded.fps_nominal, cameras.fps_nominal),
                    resolution=COALESCE(excluded.resolution, cameras.resolution),
                    clock_config_json=excluded.clock_config_json
                """,
                (cam_id, case_id, name, location_label, zone, notes, fps_nominal, resolution, clock.model_dump_json(), now),
            )
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (now, case_id))
        return self.get_camera(cam_id)  # type: ignore[return-value]

    def get_camera(self, camera_id: str) -> Optional[CameraRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
            if row is None:
                return None
            rec_rows = conn.execute(
                "SELECT record_json FROM recordings WHERE camera_id = ? ORDER BY created_at_utc ASC",
                (camera_id,),
            ).fetchall()
        rec_ids = [json.loads(r["record_json"])["recording_id"] for r in rec_rows]
        return CameraRecord(
            camera_id=row["camera_id"],
            case_id=row["case_id"],
            name=row["name"],
            location_label=row["location_label"] or "",
            zone=row["zone"] or "",
            notes=row["notes"] or "",
            fps_nominal=row["fps_nominal"],
            resolution=row["resolution"],
            clock_config=ClockOffsetConfig.model_validate_json(row["clock_config_json"]),
            recording_ids=rec_ids,
            created_at_utc=row["created_at_utc"],
        )

    def list_cameras(self, case_id: str) -> List[CameraRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT camera_id FROM cameras WHERE case_id = ? ORDER BY created_at_utc ASC",
                (case_id,),
            ).fetchall()
        return [c for c in (self.get_camera(r["camera_id"]) for r in rows) if c is not None]

    def update_camera_clock(self, camera_id: str, clock_config: ClockOffsetConfig) -> Optional[CameraRecord]:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT case_id FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE cameras SET clock_config_json = ? WHERE camera_id = ?",
                (clock_config.model_dump_json(), camera_id),
            )
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (now, row["case_id"]))
        return self.get_camera(camera_id)

    def remove_camera(self, camera_id: str) -> bool:
        """Removes camera & its DB references without touching any source video files on disk."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT case_id FROM cameras WHERE camera_id = ?", (camera_id,)).fetchone()
            if not row:
                return False
            case_id = row["case_id"]
            conn.execute("DELETE FROM topology_edges WHERE case_id = ? AND (from_camera_id = ? OR to_camera_id = ?)", (case_id, camera_id, camera_id))
            conn.execute("DELETE FROM vehicle_tracks WHERE camera_id = ?", (camera_id,))
            conn.execute("DELETE FROM candidate_associations WHERE case_id = ? AND (query_global_track_uid NOT IN (SELECT global_track_uid FROM vehicle_tracks) OR target_global_track_uid NOT IN (SELECT global_track_uid FROM vehicle_tracks))", (case_id,))
            conn.execute("DELETE FROM cameras WHERE camera_id = ?", (camera_id,))
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (_utc_now_iso(), case_id))
        return True

    def add_recording(
        self,
        case_id: str,
        camera_id: str,
        file_path: str | Path,
        recording_id: Optional[str] = None,
        recording_start_iso: Optional[str] = None,
        source_artifact_tier: str = "evidentiary",
        workbench_evidence_id: Optional[str] = None,
        known_sha256: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RecordingRecord:
        cam = self.get_camera(camera_id)
        if not cam or cam.case_id != case_id:
            raise ValueError(f"Camera {camera_id} does not belong to case {case_id}")
        probed = probe_video_metadata_and_pts(
            video_path=file_path,
            known_sha256=known_sha256,
            known_recording_start_iso=recording_start_iso,
        )
        rid = recording_id or f"rec_{uuid.uuid4().hex[:10]}"
        rec = RecordingRecord(
            recording_id=rid,
            case_id=case_id,
            camera_id=camera_id,
            file_path=probed["file_path"],
            source_sha256=probed["source_sha256"],
            file_size_bytes=probed["file_size_bytes"],
            container=probed["container"],
            video_codec=probed["video_codec"],
            width=probed["width"],
            height=probed["height"],
            fps=probed["fps"],
            duration_seconds=probed["duration_seconds"],
            frame_count=probed["frame_count"],
            recording_start_iso=probed["recording_start_iso"],
            recording_start_epoch_s=probed["recording_start_epoch_s"],
            timestamp_source=probed["timestamp_source"],
            timing_uncertainty_seconds=probed["timing_uncertainty_seconds"],
            pts_timestamps_s=probed["pts_timestamps_s"],
            source_artifact_tier=source_artifact_tier,
            workbench_evidence_id=workbench_evidence_id,
            metadata=metadata or {},
        )
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO recordings (recording_id, case_id, camera_id, record_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(recording_id) DO UPDATE SET record_json=excluded.record_json
                """,
                (rid, case_id, camera_id, rec.model_dump_json(), now),
            )
            # Populate nominal camera fps/resolution if missing
            res_str = f"{rec.width}x{rec.height}" if rec.width and rec.height else None
            conn.execute(
                """
                UPDATE cameras
                SET fps_nominal = COALESCE(fps_nominal, ?),
                    resolution = COALESCE(resolution, ?)
                WHERE camera_id = ?
                """,
                (rec.fps, res_str, camera_id),
            )
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (now, case_id))
        return rec

    def get_recording(self, recording_id: str) -> Optional[RecordingRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT record_json FROM recordings WHERE recording_id = ?", (recording_id,)).fetchone()
        return RecordingRecord.model_validate_json(row["record_json"]) if row else None

    def list_recordings(self, case_id: str, camera_id: Optional[str] = None) -> List[RecordingRecord]:
        with self._lock, self._connect() as conn:
            if camera_id:
                rows = conn.execute(
                    "SELECT record_json FROM recordings WHERE case_id = ? AND camera_id = ? ORDER BY created_at_utc ASC",
                    (case_id, camera_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT record_json FROM recordings WHERE case_id = ? ORDER BY created_at_utc ASC",
                    (case_id,),
                ).fetchall()
        return [RecordingRecord.model_validate_json(r["record_json"]) for r in rows]

    def update_recording_start_time(self, recording_id: str, recording_start_iso: Optional[str]) -> Optional[RecordingRecord]:
        rec = self.get_recording(recording_id)
        if not rec:
            return None
        epoch_s = iso_to_epoch(recording_start_iso) if recording_start_iso else None
        ts_src = "manual_recording_start" if epoch_s is not None else "relative_only_no_wall_clock"
        unc = 0.25 if epoch_s is not None else 5.0
        updated = rec.model_copy(
            update={
                "recording_start_iso": epoch_to_iso(epoch_s) if epoch_s is not None else None,
                "recording_start_epoch_s": epoch_s,
                "timestamp_source": ts_src,
                "timing_uncertainty_seconds": unc,
            }
        )
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE recordings SET record_json = ? WHERE recording_id = ?", (updated.model_dump_json(), recording_id))
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (_utc_now_iso(), rec.case_id))
        return updated

    # ------------------------------------------------------------------
    # Sync Anchors
    # ------------------------------------------------------------------
    def add_sync_anchor(
        self,
        case_id: str,
        camera_id: str,
        recording_id: str,
        frame_index: int,
        recorded_time_s: float,
        reference_time_s: float,
        note: str = "",
        recompute_clock: bool = True,
    ) -> Dict[str, Any]:
        aid = f"anc_{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_anchors (anchor_id, case_id, camera_id, recording_id, frame_index, recorded_time_s, reference_time_s, note, residual_error_ms, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (aid, case_id, camera_id, recording_id, int(frame_index), float(recorded_time_s), float(reference_time_s), note, now),
            )
        anchors = self.list_sync_anchors(case_id, camera_id=camera_id)
        fit_summary: Dict[str, Any] = {}
        if recompute_clock:
            cam = self.get_camera(camera_id)
            new_cfg, updated_anchors, fit_summary = fit_clock_offset_and_drift(
                anchors,
                existing_clock=cam.clock_config if cam else None,
            )
            self.update_camera_clock(camera_id, new_cfg)
            with self._lock, self._connect() as conn:
                for ua in updated_anchors:
                    conn.execute(
                        "UPDATE sync_anchors SET residual_error_ms = ? WHERE anchor_id = ?",
                        (ua.residual_error_ms, ua.anchor_id),
                    )
            anchors = updated_anchors
        return {
            "anchor_id": aid,
            "anchors": [a.model_dump() for a in anchors],
            "fit_summary": fit_summary,
            "camera": self.get_camera(camera_id).model_dump() if self.get_camera(camera_id) else None,
        }

    def list_sync_anchors(self, case_id: str, camera_id: Optional[str] = None) -> List[SyncAnchorRecord]:
        with self._lock, self._connect() as conn:
            if camera_id:
                rows = conn.execute(
                    "SELECT * FROM sync_anchors WHERE case_id = ? AND camera_id = ? ORDER BY recorded_time_s ASC",
                    (case_id, camera_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sync_anchors WHERE case_id = ? ORDER BY recorded_time_s ASC",
                    (case_id,),
                ).fetchall()
        return [
            SyncAnchorRecord(
                anchor_id=r["anchor_id"],
                case_id=r["case_id"],
                camera_id=r["camera_id"],
                recording_id=r["recording_id"],
                frame_index=r["frame_index"],
                recorded_time_s=r["recorded_time_s"],
                reference_time_s=r["reference_time_s"],
                note=r["note"] or "",
                residual_error_ms=r["residual_error_ms"],
                created_at_utc=r["created_at_utc"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Camera Topology Graph
    # ------------------------------------------------------------------
    def upsert_topology_edge(self, edge: CameraTopologyEdge) -> CameraTopologyEdge:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO topology_edges (edge_id, case_id, from_camera_id, to_camera_id, record_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(edge_id) DO UPDATE SET
                    from_camera_id=excluded.from_camera_id,
                    to_camera_id=excluded.to_camera_id,
                    record_json=excluded.record_json
                """,
                (edge.edge_id, edge.case_id, edge.from_camera_id, edge.to_camera_id, edge.model_dump_json()),
            )
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (_utc_now_iso(), edge.case_id))
        return edge

    def list_topology_edges(self, case_id: str) -> List[CameraTopologyEdge]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT record_json FROM topology_edges WHERE case_id = ?", (case_id,)).fetchall()
        return [CameraTopologyEdge.model_validate_json(r["record_json"]) for r in rows]

    def delete_topology_edge(self, edge_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM topology_edges WHERE edge_id = ?", (edge_id,))
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Vehicle Tracks, Embeddings, Candidates
    # ------------------------------------------------------------------
    def save_vehicle_tracks(self, tracks: List[LocalVehicleTrackRecord]) -> None:
        if not tracks:
            return
        with self._lock, self._connect() as conn:
            for tr in tracks:
                conn.execute(
                    """
                    INSERT INTO vehicle_tracks (global_track_uid, case_id, camera_id, recording_id, local_track_id, record_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(global_track_uid) DO UPDATE SET record_json=excluded.record_json
                    """,
                    (tr.global_track_uid, tr.case_id, tr.camera_id, tr.recording_id, tr.local_track_id, tr.model_dump_json()),
                )

    def list_vehicle_tracks(
        self,
        case_id: str,
        camera_id: Optional[str] = None,
        recording_id: Optional[str] = None,
    ) -> List[LocalVehicleTrackRecord]:
        query = "SELECT record_json FROM vehicle_tracks WHERE case_id = ?"
        params: List[Any] = [case_id]
        if camera_id:
            query += " AND camera_id = ?"
            params.append(camera_id)
        if recording_id:
            query += " AND recording_id = ?"
            params.append(recording_id)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [LocalVehicleTrackRecord.model_validate_json(r["record_json"]) for r in rows]

    def get_vehicle_track(self, global_track_uid: str) -> Optional[LocalVehicleTrackRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT record_json FROM vehicle_tracks WHERE global_track_uid = ?", (global_track_uid,)).fetchone()
        return LocalVehicleTrackRecord.model_validate_json(row["record_json"]) if row else None

    def save_embedding(
        self,
        embedding_id: str,
        case_id: str,
        global_track_uid: str,
        model_id: str,
        model_version: str,
        model_sha256: str,
        variant: str,
        vector: np.ndarray,
        metadata: Dict[str, Any],
        observation_id: Optional[str] = None,
    ) -> None:
        vec_f32 = np.asarray(vector, dtype=np.float32).reshape(-1)
        blob = vec_f32.tobytes()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vehicle_embeddings
                (embedding_id, case_id, global_track_uid, model_id, model_version, model_sha256, variant, observation_id, vector_blob, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(embedding_id) DO UPDATE SET vector_blob=excluded.vector_blob, record_json=excluded.record_json
                """,
                (embedding_id, case_id, global_track_uid, model_id, model_version, model_sha256, variant, observation_id, blob, json.dumps(metadata)),
            )

    def load_embeddings(
        self,
        case_id: str,
        model_id: str,
        model_version: str,
        variant: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT embedding_id, global_track_uid, model_id, model_version, model_sha256, variant, observation_id, vector_blob, record_json
            FROM vehicle_embeddings
            WHERE case_id = ? AND model_id = ? AND model_version = ?
        """
        params: List[Any] = [case_id, model_id, model_version]
        if variant:
            query += " AND variant = ?"
            params.append(variant)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            vec = np.frombuffer(r["vector_blob"], dtype=np.float32).copy()
            out.append(
                {
                    "embedding_id": r["embedding_id"],
                    "global_track_uid": r["global_track_uid"],
                    "model_id": r["model_id"],
                    "model_version": r["model_version"],
                    "model_sha256": r["model_sha256"],
                    "variant": r["variant"],
                    "observation_id": r["observation_id"],
                    "vector": vec,
                    "metadata": json.loads(r["record_json"] or "{}"),
                }
            )
        return out

    def save_candidates(self, case_id: str, candidates: List[CandidateAssociation], replace_for_query: bool = True) -> None:
        if not candidates:
            return
        with self._lock, self._connect() as conn:
            if replace_for_query:
                q_uids = {c.query_global_track_uid for c in candidates}
                for qid in q_uids:
                    conn.execute(
                        "DELETE FROM candidate_associations WHERE case_id = ? AND query_global_track_uid = ?",
                        (case_id, qid),
                    )
            for cand in candidates:
                conn.execute(
                    """
                    INSERT INTO candidate_associations
                    (candidate_id, case_id, query_global_track_uid, target_global_track_uid, model_id, config_fingerprint, record_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(candidate_id) DO UPDATE SET record_json=excluded.record_json, config_fingerprint=excluded.config_fingerprint
                    """,
                    (
                        cand.candidate_id,
                        case_id,
                        cand.query_global_track_uid,
                        cand.target_global_track_uid,
                        cand.model_id,
                        cand.config_fingerprint,
                        cand.model_dump_json(),
                    ),
                )

    def list_candidates(
        self,
        case_id: str,
        query_global_track_uid: Optional[str] = None,
        review_status: Optional[str] = None,
    ) -> List[CandidateAssociation]:
        query = "SELECT record_json FROM candidate_associations WHERE case_id = ?"
        params: List[Any] = [case_id]
        if query_global_track_uid:
            query += " AND query_global_track_uid = ?"
            params.append(query_global_track_uid)
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        cands = [CandidateAssociation.model_validate_json(r["record_json"]) for r in rows]
        if review_status:
            cands = [c for c in cands if c.review_status == review_status]
        cands.sort(key=lambda c: (-c.score.final_rank_score, c.rank))
        return cands

    def get_candidate(self, candidate_id: str) -> Optional[CandidateAssociation]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT record_json FROM candidate_associations WHERE candidate_id = ?", (candidate_id,)).fetchone()
        return CandidateAssociation.model_validate_json(row["record_json"]) if row else None

    # ------------------------------------------------------------------
    # Investigator Review & Append-Only Audit History
    # ------------------------------------------------------------------
    def submit_review(
        self,
        case_id: str,
        candidate_id: str,
        status: ReviewDecision,
        reviewer_id: str = "investigator",
        note: str = "",
        evidence_checked: Optional[List[str]] = None,
    ) -> CandidateAssociation:
        cand = self.get_candidate(candidate_id)
        if not cand or cand.case_id != case_id:
            raise KeyError(f"Candidate {candidate_id} not found in case {case_id}")
        prev_status = cand.review_status
        rev = InvestigatorReviewRecord(
            review_id=f"rev_{uuid.uuid4().hex[:10]}",
            case_id=case_id,
            candidate_id=candidate_id,
            reviewer_id=reviewer_id,
            previous_status=prev_status,
            status=status,
            note=note,
            evidence_checked=evidence_checked or [],
            reviewed_at_utc=_utc_now_iso(),
        )
        updated_history = list(cand.review_history) + [rev]
        updated_cand = cand.model_copy(update={"review_status": status, "review_history": updated_history})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_history
                (review_id, case_id, candidate_id, reviewer_id, previous_status, status, note, evidence_checked_json, reviewed_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev.review_id,
                    case_id,
                    candidate_id,
                    reviewer_id,
                    prev_status,
                    status,
                    note,
                    json.dumps(rev.evidence_checked),
                    rev.reviewed_at_utc,
                ),
            )
            conn.execute(
                "UPDATE candidate_associations SET record_json = ? WHERE candidate_id = ?",
                (updated_cand.model_dump_json(), candidate_id),
            )
            conn.execute("UPDATE cases SET updated_at_utc = ? WHERE case_id = ?", (_utc_now_iso(), case_id))
        return updated_cand

    def list_review_history(self, case_id: str, candidate_id: Optional[str] = None) -> List[InvestigatorReviewRecord]:
        with self._lock, self._connect() as conn:
            if candidate_id:
                rows = conn.execute(
                    "SELECT * FROM review_history WHERE case_id = ? AND candidate_id = ? ORDER BY reviewed_at_utc DESC",
                    (case_id, candidate_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_history WHERE case_id = ? ORDER BY reviewed_at_utc DESC",
                    (case_id,),
                ).fetchall()
        return [
            InvestigatorReviewRecord(
                review_id=r["review_id"],
                case_id=r["case_id"],
                candidate_id=r["candidate_id"],
                reviewer_id=r["reviewer_id"],
                previous_status=r["previous_status"],
                status=r["status"],
                note=r["note"] or "",
                evidence_checked=json.loads(r["evidence_checked_json"] or "[]"),
                reviewed_at_utc=r["reviewed_at_utc"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Camera-Local Non-Biometric Person Bookmarks
    # ------------------------------------------------------------------
    def add_person_bookmark(self, bookmark: M10PersonBookmark) -> M10PersonBookmark:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO person_bookmarks (bookmark_id, case_id, camera_id, recording_id, frame_index, record_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bookmark_id) DO UPDATE SET record_json=excluded.record_json
                """,
                (
                    bookmark.bookmark_id,
                    bookmark.case_id,
                    bookmark.camera_id,
                    bookmark.recording_id,
                    bookmark.frame_index,
                    bookmark.model_dump_json(),
                    bookmark.created_at_utc,
                ),
            )
        return bookmark

    def list_person_bookmarks(self, case_id: str, camera_id: Optional[str] = None) -> List[M10PersonBookmark]:
        with self._lock, self._connect() as conn:
            if camera_id:
                rows = conn.execute(
                    "SELECT record_json FROM person_bookmarks WHERE case_id = ? AND camera_id = ? ORDER BY created_at_utc ASC",
                    (case_id, camera_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT record_json FROM person_bookmarks WHERE case_id = ? ORDER BY created_at_utc ASC",
                    (case_id,),
                ).fetchall()
        return [M10PersonBookmark.model_validate_json(r["record_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Pipeline Runs & Background Jobs
    # ------------------------------------------------------------------
    def get_cached_pipeline_run(self, case_id: str, config_fingerprint: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT summary_json FROM pipeline_runs
                WHERE case_id = ? AND config_fingerprint = ? AND status = 'COMPLETED'
                ORDER BY completed_at_utc DESC LIMIT 1
                """,
                (case_id, config_fingerprint),
            ).fetchone()
        return json.loads(row["summary_json"]) if row else None

    def save_pipeline_run(
        self,
        run_id: str,
        case_id: str,
        config_fingerprint: str,
        profile: str,
        model_id: str,
        status: str,
        summary: Dict[str, Any],
    ) -> None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pipeline_runs (run_id, case_id, config_fingerprint, profile, model_id, status, summary_json, created_at_utc, completed_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET status=excluded.status, summary_json=excluded.summary_json, completed_at_utc=excluded.completed_at_utc
                """,
                (run_id, case_id, config_fingerprint, profile, model_id, status, json.dumps(summary), now, now if status == "COMPLETED" else None),
            )

    def create_job(self, case_id: str, job_type: str, job_id: Optional[str] = None) -> Dict[str, Any]:
        jid = job_id or f"m10job_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, case_id, job_type, status, progress_pct, stage, message, cancel_requested, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, 'QUEUED', 0, 'queued', 'Queued', 0, ?, ?)
                """,
                (jid, case_id, job_type, now, now),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress_pct: Optional[int] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = COALESCE(?, status),
                    progress_pct = COALESCE(?, progress_pct),
                    stage = COALESCE(?, stage),
                    message = COALESCE(?, message),
                    result_json = COALESCE(?, result_json),
                    error = COALESCE(?, error),
                    updated_at_utc = ?
                WHERE job_id = ?
                """,
                (
                    status,
                    progress_pct,
                    stage,
                    message,
                    json.dumps(result) if result is not None else None,
                    error,
                    now,
                    job_id,
                ),
            )
        return self.get_job(job_id)

    def request_job_cancel(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE jobs SET cancel_requested = 1, updated_at_utc = ? WHERE job_id = ?", (_utc_now_iso(), job_id))
        return self.get_job(job_id)

    def is_job_cancelled(self, job_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return bool(row and row["cancel_requested"])

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not r:
            return None
        return {
            "job_id": r["job_id"],
            "case_id": r["case_id"],
            "job_type": r["job_type"],
            "status": r["status"],
            "progress_pct": r["progress_pct"],
            "stage": r["stage"],
            "message": r["message"],
            "cancel_requested": bool(r["cancel_requested"]),
            "result": json.loads(r["result_json"]) if r["result_json"] else None,
            "error": r["error"],
            "created_at_utc": r["created_at_utc"],
            "updated_at_utc": r["updated_at_utc"],
        }

    def list_jobs(self, case_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if case_id:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE case_id = ? ORDER BY created_at_utc DESC LIMIT ?",
                    (case_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at_utc DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "job_id": r["job_id"],
                "case_id": r["case_id"],
                "job_type": r["job_type"],
                "status": r["status"],
                "progress_pct": r["progress_pct"],
                "stage": r["stage"],
                "message": r["message"],
                "cancel_requested": bool(r["cancel_requested"]),
                "result": json.loads(r["result_json"]) if r["result_json"] else None,
                "error": r["error"],
                "created_at_utc": r["created_at_utc"],
                "updated_at_utc": r["updated_at_utc"],
            }
            for r in rows
        ]
