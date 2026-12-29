"""Streaming Per-Frame Audit Ledger & Provenance Manifest Builder for M7."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from m7_standalone.core.types import M7AnalysisConfig
from m7_standalone.core.validation import compute_file_sha256


class M7FrameLedgerWriter:
    """Records every frame examined OR intentionally skipped (`sample_stride`) with exact timing & hashes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "w", encoding="utf-8")
        self.count = 0

    def write_record(
        self,
        *,
        frame_index: int,
        pts_us: Optional[int],
        examined: bool,
        skip_reason: Optional[str],
        raw_frame_sha256: str,
        detections_count: int,
        observed_tracks_count: int,
        predicted_only_tracks_count: int,
        motion_regions_count: int,
        scene_id: int,
        is_scene_cut: bool,
        elapsed_ms: float,
    ) -> None:
        rec = {
            "frame_index": int(frame_index),
            "pts_us": pts_us,
            "examined": bool(examined),
            "skip_reason": skip_reason,
            "raw_frame_sha256": raw_frame_sha256,
            "detections_count": int(detections_count),
            "observed_tracks_count": int(observed_tracks_count),
            "predicted_only_tracks_count": int(predicted_only_tracks_count),
            "motion_regions_count": int(motion_regions_count),
            "scene_id": int(scene_id),
            "is_scene_cut": bool(is_scene_cut),
            "elapsed_ms": round(float(elapsed_ms), 2),
        }
        self._fp.write(json.dumps(rec) + "\n")
        self.count += 1

    def close(self) -> Dict[str, Any]:
        self._fp.close()
        return {
            "path": str(self.path),
            "record_count": self.count,
            "sha256": compute_file_sha256(self.path),
            "size_bytes": self.path.stat().st_size,
        }


def build_m7_manifest(
    *,
    job_id: str,
    source_meta: Dict[str, Any],
    source_sha256_before: str,
    source_sha256_after: str,
    config: M7AnalysisConfig,
    models_used: List[Dict[str, Any]],
    coverage_summary: Dict[str, Any],
    stage_timings_summary: Dict[str, Any],
    summary_stats: Dict[str, Any],
    ledger_info: Dict[str, Any],
    artifacts: List[Dict[str, Any]],
    started_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": "m7_standalone_provenance_v1",
        "authority_mode": "STANDALONE_DEVELOPMENT",
        "m2_signature_present": False,
        "signature_note": "Standalone development build; M2 cryptographic sealing/RFC 3161 signing attaches during integration.",
        "job_id": job_id,
        "started_at_utc": started_at_utc or now_utc,
        "completed_at_utc": now_utc,
        "source_evidence": {
            **source_meta,
            "sha256_before": source_sha256_before,
            "sha256_after": source_sha256_after,
            "source_unmodified": source_sha256_before == source_sha256_after,
        },
        "configuration": config.model_dump(),
        "models_used": models_used,
        "frame_coverage": coverage_summary,
        "stage_timings_ms": stage_timings_summary,
        "analysis_summary": summary_stats,
        "frame_ledger": ledger_info,
        "artifacts": artifacts,
        "forensic_notices": [
            "Detections and tracker predictions are automated analysis outputs (D1/D0) and require investigator confirmation.",
            "Predicted Kalman locations (is_predicted=True) are stored distinctly from actual observed detections.",
            "All track IDs are recording-local and job-local only; no cross-camera or biometric identity tracking is performed.",
        ],
    }
