"""Per-Frame Audit Ledger & Standalone Development Provenance Builder for M9."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from m9_standalone.core.types import M9AnalysisConfig
from m9_standalone.core.validation import compute_file_sha256


class M9FrameLedgerWriter:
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
        faces_detected: int,
        lead_outputs_generated: int,
        elapsed_ms: float,
    ) -> None:
        rec = {
            "frame_index": int(frame_index),
            "pts_us": pts_us,
            "examined": bool(examined),
            "skip_reason": skip_reason,
            "raw_frame_sha256": raw_frame_sha256,
            "faces_detected": int(faces_detected),
            "lead_outputs_generated": int(lead_outputs_generated),
            "elapsed_ms": round(float(elapsed_ms), 2),
        }
        self._fp.write(json.dumps(rec) + "\n")
        self.count += 1

    def close(self) -> Dict[str, Any]:
        if not self._fp.closed:
            self._fp.close()
        return {
            "path": str(self.path),
            "record_count": self.count,
            "size_bytes": self.path.stat().st_size if self.path.is_file() else 0,
            "sha256": compute_file_sha256(self.path) if self.path.is_file() else "",
        }


def build_m9_manifest(
    *,
    job_id: str,
    source_meta: Dict[str, Any],
    sha_before: str,
    sha_after: str,
    config: M9AnalysisConfig,
    models_used: List[Dict[str, Any]],
    coverage: Dict[str, Any],
    summary: Dict[str, Any],
    stage_timings_ms: Dict[str, Any],
    ledger_info: Dict[str, Any],
    artifacts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": "m9_standalone_provenance_v1",
        "authority_mode": "STANDALONE_DEVELOPMENT",
        "m2_signature_present": False,
        "biometric_identity_enabled": False,
        "provenance_notice": "Standalone development provenance without M2 cryptographic seal; never used for biometric identification.",
        "job_id": job_id,
        "completed_at_utc": now_utc,
        "source_evidence": {
            **source_meta,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "source_unmodified": sha_before == sha_after,
        },
        "configuration": config.model_dump(),
        "models_used": models_used,
        "frame_coverage": coverage,
        "summary": summary,
        "stage_timings_ms": stage_timings_ms,
        "ledger": ledger_info,
        "artifacts": artifacts,
    }
