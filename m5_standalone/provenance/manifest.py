"""Standalone development provenance manifests & per-frame audit ledger.

Note: `authority_mode` is explicitly recorded as `STANDALONE_DEVELOPMENT` and
does NOT fabricate M2 production digital signatures or RFC 3161 timestamps.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from m5_standalone.core.types import PipelineRecipe


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class FrameLedgerWriter:
    """Streaming JSONL writer recording per-frame hashes, PTS timestamps & step counts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "w", encoding="utf-8")
        self.count = 0

    def write_record(
        self,
        *,
        frame_index: int,
        pts_us: Optional[int],
        raw_sha256: str,
        enhanced_sha256: str,
        scene_id: int,
        is_scene_cut: bool,
        effective_tier: str,
        effective_determinism: str,
        warnings: List[str],
        elapsed_ms: float,
    ) -> None:
        rec = {
            "frame_index": int(frame_index),
            "pts_us": pts_us,
            "raw_frame_sha256": raw_sha256,
            "enhanced_frame_sha256": enhanced_sha256,
            "scene_id": int(scene_id),
            "is_scene_cut": bool(is_scene_cut),
            "effective_tier": effective_tier,
            "effective_determinism": effective_determinism,
            "warnings": warnings,
            "elapsed_ms": round(elapsed_ms, 2),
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


def build_standalone_manifest(
    *,
    job_id: str,
    source_meta: Dict[str, Any],
    source_sha256_before: str,
    source_sha256_after: str,
    recipe: PipelineRecipe,
    forensic_summary: Dict[str, Any],
    ai_models_used: List[Dict[str, Any]],
    artifacts: List[Dict[str, Any]],
    temporal_summary: Dict[str, Any],
    metrics_summary: Optional[Dict[str, Any]] = None,
    ledger_info: Optional[Dict[str, Any]] = None,
    started_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble full M5 standalone provenance manifest cleanly."""
    now_utc = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": "m5_standalone_provenance_v1",
        "authority_mode": "STANDALONE_DEVELOPMENT",
        "m2_signature_present": False,
        "signature_note": "Standalone development build; M2 cryptographic sealing/RFC 3161 signing runs in integrated platform.",
        "job_id": job_id,
        "started_at_utc": started_at_utc or now_utc,
        "completed_at_utc": now_utc,
        "source_evidence": {
            **source_meta,
            "sha256_before": source_sha256_before,
            "sha256_after": source_sha256_after,
            "source_unmodified": (source_sha256_before == source_sha256_after),
        },
        "recipe": recipe.model_dump(),
        "forensic_classification": forensic_summary,
        "ai_models_used": ai_models_used,
        "temporal_consistency": temporal_summary,
        "metrics_summary": metrics_summary,
        "frame_ledger": ledger_info,
        "artifacts": artifacts,
    }
