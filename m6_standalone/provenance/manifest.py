"""Streaming forensic provenance ledger, source immutability check, and standalone manifest builder."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional

from m6_standalone.core.types import ArtifactRecord, M6PipelineRecipe, MultiFrameContributorRecord


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_source_immutability(path: Path, expected_sha256: str) -> bool:
    actual = compute_file_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"SOURCE_IMMUTABILITY_VIOLATION: File '{path}' SHA-256 changed from {expected_sha256} to {actual}."
        )
    return True


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class StreamingM6FrameLedger:
    """Append-only bounded-RAM JSONL writer recording every restored frame's PSF, scale & verdict."""

    def __init__(self, jsonl_path: Path) -> None:
        self.path = Path(jsonl_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.frame_count = 0

    def append(
        self,
        *,
        frame_index: int,
        source_pts_us: Optional[int],
        output_pts_us: Optional[int],
        effective_tier: str,
        effective_determinism: str,
        scale_factor: float,
        verdict: str,
        contributors_accepted: int,
        warnings: List[str],
        psf_model: Optional[str] = None,
        psf_sigma: Optional[float] = None,
        residual_rms: Optional[float] = None,
        bootstrap_mean_std: Optional[float] = None,
    ) -> None:
        rec = {
            "frame_index": int(frame_index),
            "source_pts_us": source_pts_us,
            "output_pts_us": output_pts_us,
            "effective_tier": effective_tier,
            "effective_determinism": effective_determinism,
            "scale_factor": round(float(scale_factor), 3),
            "consistency_verdict": verdict,
            "contributors_accepted": int(contributors_accepted),
            "psf_model": psf_model,
            "psf_sigma": psf_sigma,
            "residual_rms": residual_rms,
            "bootstrap_mean_std": bootstrap_mean_std,
            "warnings": warnings,
        }
        self._fh.write(json.dumps(rec) + "\n")
        self.frame_count += 1
        if (self.frame_count % 25) == 0:
            self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()


def build_m6_manifest(
    *,
    job_id: str,
    case_id: Optional[str],
    evidence_id: Optional[str],
    input_meta: Dict[str, Any],
    input_sha256_before: str,
    input_sha256_after: str,
    recipe: M6PipelineRecipe,
    step_records: List[Dict[str, Any]],
    effective_tier: str,
    effective_determinism: str,
    effective_provenance: str,
    scale_factor: float,
    output_dimensions: Dict[str, int],
    execution_mode: str,
    processed_frames: int,
    ai_models_used: List[Dict[str, Any]],
    blur_kernel_used: Optional[Dict[str, Any]],
    contributor_records: List[Dict[str, Any]],
    artifacts: List[ArtifactRecord],
    metrics_summary: Dict[str, Any],
    warnings: List[str],
    watermark_applied: bool,
    frame_ledger_relpath: Optional[str] = None,
    elapsed_sec: float = 0.0,
) -> Dict[str, Any]:
    """Build complete forensic M6 manifest clearly scoped as STANDALONE_DEVELOPMENT."""
    source_unmodified = input_sha256_before.lower() == input_sha256_after.lower()
    return {
        "schema_version": "m6.manifest.v1",
        "module": "M6_DETAIL_RESTORATION",
        "operating_mode": "STANDALONE_DEVELOPMENT",
        "integration_note": (
            "Executed via standalone M6 testing workbench. In full PS-09 M1-M12 integration, M6 runs after "
            "M1 ingestion, M2 verification, M4 motion/reliability/validity-masks, and M5 photometric restoration."
        ),
        "created_at_utc": _utc_now_iso(),
        "job_id": job_id,
        "case_id": case_id,
        "evidence_id": evidence_id,
        "execution_mode": execution_mode,
        "processed_frames": processed_frames,
        "elapsed_sec": round(float(elapsed_sec), 3),
        "effective_tier": effective_tier,
        "lead_non_evidentiary_notice": (
            "THIS JOB INCLUDES Tier=LEAD / GENERATIVE AI OR SINGLE-IMAGE HALLUCINABLE ENHANCEMENT — NOT ADMISSIBLE AS PRIMARY EVIDENCE."
            if effective_tier == "lead"
            else "Evidentiary tier: deterministic / multi-frame observation-grounded restoration only."
        ),
        "effective_determinism": effective_determinism,
        "effective_provenance": effective_provenance,
        "scale_factor": round(float(scale_factor), 3),
        "output_dimensions": output_dimensions,
        "watermark_applied": bool(watermark_applied),
        "input": {
            "meta": input_meta,
            "sha256_before": input_sha256_before,
            "sha256_after": input_sha256_after,
            "source_file_unmodified": source_unmodified,
        },
        "recipe": recipe.model_dump(),
        "executed_steps": step_records,
        "blur_kernel_used": blur_kernel_used,
        "ai_models_used": ai_models_used,
        "multiframe_contributors": contributor_records,
        "metrics_summary": metrics_summary,
        "warnings": list(dict.fromkeys(warnings)),
        "frame_ledger_relpath": frame_ledger_relpath,
        "artifacts": [a.model_dump() for a in artifacts],
        "host_environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
    }
