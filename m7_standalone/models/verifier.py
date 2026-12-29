"""SHA-256 weight verification & manifest generation for M7 models (fail-closed)."""

from __future__ import annotations

import json
from typing import Any, Dict

from m7_standalone.core.validation import compute_file_sha256
from m7_standalone.models.registry import MANIFEST_PATH, get_model_catalog, get_model_spec


def verify_model_weights(model_id: str) -> Dict[str, Any]:
    spec = get_model_spec(model_id)
    p = spec.file_path
    if not p.is_file():
        return {
            "model_id": model_id,
            "verified": False,
            "status": "MISSING",
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": None,
            "expected_size_bytes": spec.expected_size_bytes,
            "actual_size_bytes": 0,
            "error": f"Model weights file missing: {p}",
        }
    sz = p.stat().st_size
    if sz <= 0:
        return {
            "model_id": model_id,
            "verified": False,
            "status": "EMPTY",
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": None,
            "expected_size_bytes": spec.expected_size_bytes,
            "actual_size_bytes": sz,
            "error": f"Model weights file is empty: {p}",
        }
    actual_sha = compute_file_sha256(p)
    if sz != spec.expected_size_bytes:
        return {
            "model_id": model_id,
            "verified": False,
            "status": "SIZE_MISMATCH",
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_sha,
            "expected_size_bytes": spec.expected_size_bytes,
            "actual_size_bytes": sz,
            "error": f"Size mismatch for {model_id}: expected {spec.expected_size_bytes} B, got {sz} B",
        }
    if actual_sha.lower() != spec.expected_sha256.lower():
        return {
            "model_id": model_id,
            "verified": False,
            "status": "HASH_MISMATCH",
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_sha,
            "expected_size_bytes": spec.expected_size_bytes,
            "actual_size_bytes": sz,
            "error": f"SHA-256 mismatch for {model_id}: expected {spec.expected_sha256}, got {actual_sha}",
        }
    return {
        "model_id": model_id,
        "verified": True,
        "status": "VERIFIED",
        "expected_sha256": spec.expected_sha256,
        "actual_sha256": actual_sha,
        "expected_size_bytes": spec.expected_size_bytes,
        "actual_size_bytes": sz,
        "error": None,
    }


def verify_all_models() -> Dict[str, Dict[str, Any]]:
    return {mid: verify_model_weights(mid) for mid in get_model_catalog().keys()}


def write_manifest_json() -> None:
    cat = get_model_catalog()
    ver = verify_all_models()
    payload = {
        "module": "M7_OBJECT_DETECTION_AND_TRACKING",
        "models": {
            mid: {
                "filename": spec.filename,
                "license": spec.license,
                "expected_sha256": spec.expected_sha256,
                "expected_size_bytes": spec.expected_size_bytes,
                "verified": ver[mid]["verified"],
            }
            for mid, spec in cat.items()
        },
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
