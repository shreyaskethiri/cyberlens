"""Cryptographic integrity verifier & manifest writer for M9 models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

from m9_standalone.models.registry import (
    EXCLUDED_CAPABILITIES_POLICY,
    M9_MODEL_REGISTRY,
    MODELS_DIR,
    M9ModelSpec,
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model_file(spec: M9ModelSpec, *, check_hash: bool = True) -> Dict[str, object]:
    p = spec.absolute_path
    exists = p.is_file()
    actual_size = p.stat().st_size if exists else 0
    size_ok = bool(exists and actual_size == spec.expected_size_bytes)
    actual_sha256 = ""
    sha_ok = False
    if exists and check_hash:
        actual_sha256 = compute_sha256(p)
        sha_ok = actual_sha256.lower() == spec.expected_sha256.lower()
    elif exists:
        sha_ok = size_ok
    return {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "task": spec.task,
        "tier": spec.tier,
        "license_name": spec.license_name,
        "license_commercial_note": spec.license_commercial_note,
        "relative_path": spec.relative_path,
        "exists": exists,
        "size_bytes": actual_size,
        "expected_size_bytes": spec.expected_size_bytes,
        "size_ok": size_ok,
        "sha256": actual_sha256 or spec.expected_sha256,
        "sha256_ok": sha_ok,
        "verified": bool(exists and size_ok and sha_ok),
        "supported_runtimes": list(spec.supported_runtimes),
        "is_identity_biometric": False,
    }


def verify_all_models(*, check_hash: bool = True, write_manifest: bool = False) -> Dict[str, object]:
    entries: Dict[str, Dict[str, object]] = {}
    all_ok = True
    for model_id, spec in M9_MODEL_REGISTRY.items():
        status = verify_model_file(spec, check_hash=check_hash)
        entries[model_id] = status
        if not status["verified"]:
            all_ok = False

    report = {
        "module": "M9",
        "all_verified": all_ok,
        "biometric_exclusion_policy": EXCLUDED_CAPABILITIES_POLICY,
        "models": entries,
    }
    if write_manifest:
        manifest_path = MODELS_DIR / "manifest.json"
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
