"""SHA-256 Weight Integrity Verification & Manifest Generator for M8."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Dict

from m8_standalone.core.validation import compute_file_sha256
from m8_standalone.models.registry import DICT_DIR, MANIFEST_PATH, get_model_catalog, get_model_spec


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
            "error": f"Model file missing: {p}",
        }
    sz = p.stat().st_size
    actual_sha = compute_file_sha256(p)
    if sz != spec.expected_size_bytes or actual_sha.lower() != spec.expected_sha256.lower():
        return {
            "model_id": model_id,
            "verified": False,
            "status": "HASH_OR_SIZE_MISMATCH",
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_sha,
            "expected_size_bytes": spec.expected_size_bytes,
            "actual_size_bytes": sz,
            "error": f"Integrity mismatch for {model_id}",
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


def check_supporting_assets() -> Dict[str, Any]:
    pp_keys = DICT_DIR / "ppocr_v4_keys.txt"
    ps_char = DICT_DIR / "parseq_94_charset.yaml"
    tess_path = shutil.which("tesseract") or (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()
        else None
    )
    return {
        "ppocr_v4_keys_present": pp_keys.is_file() and pp_keys.stat().st_size > 1000,
        "parseq_charset_present": ps_char.is_file(),
        "tesseract_available": tess_path is not None,
        "tesseract_path": tess_path,
    }


def verify_all_models() -> Dict[str, Dict[str, Any]]:
    return {mid: verify_model_weights(mid) for mid in get_model_catalog().keys()}


def write_manifest_json() -> None:
    cat = get_model_catalog()
    ver = verify_all_models()
    assets = check_supporting_assets()
    payload = {
        "module": "M8_AUTOMATIC_LICENSE_PLATE_RECOGNITION",
        "supporting_assets": assets,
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
