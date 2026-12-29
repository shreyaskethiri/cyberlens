"""M9 Model Verification, Licensing & Strict Non-Biometric Exclusion Policy Tests."""

from __future__ import annotations

from pathlib import Path
import re

from m9_standalone.models import EXCLUDED_CAPABILITIES_POLICY, M9_MODEL_REGISTRY, verify_all_models


M9_ROOT = Path(__file__).resolve().parents[1]


def test_all_models_present_and_sha256_verified():
    rep = verify_all_models(check_hash=True, write_manifest=False)
    assert rep["all_verified"] is True
    assert set(rep["models"].keys()) == {"yunet_2023mar", "scrfd_500m_bn", "gfpgan_v1_4", "codeformer_v0_1"}
    for spec in M9_MODEL_REGISTRY.values():
        assert spec.is_identity_biometric is False
        assert rep["models"][spec.model_id]["verified"] is True


def test_model_licenses_explicitly_documented():
    assert M9_MODEL_REGISTRY["yunet_2023mar"].license_name == "MIT"
    assert M9_MODEL_REGISTRY["scrfd_500m_bn"].license_name == "Apache-2.0"
    assert M9_MODEL_REGISTRY["gfpgan_v1_4"].license_name == "Apache-2.0"
    assert "NTU S-Lab" in M9_MODEL_REGISTRY["codeformer_v0_1"].license_name


def test_zero_biometric_recognition_code_policy():
    assert "facial_identity_recognition" in EXCLUDED_CAPABILITIES_POLICY
    assert "demographic_profiling" in EXCLUDED_CAPABILITIES_POLICY

    forbidden = [r"\bfacenet\b", r"\binsightface\b", r"\bdeepface\b", r"\bface_recognition\b", r"\bw600k\b", r"\bglintr100\b"]
    for pyfile in M9_ROOT.rglob("*.py"):
        if "tests" in pyfile.parts or "models" in pyfile.parts:
            continue
        txt = pyfile.read_text(encoding="utf-8", errors="ignore").lower()
        for pat in forbidden:
            assert not re.search(pat, txt), f"Forbidden biometric dependency matched {pat} in {pyfile}"
