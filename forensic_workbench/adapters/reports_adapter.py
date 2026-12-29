"""Read-only report reader and protected-baseline SHA-256 preservation verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from forensic_workbench.backend.config import M4_REPORTS_DIR, PROJECT_ROOT, REPORTS_DIR, WORKBENCH_ROOT


_BASELINE_FILE = WORKBENCH_ROOT / "docs" / "PROTECTED_BASELINE_SHA256.json"
_CURRENT_OVERRIDES = WORKBENCH_ROOT / "docs" / "PROTECTED_BASELINE_CURRENT_OVERRIDES.json"
_CONCURRENT_M4_PREFIXES = (
    "m4_standalone/",
    "reports/m4_standalone/",
    "tests/m4_standalone/",
    "docs/m4/",
)


_EXCLUDED_DISTRIBUTION_PREFIXES = (
    "verification_workspace/",
    "reports/",
    "m4_datasets/",
    "vendor_samples/",
    "storage/",
    "cctv_forensics/tests/fixtures/",
    "tests/m4_standalone/fixtures/",
    "docs/evidence/",
    "tests/fixtures/rfc3161/",
)

_EXCLUDED_DISTRIBUTION_EXACT = frozenset({
    "BLOCKERS.md",
    "EXIT_GATES.md",
    "Dockerfile",
    "docker-compose.yml",
    "requirements-pinned.txt",
    "docs/AUDIT_REMEDIATION_PLAN.md",
    "docs/IMPLEMENTATION_STATUS.md",
    "docs/REMEDIATION_GAP_MATRIX.md",
    "tests/test_end_to_end_verification.py",
    "tests/test_replay_container.py",
    "tests/test_security_controls.py",
    "tests/test_smoke_pipeline.py",
})


def _is_distribution_excluded(norm_rel: str) -> bool:
    if norm_rel in _EXCLUDED_DISTRIBUTION_EXACT or norm_rel.startswith(_EXCLUDED_DISTRIBUTION_PREFIXES):
        return True
    if norm_rel.startswith("cctv_forensics/") and not Path(PROJECT_ROOT / norm_rel).suffix == ".py":
        return True
    return False


def list_verification_reports() -> List[Dict[str, Any]]:
    candidates: List[tuple[str, Path]] = [
        ("Workbench Implementation Report", WORKBENCH_ROOT / "docs" / "WORKBENCH_IMPLEMENTATION_REPORT.md"),
        ("Workbench Capability Inventory", WORKBENCH_ROOT / "docs" / "CAPABILITY_INVENTORY.md"),
        ("M1–M9 Integrated Contract", PROJECT_ROOT / "docs" / "M1_M9_INTEGRATED_CONTRACT.md"),
        ("M1–M9 Startup Guide", PROJECT_ROOT / "docs" / "M1_M9_STARTUP_GUIDE.md"),
        ("System Architecture", PROJECT_ROOT / "cctv_forensics" / "docs" / "ARCHITECTURE.md"),
        ("Known Limitations & Disclosures", PROJECT_ROOT / "KNOWN_LIMITATIONS.md"),
        ("System Requirements", PROJECT_ROOT / "SYSTEM_REQUIREMENTS.md"),
        ("PS-09 Problem Statement", PROJECT_ROOT / "PS-09_Problem_Statement.md"),
        ("Authoritative Verdict Precedence", PROJECT_ROOT / "docs" / "VERDICTS.md"),
        ("M1-M3 Security Acceptance", REPORTS_DIR / "M1_M2_M3_COMPREHENSIVE_SECURITY_ACCEPTANCE.md"),
        ("M1-M3 Remaining Gates", REPORTS_DIR / "M1_M2_M3_REMAINING_GATES.md"),
        ("B-06 Implementation Report", REPORTS_DIR / "B06_IMPLEMENTATION_REPORT.md"),
        ("B-06 Remaining Gaps", REPORTS_DIR / "B06_REMAINING_GAPS.md"),
        ("B-04 Audit Report", REPORTS_DIR / "B04_INDEPENDENT_AUDIT_REPORT.md"),
        ("M4 P0 Verification", M4_REPORTS_DIR / "M4_P0_VERIFICATION.md"),
        ("M4 P1 Verification", M4_REPORTS_DIR / "M4_P1_VERIFICATION.md"),
        ("M4 P2.5 Final Audit", M4_REPORTS_DIR / "P2_5_FINAL_AUDIT_v1_1.md"),
        ("M4 P3 Final Verification", M4_REPORTS_DIR / "M4_P3_VERIFICATION.md"),
        ("M4 P4 Verification", M4_REPORTS_DIR / "M4_P4_VERIFICATION.md"),
        ("M4 P5-P9 Windows Acceptance", M4_REPORTS_DIR / "M4_P5_P9_WINDOWS_ACCEPTANCE.md"),
        ("M4 P6 Recovery v2 Audit JSON", M4_REPORTS_DIR / "P6_RECOVERY_AUDIT_v2.json"),
        ("M4 P9 Proxy Segments v2 JSON", M4_REPORTS_DIR / "P9_WINDOWS_SEGMENTS_v2.json"),
        ("EXIT_GATES Baseline", PROJECT_ROOT / "EXIT_GATES.md"),
    ]
    out = []
    for title, p in candidates:
        exists = p.is_file()
        out.append({
            "title": title,
            "relative_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "exists": exists,
            "status": "available" if exists else "excluded_in_distribution",
            "size_bytes": p.stat().st_size if exists else 0,
        })
    return out


def read_report_content(relative_path: str) -> Dict[str, Any]:
    target = (PROJECT_ROOT / relative_path).resolve()
    allowed_roots = [
        REPORTS_DIR.resolve(),
        (PROJECT_ROOT / "docs").resolve(),
        (WORKBENCH_ROOT / "docs").resolve(),
        (PROJECT_ROOT / "cctv_forensics" / "docs").resolve(),
        PROJECT_ROOT.resolve(),
    ]
    if target.parent != PROJECT_ROOT.resolve() and not any(r in target.parents for r in allowed_roots):
        raise ValueError("Path outside authorized report/doc locations")
    if not target.is_file():
        raise FileNotFoundError(f"Report not found: {relative_path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    return {
        "relative_path": relative_path,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "size_bytes": target.stat().st_size,
        "content": text,
    }


def verify_protected_preservation() -> Dict[str, Any]:
    """Check today's pinned hashes while retaining the older baseline history."""
    if not _BASELINE_FILE.is_file():
        return {"baseline_exists": False, "intact": False, "error": "Baseline snapshot missing"}
    data = json.loads(_BASELINE_FILE.read_text(encoding="utf-8"))
    files = data.get("files", {})
    overrides = {}
    if _CURRENT_OVERRIDES.is_file():
        overrides = json.loads(_CURRENT_OVERRIDES.read_text(encoding="utf-8")).get("files", {})
    invalid_overrides = sorted(set(overrides) - {rel.replace("\\", "/") for rel in files})
    core_m0_m3_modified: List[str] = []
    historical_modified: List[str] = []
    concurrent_m4_modified: List[str] = []
    missing: List[str] = []
    excluded_missing: List[str] = []
    present_count = 0

    for rel, meta in files.items():
        norm_rel = rel.replace("\\", "/")
        p = PROJECT_ROOT / norm_rel
        if not p.is_file():
            if _is_distribution_excluded(norm_rel):
                excluded_missing.append(norm_rel)
            else:
                missing.append(norm_rel)
            continue
        present_count += 1
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest != meta["sha256"] and not norm_rel.startswith(_CONCURRENT_M4_PREFIXES):
            historical_modified.append(norm_rel)
        expected = overrides.get(norm_rel, meta)
        if digest != expected["sha256"] or ("size" in expected and p.stat().st_size != expected["size"]):
            if norm_rel.startswith(_CONCURRENT_M4_PREFIXES):
                concurrent_m4_modified.append(norm_rel)
            else:
                core_m0_m3_modified.append(norm_rel)

    return {
        "baseline_exists": True,
        "captured_utc": data.get("captured_utc"),
        "checked_count": len(files),
        "present_checked_count": present_count,
        "current_snapshot_override_count": len(overrides),
        "invalid_override_paths": invalid_overrides,
        "historical_modified_count": len(historical_modified),
        "historical_modified_files": historical_modified[:50],
        "modified_count": len(core_m0_m3_modified),
        "modified_files": core_m0_m3_modified[:50],
        "concurrent_external_m4_count": len(concurrent_m4_modified),
        "concurrent_external_m4_files": concurrent_m4_modified[:50],
        "missing_count": len(missing),
        "missing_files": missing[:50],
        "excluded_distribution_count": len(excluded_missing),
        "excluded_distribution_files": excluded_missing[:50],
        "intact": len(core_m0_m3_modified) == 0 and len(missing) == 0 and not invalid_overrides,
    }
