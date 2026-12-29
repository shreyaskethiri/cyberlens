"""Isolated M0 Foundation & Environment Inspection Adapter."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from forensic_workbench.backend.config import PROJECT_ROOT, WORKSPACE_DIR


def _probe_binary(cmd: List[str]) -> Dict[str, Any]:
    exe = shutil.which(cmd[0])
    if not exe and cmd[0] == "openssl":
        win_default = Path(r"C:\Program Files\OpenSSL-Win64\bin\openssl.EXE")
        if win_default.is_file():
            exe = str(win_default)
    if not exe:
        return {"available": False, "path": None, "version_line": None}
    try:
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=5)
        first_line = (res.stdout or res.stderr or "").strip().splitlines()[0]
        return {"available": res.returncode == 0, "path": exe, "version_line": first_line}
    except Exception as exc:
        return {"available": False, "path": exe, "version_line": str(exc)}


def collect_m0_environment() -> Dict[str, Any]:
    """Return actual verified host environment, tools, package versions, and documentation state."""
    packages: Dict[str, str] = {}
    for pkg in ("fastapi", "uvicorn", "pydantic", "sqlalchemy", "opencv-python", "numpy", "scipy", "cryptography", "av", "pytest", "psutil", "boto3"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = "NOT_INSTALLED"

    module_imports = {}
    for mod in (
        "cctv_forensics.shared.config",
        "cctv_forensics.m1_ingest.intake",
        "cctv_forensics.m2_integrity.signer",
        "cctv_forensics.m3_engine.registry",
        "m4_standalone.geometry",
    ):
        try:
            os.environ.setdefault("JWT_SECRET", "workbench-readonly-dev-secret-minimum-32-chars")
            os.environ.setdefault("TSA_PROVIDER", "SIMULATED")
            importlib.import_module(mod)
            module_imports[mod] = "IMPORTABLE"
        except Exception as exc:
            module_imports[mod] = f"ERROR: {exc}"

    # Read production readiness checks safely (never expose secret values)
    prod_validation = None
    try:
        from cctv_forensics.shared.config import validate_production_security_config
        prod_validation = validate_production_security_config()
    except Exception as exc:
        prod_validation = {"ok": False, "errors": [str(exc)], "warnings": []}

    docs_inventory = []
    for rel in (
        "EXIT_GATES.md",
        "BLOCKERS.md",
        "docs/VERDICTS.md",
        "docs/M4_P0_CONVENTIONS.md",
        "docs/m4/M4_PLAN.md",
        "docs/m4/M4_THRESHOLDS.md",
        "cctv_forensics/docs/ARCHITECTURE.md",
        "verification_workspace/logs/step0_env.txt",
        "reports/M1_M2_M3_COMPREHENSIVE_SECURITY_ACCEPTANCE.md",
        "reports/M1_M2_M3_REMAINING_GATES.md",
    ):
        p = PROJECT_ROOT / rel
        docs_inventory.append({
            "path": rel,
            "exists": p.is_file(),
            "size_bytes": p.stat().st_size if p.is_file() else 0,
        })

    return {
        "project_root": str(PROJECT_ROOT),
        "workbench_workspace": str(WORKSPACE_DIR),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "binaries": {
            "ffmpeg": _probe_binary(["ffmpeg", "-version"]),
            "ffprobe": _probe_binary(["ffprobe", "-version"]),
            "tesseract": _probe_binary(["tesseract", "--version"]),
            "openssl": _probe_binary(["openssl", "version"]),
        },
        "packages": packages,
        "module_imports": module_imports,
        "m0_formal_plan_status": "NOT_ESTABLISHED (No standalone M0 plan or formal M0 gate checklist; M0 primitives reside in shared/, database/, and step0_env probes)",
        "production_security_posture": prod_validation,
        "docs_inventory": docs_inventory,
    }
