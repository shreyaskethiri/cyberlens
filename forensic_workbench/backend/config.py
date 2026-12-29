"""Configuration and path isolation for PS-09 Forensic Workbench."""

import os
from pathlib import Path
import shutil

import secrets as _secrets
import json as _json
def _ensure_local_dev_secret() -> str:
    if os.environ.get("JWT_SECRET") and len(os.environ["JWT_SECRET"]) >= 32:
        return os.environ["JWT_SECRET"]
    sec_path = Path(__file__).resolve().parents[1] / "workspace" / ".local_dev_secrets.json"
    sec_path.parent.mkdir(parents=True, exist_ok=True)
    if sec_path.is_file():
        try:
            val = _json.loads(sec_path.read_text(encoding="utf-8")).get("jwt_secret")
            if isinstance(val, str) and len(val) >= 32:
                return val
        except Exception:
            pass
    val = _secrets.token_hex(32)
    sec_path.write_text(_json.dumps({"jwt_secret": val, "note": "Local auto-generated development secret; not for production distribution."}, indent=2), encoding="utf-8")
    return val
os.environ["JWT_SECRET"] = _ensure_local_dev_secret()
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")


WORKBENCH_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WORKBENCH_ROOT.parent


def _is_reparse_point(path: Path) -> bool:
    """Reject redirected ancestors before accepting an explicit workspace."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return path.is_symlink() or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _resolve_workspace_dir() -> Path:
    default = WORKBENCH_ROOT / "workspace"
    supplied = os.environ.get("CYBERLENS_WORKSPACE_DIR")
    if supplied is None:
        return default
    if not supplied or supplied != supplied.strip():
        raise ValueError("CYBERLENS_WORKSPACE_DIR must be a nonempty absolute path")
    requested = Path(supplied)
    if not requested.is_absolute():
        raise ValueError("CYBERLENS_WORKSPACE_DIR must be an absolute path")

    for ancestor in (requested, *requested.parents):
        if _is_reparse_point(ancestor):
            raise ValueError("CYBERLENS_WORKSPACE_DIR cannot traverse a reparse point")
    selected = requested.resolve(strict=False)
    production = default.resolve(strict=False)
    if selected == production or selected in production.parents or production in selected.parents:
        raise ValueError("CYBERLENS_WORKSPACE_DIR must be separate from the operator workspace")
    if selected == PROJECT_ROOT or selected in PROJECT_ROOT.parents:
        raise ValueError("CYBERLENS_WORKSPACE_DIR cannot be a project or drive root")

    marker = selected / ".cyberlens-workspace"
    if selected.exists():
        if not selected.is_dir():
            raise ValueError("CYBERLENS_WORKSPACE_DIR must name a directory")
        if marker.exists():
            if _is_reparse_point(marker) or not marker.is_file():
                raise ValueError("CYBERLENS_WORKSPACE_DIR marker must be an ordinary file")
            if marker.read_text(encoding="utf-8") != str(selected):
                raise ValueError("CYBERLENS_WORKSPACE_DIR marker does not match the selected path")
        elif any(selected.iterdir()):
            raise ValueError("CYBERLENS_WORKSPACE_DIR is nonempty and has no workspace marker")
    else:
        selected.mkdir(parents=True, exist_ok=False)
    if not marker.exists():
        marker.write_text(str(selected), encoding="utf-8")
    return selected


WORKSPACE_DIR = _resolve_workspace_dir()
CASES_DIR = WORKSPACE_DIR / "cases"
PROXIES_DIR = WORKSPACE_DIR / "proxies"
ARTIFACTS_DIR = WORKSPACE_DIR / "artifacts"
FRAMES_DIR = WORKSPACE_DIR / "frames"
TEMP_DIR = WORKSPACE_DIR / "temp"
LOGS_DIR = WORKSPACE_DIR / "logs"

for _d in (WORKSPACE_DIR, CASES_DIR, PROXIES_DIR, ARTIFACTS_DIR, FRAMES_DIR, TEMP_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REPORTS_DIR = PROJECT_ROOT / "reports"
M4_REPORTS_DIR = REPORTS_DIR / "m4_standalone"
DOCS_DIR = PROJECT_ROOT / "docs"
FRONTEND_DIST_DIR = WORKBENCH_ROOT / "frontend" / "dist"

SUGGESTED_SPECIMEN_DIRS = [
    {
        "label": "CYBERLENS Synthetic Sample Media",
        "path": str(PROJECT_ROOT / "sample_media"),
        "provenance": "SYNTHETIC_DEMO_SAMPLE",
    },
    {
        "label": "Project Track A Fixtures",
        "path": str(PROJECT_ROOT / "cctv_forensics" / "tests" / "fixtures"),
        "provenance": "SYNTHETIC_TRACK_A_FIXTURE",
    },
]


def resolve_ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def resolve_ffprobe() -> str:
    return shutil.which("ffprobe") or "ffprobe"
