"""Subprocess checks for the explicitly selected workbench workspace."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import json
from forensic_workbench.backend import config, job_manager, results_store, state
from forensic_workbench.adapters import m10_adapter
results_store._init_db()
job_manager._init_jobs_db()
session = state.create_session('Isolation check', 'Synthetic', 'Disposable test')
print(json.dumps({
    'workspace': str(config.WORKSPACE_DIR),
    'state': str(state._STATE_FILE),
    'jobs': str(job_manager._jobs_db_path()),
    'results': str(results_store._RESULTS_DB_PATH),
    'm10': str(m10_adapter.M10_WB_WORKSPACE),
    'session': session['session_id'],
}))
"""


def _run(workspace: Path, script: str = SCRIPT) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CYBERLENS_WORKSPACE_DIR"] = str(workspace)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )


def test_two_disposable_workspaces_do_not_share_state(tmp_path: Path) -> None:
    production = ROOT / "forensic_workbench" / "workspace"
    protected_files = [production / n for n in ("workbench_state.json", "workbench_jobs.db", "workbench_results.db")]
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in protected_files}
    first, second = tmp_path / "first", tmp_path / "second"
    outputs = []
    for workspace in (first, second):
        run = _run(workspace)
        assert run.returncode == 0, run.stderr
        value = json.loads(run.stdout.strip().splitlines()[-1])
        assert Path(value["workspace"]) == workspace.resolve()
        assert all(Path(value[key]).is_relative_to(workspace) for key in ("state", "jobs", "results", "m10"))
        assert Path(value["state"]).is_file()
        assert Path(value["jobs"]).is_file()
        assert Path(value["results"]).is_file()
        outputs.append(value)
    assert outputs[0]["session"] != outputs[1]["session"]
    assert outputs[0]["workspace"] != outputs[1]["workspace"]
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in protected_files}
    assert before == after


def test_override_rejects_operator_workspace_and_nonempty_directory(tmp_path: Path) -> None:
    production = ROOT / "forensic_workbench" / "workspace"
    assert _run(production).returncode != 0
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "existing.txt").write_text("preserve", encoding="utf-8")
    run = _run(occupied)
    assert run.returncode != 0
    assert "nonempty and has no workspace marker" in run.stderr
    assert (occupied / "existing.txt").read_text(encoding="utf-8") == "preserve"


def test_override_rejects_relative_path_and_bad_marker(tmp_path: Path) -> None:
    assert _run(Path("relative-workspace")).returncode != 0
    workspace = tmp_path / "marked"
    workspace.mkdir()
    (workspace / ".cyberlens-workspace").write_text("another path", encoding="utf-8")
    run = _run(workspace)
    assert run.returncode != 0
    assert "marker does not match" in run.stderr


def test_synthetic_import_and_processing_files_stay_in_selected_workspace(tmp_path: Path) -> None:
    if not (ROOT / ".venv" / "Scripts" / "python.exe").is_file():
        pytest.skip("Pinned Windows Python environment unavailable")
    source = tmp_path / "synthetic-input.mp4"
    encoded = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
        "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=8:duration=0.5",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], capture_output=True, text=True, timeout=60, check=False)
    assert encoded.returncode == 0, encoded.stderr
    source_before = (source.stat().st_size, source.read_bytes())
    script = r'''
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from forensic_workbench.backend.config import WORKSPACE_DIR
from forensic_workbench.backend.main import app
from forensic_workbench.backend.job_manager import shutdown_job_manager

with TestClient(app) as client:
    session = client.post('/api/workbench/sessions', json={'session_name': 'Synthetic isolation workflow'})
    assert session.status_code == 200, session.text
    sid = session.json()['session_id']
    imported = client.post('/api/workbench/evidence/import', json={
        'session_id': sid, 'file_path': sys.argv[1], 'provenance_label': 'SYNTHETIC_TEST_ONLY',
    })
    assert imported.status_code == 200, imported.text
    eid = imported.json()['evidence_id']
    processed = client.post('/api/workbench/m3/execute', json={
        'session_id': sid, 'evidence_id': eid, 'operation': 'clahe_gamma',
        'params': {'clip_limit': 2.0, 'gamma': 1.2, 'tile_size': 8},
        'tier': 'evidentiary', 'max_frames': 2,
    })
    assert processed.status_code == 200, processed.text
    files = [str(p.resolve()) for p in WORKSPACE_DIR.rglob('*') if p.is_file()]
    assert files and all(Path(p).is_relative_to(WORKSPACE_DIR) for p in files)
    assert any('artifacts' in Path(p).parts for p in files)
    print(json.dumps({'workspace': str(WORKSPACE_DIR), 'session_id': sid,
        'evidence_id': eid, 'file_count': len(files), 'files': files}))
shutdown_job_manager(timeout_s=2.5)
'''
    production = ROOT / "forensic_workbench" / "workspace"
    protected = [production / name for name in (
        "workbench_state.json", "workbench_jobs.db", "workbench_results.db",
    )]
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in protected}
    observed = []
    for selected in (tmp_path / "isolated-a", tmp_path / "isolated-b"):
        env = os.environ.copy()
        env["CYBERLENS_WORKSPACE_DIR"] = str(selected)
        proc = subprocess.run([sys.executable, "-c", script, str(source)], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=120, check=False)
        assert proc.returncode == 0, proc.stderr
        value = json.loads(proc.stdout.strip().splitlines()[-1])
        assert Path(value["workspace"]) == selected.resolve()
        assert value["file_count"] > 0
        assert all(Path(p).is_relative_to(selected) for p in value["files"])
        observed.append(value)
    assert observed[0]["session_id"] != observed[1]["session_id"]
    assert observed[0]["evidence_id"] != observed[1]["evidence_id"]
    assert observed[0]["files"] != observed[1]["files"]
    assert (source.stat().st_size, source.read_bytes()) == source_before
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in protected}
    assert before == after
