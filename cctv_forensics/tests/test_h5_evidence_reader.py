"""H5 regressions for modified stored evidence and unmediated file reads."""

import ast
import json
import os
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from cctv_forensics.database.models import (
    EvidenceObject, Recipe, RecipeVersion, RunAttempt, StreamMetadata,
)
from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video
from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM


def _store_then_modify(tmp_path, source_path):
    storage = LocalSimulatedWORM(evidence_dir=tmp_path / "stored")
    stored = storage.store_evidence(source_path, evidence_id="EVID-H5-01")
    path = Path(stored["storage_path"])
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    with path.open("r+b") as evidence:
        evidence.seek(0)
        evidence.write(b"tampered-")
    return path, stored["sha256"]


class _Query:
    def __init__(self, result):
        self.result = result

    def filter(self, *_args, **_kwargs):
        return self

    def filter_by(self, **_kwargs):
        return self

    def order_by(self, *_args, **_kwargs):
        return self

    def first(self):
        return self.result


class _DB:
    def __init__(self, results):
        self.results = results

    def query(self, model):
        return _Query(self.results.get(model))

    def add(self, instance):
        self.results[type(instance)] = instance

    def commit(self):
        return None

    def rollback(self):
        return None


def test_modified_stored_bytes_refused_by_m1_demux(tmp_path, test_video_path, monkeypatch):
    import cctv_forensics.m1_ingest.demuxer as demuxer

    stored_path, expected_sha256 = _store_then_modify(tmp_path, test_video_path)
    monkeypatch.setattr(demuxer, "PYAV_AVAILABLE", False)
    monkeypatch.setattr(demuxer, "_demux_with_ffmpeg_cv", lambda *_args, **_kwargs: [])

    with pytest.raises(IOError, match="hash mismatch"):
        demux_and_decode_video(stored_path, expected_sha256=expected_sha256)


def test_modified_stored_bytes_refused_by_verification_endpoint(tmp_path, test_video_path):
    from fastapi import HTTPException
    from cctv_forensics.api.routes.verification import verify_evidence_endpoint

    stored_path, expected_sha256 = _store_then_modify(tmp_path, test_video_path)
    ev = SimpleNamespace(
        id="EVID-H5-VERIFY",
        storage_path=str(stored_path),
        sha256_hash=expected_sha256,
        manifest=SimpleNamespace(public_key_pem="untrusted key"),
    )
    meta = SimpleNamespace(
        codec_name="h264", width=320, height=240, fps=25.0,
        total_frames=1, scan_type="progressive",
    )
    db = _DB({EvidenceObject: ev, StreamMetadata: meta})

    res = verify_evidence_endpoint("EVID-H5-VERIFY", db)
    assert res["verdict"] == "FAIL"
    assert res["failure_type"] == "FILE_HASH_MISMATCH"
    assert res["file_hash_mismatch"] is True


@pytest.mark.parametrize("operation", ["clahe_gamma", "m4_stabilize_estimate"])
def test_modified_stored_bytes_refused_by_engine_and_m4_routes(
    tmp_path, test_video_path, operation, monkeypatch
):
    from fastapi import HTTPException
    from cctv_forensics.api.auth import AuthenticatedUser
    from cctv_forensics.api.routes.execution import run_recipe_endpoint
    from cctv_forensics.m3_engine.execution import ExecutionEngine
    from cctv_forensics.m2_integrity import evidence_reader

    stored_path, expected_sha256 = _store_then_modify(tmp_path, test_video_path)
    evidence = SimpleNamespace(
        id="EVID-H5-ENGINE",
        storage_path=str(stored_path),
        sha256_hash=expected_sha256,
    )
    dag_json = json.dumps({
        "recipe_id": "REC-H5-ENGINE",
        "case_id": "CASE-H5",
        "evidence_id": evidence.id,
        "name": "H5 tamper rejection",
        "tier": "evidentiary",
        "determinism_class": "D0",
        "nodes": [{
            "node_id": "n1",
            "operation": operation,
            "params": {},
            "inputs": ["SOURCE_EVIDENCE"],
            "tier": "evidentiary",
            "determinism_class": "D0",
        }],
    })
    recipe_row = SimpleNamespace(
        id="REC-H5-ENGINE", is_sealed=False, current_version_number=1,
        dag_json=dag_json,
    )
    version_row = SimpleNamespace(
        id="VERSION-H5-ENGINE", recipe_id=recipe_row.id, version_number=1,
        status="DRAFT", recipe_hash="recipe-hash", dag_json=dag_json,
    )
    db = _DB({
        Recipe: recipe_row,
        RecipeVersion: version_row,
        EvidenceObject: evidence,
    })
    user = AuthenticatedUser(user_id="h5", name="H5 Tester", roles=["Acquirer"])

    def decoder_must_not_be_reached(_path):
        raise RuntimeError("decoder invoked without passing the evidence digest check")

    monkeypatch.setattr(evidence_reader.cv2, "VideoCapture", decoder_must_not_be_reached)

    with pytest.raises(HTTPException) as error:
        run_recipe_endpoint(
            recipe_id=recipe_row.id,
            is_preview=True,
            current_user=user,
            db=db,
            engine=ExecutionEngine(db),
        )
    assert error.value.status_code == 400
    assert "hash mismatch" in error.value.detail.lower()


def test_stored_evidence_direct_reads_are_reader_mediated_or_documented():
    """Reject direct decoder/file reads of evidence paths outside EvidenceReader.

    The allowlist is intentionally limited to low level intake, verifier and
    storage adapters. Each entry must have an adjacent source comment explaining
    the digest gate or why the input is not yet stored evidence.
    """
    source_root = Path(__file__).parents[1]
    # Generic media readers are also used for newly uploaded, not-yet-stored files.
    # Their call sites pass an expected digest whenever they operate on stored data.
    # External decoders receive paths only after the function's EvidenceReader digest gate.
    path_handoff_allowlist = {
        "m1_ingest/demuxer.py": "H5 allowlist: the generic decoder also accepts pre-storage fixture paths;",
        "m1_ingest/format_probe.py": "H5 allowlist: generic candidates are allowed; intake supplies the stored digest.",
        "m1_ingest/normalizer.py": "H5 allowlist: FFmpeg consumes a generic path after EvidenceReader verifies stored inputs.",
        "m2_integrity/storage.py": "H5 allowlist: delegate to EvidenceReader; no independent file read occurs here.",
    }
    offenders = []
    evidence_path_args = {
        "raw_video_path", "storage_path", "evidence_path", "file_path",
        "video_path", "source_path", "path",
    }
    for source in source_root.rglob("*.py"):
        if (
            "__pycache__" in source.parts
            or "tests" in source.parts
            or "scripts" in source.parts
            or source == source_root / "m2_integrity" / "evidence_reader.py"
        ):
            continue
        relative = source.relative_to(source_root).as_posix()
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=relative)
        path_aliases = set(evidence_path_args)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                call_name = getattr(node.value.func, "id", None)
                if call_name == "Path" and node.value.args and isinstance(node.value.args[0], ast.Name):
                    if node.value.args[0].id in path_aliases:
                        path_aliases.update(
                            target.id for target in node.targets if isinstance(target, ast.Name)
                        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "VideoCapture"
                and isinstance(func.value, ast.Name)
                and func.value.id == "cv2"
            ):
                offenders.append(f"{relative}:{node.lineno}: direct cv2.VideoCapture")
            is_builtin_open = isinstance(func, ast.Name) and func.id == "open"
            is_path_read = (
                isinstance(func, ast.Attribute)
                and func.attr in {"open", "read_bytes"}
                and isinstance(func.value, ast.Name)
                and func.value.id in path_aliases
            )
            mode_arg = node.args[1] if len(node.args) > 1 else None
            if isinstance(func, ast.Attribute):
                mode_arg = node.args[0] if node.args else None
            mode_value = mode_arg.value if isinstance(mode_arg, ast.Constant) else None
            reads_mode = (
                func.attr == "read_bytes" if isinstance(func, ast.Attribute)
                else mode_value is None or (isinstance(mode_value, str) and mode_value.startswith("r"))
            )
            reads_evidence_arg = (
                is_builtin_open
                and reads_mode
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in path_aliases
            )
            if (is_path_read and reads_mode) or reads_evidence_arg:
                offenders.append(f"{relative}:{node.lineno}: direct file open/read on evidence-capable path")
        if relative in path_handoff_allowlist:
            comment = path_handoff_allowlist[relative]
            if comment not in text:
                offenders.append(f"{relative}: missing documented H5 path-handoff comment")
    assert offenders == [], "Unmediated evidence reads found:\n" + "\n".join(offenders)
