"""Shared session-scoped FastAPI TestClient & deterministic native Windows shutdown for workbench tests."""

from __future__ import annotations

import os
import sys
import tempfile

# This file is loaded before workbench test modules. Never let their imports
# initialize the operator's persistent SQLite databases by default.
if "forensic_workbench.backend.config" in sys.modules and not os.environ.get("CYBERLENS_WORKSPACE_DIR"):
    raise RuntimeError("Workbench config was imported before test workspace isolation")
if "CYBERLENS_WORKSPACE_DIR" not in os.environ:
    os.environ["CYBERLENS_WORKSPACE_DIR"] = tempfile.mkdtemp(prefix="cyberlens-pytest-")

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Preload torch before av/OpenVINO/ONNX Runtime to stabilize Windows TLS & CRT unload order
import torch  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from forensic_workbench.backend.job_manager import shutdown_job_manager
from forensic_workbench.backend.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c
    shutdown_job_manager(timeout_s=2.5)
