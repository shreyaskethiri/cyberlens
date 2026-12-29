"""
Pytest configuration and shared test fixtures.
"""

import os
os.environ.setdefault("JWT_SECRET", "test-only-secret-for-cctv-forensics-0001")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")

import pytest
import socket
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cctv_forensics.database.models import Base
from cctv_forensics.database.session import install_audit_triggers
from cctv_forensics.m2_integrity.storage import WORMStorage
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
from cctv_forensics.tests.test_safety import (
    UnsafeTestTarget,
    validate_minio_target,
    validate_postgres_url,
    validate_b04_minio_target,
    validate_b04_postgres_url,
)


def pytest_addoption(parser):
    parser.addoption(
        "--require-integration",
        action="store_true",
        default=False,
        help="Fail tests marked integration/network when their external service is unavailable.",
    )


@pytest.fixture(autouse=True)
def require_marked_services(request):
    """Turn environment-dependent skips into explicit failures in required CI runs."""
    if request.node.get_closest_marker("integration") and os.getenv("CCTV_TEST_MODE") != "1":
        pytest.fail("Integration tests require CCTV_TEST_MODE=1; no service was contacted.")
    if request.node.get_closest_marker("network") and os.getenv("CCTV_ALLOW_EXTERNAL_TSA") != "1":
        pytest.fail("External TSA network test requires CCTV_ALLOW_EXTERNAL_TSA=1; no network request was made.")

    if not request.config.getoption("--require-integration"):
        return

    if request.node.get_closest_marker("postgres"):
        url = os.getenv("POSTGRES_TEST_URL", "")
        from sqlalchemy.engine import make_url

        try:
            if request.node.path.name == "test_postgres_audit.py":
                validate_b04_postgres_url(url, "cctv_test_admin")
            else:
                validate_postgres_url(url)
        except UnsafeTestTarget as exc:
            pytest.fail(str(exc))
        parsed = make_url(url)
        try:
            with socket.create_connection((parsed.host or "localhost", parsed.port or 5432), timeout=1.0):
                pass
        except OSError as exc:
            pytest.fail(f"REQUIRED integration service PostgreSQL unavailable: {exc}")

    if request.node.get_closest_marker("network"):
        try:
            with socket.create_connection(("timestamp.digicert.com", 80), timeout=2.0):
                pass
        except OSError as exc:
            pytest.fail(f"REQUIRED network service public TSA unavailable: {exc}")

    if request.node.get_closest_marker("minio"):
        endpoint = os.getenv("MINIO_ENDPOINT")
        bucket = os.getenv("EVIDENCE_BUCKET")
        try:
            if request.node.path.name == "test_minio_object_lock_live.py":
                validate_b04_minio_target(endpoint, bucket)
            else:
                validate_minio_target(endpoint, bucket)
        except UnsafeTestTarget as exc:
            pytest.fail(str(exc))
        try:
            if endpoint and ("127.0.0.1" in endpoint or "localhost" in endpoint):
                current_no_proxy = os.environ.get("NO_PROXY", "")
                if "127.0.0.1" not in current_no_proxy:
                    os.environ["NO_PROXY"] = f"127.0.0.1,localhost,{current_no_proxy}".strip(",")
                    os.environ["no_proxy"] = os.environ["NO_PROXY"]
            with urlopen(f"{endpoint}/minio/health/live", timeout=2.0) as response:
                if response.status != 200:
                    pytest.fail(f"REQUIRED integration service MinIO returned HTTP {response.status}")
        except Exception as exc:
            pytest.fail(f"REQUIRED integration service MinIO unavailable: {exc}")

    if request.node.get_closest_marker("tsa"):
        missing_tools = [tool for tool in ("openssl", "bash") if shutil.which(tool) is None]
        if missing_tools:
            pytest.fail(f"REQUIRED TSA test tools unavailable: {', '.join(missing_tools)}")

    if request.node.get_closest_marker("docker"):
        try:
            result = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            pytest.fail(f"REQUIRED Docker service unavailable: {exc}")
        if result.returncode != 0:
            pytest.fail(f"REQUIRED Docker service unavailable: {result.stderr.strip()}")


@pytest.fixture(scope="session")
def test_video_path(tmp_path_factory):
    fn = tmp_path_factory.mktemp("video") / "test_feed.mp4"
    path = generate_synthetic_cctv_video(str(fn), num_frames=20, fps=25)
    return path


@pytest.fixture
def temp_db_session(tmp_path):
    db_file = tmp_path / "test_forensics.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)

    # Install trigger
    with engine.connect() as conn:
        conn.execute(
            __import__("sqlalchemy").text("""
            CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
            BEFORE UPDATE ON audit_logs
            BEGIN
                SELECT RAISE(FAIL, 'Forensic Audit Log is insert-only. UPDATE operation prohibited.');
            END;
            """)
        )
        conn.execute(
            __import__("sqlalchemy").text("""
            CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
            BEFORE DELETE ON audit_logs
            BEGIN
                SELECT RAISE(FAIL, 'Forensic Audit Log is insert-only. DELETE operation prohibited.');
            END;
            """)
        )
        conn.commit()

    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def temp_worm_storage(tmp_path):
    storage_dir = tmp_path / "worm_evidence"
    return WORMStorage(evidence_dir=storage_dir)


@pytest.fixture
def test_signer():
    return ForensicSigner()


@pytest.fixture(autouse=True)
def isolate_test_working_dir(tmp_path_factory, monkeypatch):
    """Ensure tests write working copies into isolated temporary directories."""
    from cctv_forensics.shared import config
    from cctv_forensics.m1_ingest import normalizer
    test_working = tmp_path_factory.mktemp("test_working")
    monkeypatch.setattr(config.settings, "WORKING_DIR", test_working)
    monkeypatch.setattr(normalizer.settings, "WORKING_DIR", test_working)

