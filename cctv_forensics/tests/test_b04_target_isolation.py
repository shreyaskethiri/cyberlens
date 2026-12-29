import pytest

from cctv_forensics.tests.test_safety import (
    UnsafeTestTarget,
    validate_b04_postgres_url,
    validate_b04_minio_target,
)


ADMIN_URL = (
    "postgresql+psycopg2://cctv_test_admin:dummy-password"
    "@127.0.0.1:5434/cctv_forensics_test"
)

APP_URL = (
    "postgresql+psycopg2://cctv_app_user:dummy-password"
    "@127.0.0.1:5434/cctv_forensics_test"
)


@pytest.fixture
def test_mode(monkeypatch):
    monkeypatch.setenv("CCTV_TEST_MODE", "1")


@pytest.mark.parametrize("url", [
    ADMIN_URL.replace(":5434/", ":5433/"),
    ADMIN_URL.replace(":5434/", ":5432/"),
    ADMIN_URL.replace("cctv_forensics_test", "another_test"),
    ADMIN_URL.replace("cctv_test_admin", "postgres"),
    ADMIN_URL.replace("127.0.0.1", "localhost"),
    ADMIN_URL.replace("127.0.0.1", "example.invalid"),
    ADMIN_URL + "?application_name=unexpected",
])
def test_b04_rejects_unauthorized_postgres_target(test_mode, url):
    with pytest.raises(UnsafeTestTarget):
        validate_b04_postgres_url(url, "cctv_test_admin")


def test_b04_accepts_exact_postgres_targets(test_mode):
    assert validate_b04_postgres_url(
        ADMIN_URL, "cctv_test_admin"
    ) == ADMIN_URL

    assert validate_b04_postgres_url(
        APP_URL, "cctv_app_user"
    ) == APP_URL


def test_b04_rejects_swapped_postgres_role(test_mode):
    with pytest.raises(UnsafeTestTarget):
        validate_b04_postgres_url(APP_URL, "cctv_test_admin")


@pytest.mark.parametrize("endpoint,bucket", [
    ("http://127.0.0.1:9000", "cctv-test-evidence-locked"),
    ("http://localhost:9002", "cctv-test-evidence-locked"),
    ("https://127.0.0.1:9002", "cctv-test-evidence-locked"),
    ("http://127.0.0.1:9002", "cctv-test-other"),
    ("http://127.0.0.1:9002", "production"),
    ("http://127.0.0.1:9003", "cctv-test-evidence-locked"),
])
def test_b04_rejects_unauthorized_minio_target(
    test_mode, endpoint, bucket
):
    with pytest.raises(UnsafeTestTarget):
        validate_b04_minio_target(endpoint, bucket)


def test_b04_accepts_exact_minio_target(test_mode):
    assert validate_b04_minio_target(
        "http://127.0.0.1:9002",
        "cctv-test-evidence-locked",
    ) == (
        "http://127.0.0.1:9002",
        "cctv-test-evidence-locked",
    )


def test_b04_requires_test_mode(monkeypatch):
    monkeypatch.delenv("CCTV_TEST_MODE", raising=False)

    with pytest.raises(UnsafeTestTarget):
        validate_b04_postgres_url(ADMIN_URL, "cctv_test_admin")

    with pytest.raises(UnsafeTestTarget):
        validate_b04_minio_target(
            "http://127.0.0.1:9002",
            "cctv-test-evidence-locked",
        )


@pytest.mark.parametrize("hostaddr", [
    "192.0.2.123",
    "127.0.0.1",
])
def test_b04_rejects_pghostaddr_override(test_mode, monkeypatch, hostaddr):
    monkeypatch.setenv("PGHOSTADDR", hostaddr)

    # Even an otherwise authorized URL must be rejected.
    with pytest.raises(UnsafeTestTarget, match="PGHOSTADDR"):
        validate_b04_postgres_url(ADMIN_URL, "cctv_test_admin")


def test_b04_rejects_pghostaddr_in_explicit_environment():
    controlled_environment = {
        "CCTV_TEST_MODE": "1",
        "PGHOSTADDR": "192.0.2.123",
    }

    with pytest.raises(UnsafeTestTarget, match="PGHOSTADDR"):
        validate_b04_postgres_url(
            ADMIN_URL,
            "cctv_test_admin",
            environ=controlled_environment,
        )
