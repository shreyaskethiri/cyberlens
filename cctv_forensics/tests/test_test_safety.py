import pytest

from cctv_forensics.tests.test_safety import (
    UnsafeTestTarget,
    require_test_mode,
    validate_minio_target,
    validate_postgres_url,
)


def test_service_tests_require_explicit_test_mode():
    with pytest.raises(UnsafeTestTarget, match="CCTV_TEST_MODE=1"):
        require_test_mode({})
    require_test_mode({"CCTV_TEST_MODE": "1"})


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://user:pass@example.com/db_test",
        "postgresql://user:pass@127.0.0.1/production",
    ],
)
def test_postgres_target_requires_local_host_and_test_database(url):
    with pytest.raises(UnsafeTestTarget):
        validate_postgres_url(url, {"CCTV_TEST_MODE": "1"})


def test_postgres_target_accepts_explicit_local_test_database():
    url = "postgresql://user:pass@127.0.0.1:5433/cctv_forensics_test"
    assert validate_postgres_url(url, {"CCTV_TEST_MODE": "1"}) == url


@pytest.mark.parametrize(
    "endpoint,bucket",
    [
        ("http://minio.example:9000", "cctv-test-scratch"),
        ("http://127.0.0.1:9000", "cctv-evidence-locked"),
        ("file://127.0.0.1/tmp", "cctv-test-scratch"),
        ("http://user:pass@127.0.0.1:9000", "cctv-test-scratch"),
    ],
)
def test_minio_target_rejects_nonlocal_or_non_test_target(endpoint, bucket):
    with pytest.raises(UnsafeTestTarget):
        validate_minio_target(endpoint, bucket, {"CCTV_TEST_MODE": "1"})


def test_minio_target_accepts_local_endpoint_and_test_bucket():
    expected = ("http://127.0.0.1:9000", "cctv-test-evidence-locked")
    assert validate_minio_target(*expected, {"CCTV_TEST_MODE": "1"}) == expected

