"""Fail-closed validation for explicitly disposable integration targets."""

from __future__ import annotations

from urllib.parse import urlparse


class UnsafeTestTarget(RuntimeError):
    """Raised before a test can connect to a non-disposable service."""


def require_test_mode(environ=None) -> None:
    env = environ if environ is not None else __import__("os").environ
    if env.get("CCTV_TEST_MODE") != "1":
        raise UnsafeTestTarget("Service-backed tests require CCTV_TEST_MODE=1.")


def validate_postgres_url(url: str, environ=None) -> str:
    require_test_mode(environ)
    if not url:
        raise UnsafeTestTarget("POSTGRES_TEST_URL must explicitly select a disposable test database.")
    parsed = urlparse(url)
    database = parsed.path.lstrip("/")
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise UnsafeTestTarget("PostgreSQL test host must be local; no connection was made.")
    if not database.endswith("_test"):
        raise UnsafeTestTarget("PostgreSQL test database name must end in _test; no connection was made.")
    return url


def validate_minio_endpoint(endpoint: str, environ=None) -> str:
    require_test_mode(environ)
    if not endpoint:
        raise UnsafeTestTarget("MINIO_ENDPOINT must be set explicitly.")
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in {"localhost", "127.0.0.1", "::1"}:
        raise UnsafeTestTarget("MinIO test endpoint must be a local HTTP(S) endpoint; no client was created.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise UnsafeTestTarget("MinIO test endpoint must not contain credentials or query data; no client was created.")
    return endpoint


def validate_test_bucket(bucket: str, environ=None) -> str:
    require_test_mode(environ)
    if not bucket:
        raise UnsafeTestTarget("EVIDENCE_BUCKET must be set explicitly.")
    if not bucket.startswith("cctv-test-"):
        raise UnsafeTestTarget("MinIO test bucket must start with cctv-test-; no client was created.")
    return bucket


def validate_minio_target(endpoint: str, bucket: str, environ=None) -> tuple[str, str]:
    validate_minio_endpoint(endpoint, environ)
    validate_test_bucket(bucket, environ)
    return endpoint, bucket



# These exact-target restrictions apply to B-04 acceptance tests only.
# Generic validators above remain available for other test workflows.

def validate_b04_postgres_url(url: str, expected_user: str, environ=None) -> str:
    from sqlalchemy.engine import make_url

    validate_postgres_url(url, environ)

    # libpq PGHOSTADDR can override the URL's network destination.
    # Reject it before creating any PostgreSQL connection.
    env = environ if environ is not None else __import__("os").environ
    if env.get("PGHOSTADDR"):
        raise UnsafeTestTarget(
            "B-04 forbids PGHOSTADDR connection-routing overrides."
        )

    if expected_user not in {"cctv_test_admin", "cctv_app_user"}:
        raise UnsafeTestTarget("Unrecognized B-04 PostgreSQL role.")

    try:
        parsed = make_url(url)
        valid = (
            parsed.drivername == "postgresql+psycopg2"
            and parsed.host == "127.0.0.1"
            and parsed.port == 5434
            and parsed.database == "cctv_forensics_test"
            and parsed.username == expected_user
            and bool(parsed.password)
            and not parsed.query
        )
    except Exception:
        valid = False

    if not valid:
        raise UnsafeTestTarget(
            "B-04 PostgreSQL target, role, or URL format is not authorized."
        )

    return url


def validate_b04_minio_endpoint(endpoint: str, environ=None) -> str:
    validate_minio_endpoint(endpoint, environ)

    if endpoint != "http://127.0.0.1:9002":
        raise UnsafeTestTarget(
            "B-04 MinIO endpoint must be http://127.0.0.1:9002."
        )

    return endpoint


def validate_b04_test_bucket(bucket: str, environ=None) -> str:
    validate_test_bucket(bucket, environ)

    if bucket != "cctv-test-evidence-locked":
        raise UnsafeTestTarget(
            "B-04 MinIO bucket must be cctv-test-evidence-locked."
        )

    return bucket


def validate_b04_minio_target(endpoint: str, bucket: str, environ=None):
    validate_b04_minio_endpoint(endpoint, environ)
    validate_b04_test_bucket(bucket, environ)
    return endpoint, bucket
