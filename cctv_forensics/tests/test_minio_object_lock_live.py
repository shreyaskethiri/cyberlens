"""Live MinIO Object Lock checks; these are excluded from the quick profile."""

import hashlib
import os
import uuid
from datetime import datetime, timezone, timedelta

import pytest

from cctv_forensics.m2_integrity.storage import S3MinIOObjectLockStorage
from cctv_forensics.tests.test_safety import (
    UnsafeTestTarget,
    validate_b04_minio_endpoint,
    validate_b04_test_bucket,
)


_REQUIRED_TEST_BUCKET = "cctv-test-evidence-locked"
_REQUIRED_TEST_ENDPOINT = "http://127.0.0.1:9002"


def _require_test_bucket() -> str:
    """Fail closed before any live client setup unless a disposable bucket is selected."""
    bucket = os.environ.get("EVIDENCE_BUCKET")
    try:
        return validate_b04_test_bucket(bucket)
    except UnsafeTestTarget as exc:
        raise RuntimeError(str(exc)) from exc


def _require_test_endpoint() -> str:
    """Fail closed unless the live test targets a local endpoint."""
    endpoint = os.environ.get("MINIO_ENDPOINT")
    try:
        return validate_b04_minio_endpoint(endpoint)
    except UnsafeTestTarget as exc:
        raise RuntimeError(str(exc)) from exc


def _new_object_keys() -> dict[str, str]:
    """Return per-run unique keys for the three retained test objects."""
    run_id = uuid.uuid4().hex
    return {
        "primary": f"ps09-live-{run_id}-primary.bin",
        "replica_good": f"ps09-live-{run_id}-replica-good.bin",
        "replica_corrupt": f"ps09-live-{run_id}-replica-corrupt.bin",
    }


@pytest.mark.integration
@pytest.mark.minio
def test_minio_object_lock_retention_readback_mutation_and_scrub(tmp_path):
    # This check must precede boto3 setup and every possible S3 request.
    bucket = _require_test_bucket()
    endpoint = _require_test_endpoint()
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    boto3 = pytest.importorskip("boto3", reason="boto3 is required for the live MinIO integration test")

    access_key = os.environ["MINIO_ACCESS_KEY"]
    secret_key = os.environ["MINIO_SECRET_KEY"]
    object_keys = _new_object_keys()
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )
    storage = S3MinIOObjectLockStorage(
        endpoint_url=endpoint,
        bucket_name=bucket,
        access_key=access_key,
        secret_key=secret_key,
        s3_client=client,
    )

    original = tmp_path / "original.bin"
    original.write_bytes(b"live MinIO Object Lock evidence bytes")
    expected_sha256 = hashlib.sha256(original.read_bytes()).hexdigest()
    primary = storage.store_evidence(
        original, object_keys["primary"][:-len(original.suffix)], retention_days=1
    )
    key = primary["storage_path"].rsplit("/", 1)[1]
    assert key == object_keys["primary"]
    head = client.head_object(Bucket=bucket, Key=key)
    retention = head.get("ObjectLockRetainUntilDate")
    assert head.get("ObjectLockMode") == "COMPLIANCE"
    assert retention is not None and retention > datetime.now(timezone.utc)
    assert primary["readback_sha256"] == expected_sha256
    assert storage.verify_on_read(primary["storage_path"], expected_sha256) is True
    print(f"MinIO retention: mode={head['ObjectLockMode']}, retain_until={retention.isoformat()}")

    # Do not issue a DeleteObject request. The adapter must reject mutation locally;
    # retained test objects remain in the disposable bucket until retention expires.
    with pytest.raises(PermissionError, match="strictly blocks deletion"):
        storage.delete_evidence(primary["storage_path"])
    with pytest.raises(PermissionError, match="strictly blocks overwrite"):
        storage.overwrite_evidence(primary["storage_path"], b"replacement")

    good_replica_source = tmp_path / "good-replica.bin"
    bad_replica_source = tmp_path / "bad-replica.bin"
    good_replica_source.write_bytes(original.read_bytes())
    bad_replica_source.write_bytes(b"corrupt replica bytes")
    good_replica = storage.store_evidence(
        good_replica_source,
        object_keys["replica_good"][:-len(good_replica_source.suffix)],
        retention_days=1,
    )
    bad_replica = storage.store_evidence(
        bad_replica_source,
        object_keys["replica_corrupt"][:-len(bad_replica_source.suffix)],
        retention_days=1,
    )
    assert good_replica["storage_path"].rsplit("/", 1)[1] == object_keys["replica_good"]
    assert bad_replica["storage_path"].rsplit("/", 1)[1] == object_keys["replica_corrupt"]

    assert storage.verify_on_read(bad_replica["storage_path"], expected_sha256) is False
    scrub = storage.scrub_replicas(
        primary["storage_path"],
        [good_replica["storage_path"], bad_replica["storage_path"]],
    )
    assert scrub["is_healthy"] is False
    assert scrub["valid_replicas_count"] == 1
    assert scrub["discrepancies"][0]["path"] == bad_replica["storage_path"]
    print(
        "MinIO scrub: "
        f"healthy={scrub['is_healthy']}, valid_replicas={scrub['valid_replicas_count']}, "
        f"bad_replica_sha256={scrub['discrepancies'][0]['actual_sha256']}"
    )


@pytest.mark.integration
@pytest.mark.minio
def test_minio_server_side_object_lock_version_deletion_rejection():
    """Verify MinIO server-side Object Lock directly rejects protected version deletion.

    Finding 1 Live Regression Test:
    - Target constraints: endpoint http://127.0.0.1:9002, bucket cctv-test-evidence-locked.
    - Pre-conditions: CCTV_TEST_MODE=1, PGHOSTADDR unset.
    - Demonstrates server-side WORM enforcement via direct Boto3 S3 delete_object call,
      distinguishing service-level rejection from application adapter-level refusal.
    - Verifies object byte digest is preserved and unmutated after rejected deletion.
    """
    # 1. Enforce B-04 target guards before client creation
    bucket = _require_test_bucket()
    endpoint = _require_test_endpoint()
    assert os.environ.get("CCTV_TEST_MODE") == "1", "CCTV_TEST_MODE=1 is required"
    pghostaddr = os.environ.get("PGHOSTADDR")
    assert not pghostaddr, f"PGHOSTADDR must remain unset, found: {pghostaddr!r}"

    # Ensure local addresses bypass any ambient proxy in test environments
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    boto3 = pytest.importorskip("boto3", reason="boto3 is required for live MinIO Object Lock test")
    from botocore.exceptions import ClientError

    access_key = os.environ["MINIO_ACCESS_KEY"]
    secret_key = os.environ["MINIO_SECRET_KEY"]

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )

    # 2. Fresh, random object key under a dedicated B-04 test prefix
    object_key = f"b04-server-lock/b04-live-{uuid.uuid4().hex}.bin"

    # 3. Upload harmless test bytes with COMPLIANCE retention
    test_bytes = b"harmless test payload for live server-side Object Lock deletion rejection test\n"
    expected_sha256 = hashlib.sha256(test_bytes).hexdigest()
    retain_until = datetime.now(timezone.utc) + timedelta(days=1)

    put_resp = client.put_object(
        Bucket=bucket,
        Key=object_key,
        Body=test_bytes,
        ObjectLockMode="COMPLIANCE",
        ObjectLockRetainUntilDate=retain_until,
    )

    # 4. Obtain and record object's exact version ID
    version_id = put_resp.get("VersionId")
    assert version_id is not None and isinstance(version_id, str) and len(version_id) > 0, (
        f"Expected version ID from versioned bucket, got: {version_id!r}"
    )

    # 5. Read back server COMPLIANCE mode and future retention expiration
    head = client.head_object(Bucket=bucket, Key=object_key, VersionId=version_id)
    server_mode = head.get("ObjectLockMode")
    server_retain_until = head.get("ObjectLockRetainUntilDate")

    # 6. Abort without attempting deletion unless retention is confirmed
    assert server_mode == "COMPLIANCE", (
        f"Server did not return COMPLIANCE mode for protected object: got {server_mode!r}"
    )
    assert server_retain_until is not None and server_retain_until > datetime.now(timezone.utc), (
        f"Server did not return valid future retention expiration: got {server_retain_until!r}"
    )

    # 7. Issue direct Boto3 version-specific delete_object request (service-level probe)
    with pytest.raises(ClientError) as exc_info:
        client.delete_object(Bucket=bucket, Key=object_key, VersionId=version_id)

    # 8. Require MinIO to reject deletion with a documented service-side error
    err_code = exc_info.value.response.get("Error", {}).get("Code")
    err_msg = exc_info.value.response.get("Error", {}).get("Message", "")
    assert err_code in ("InvalidRequest", "AccessDenied"), (
        f"Unexpected service error code: {err_code!r} (Message: {err_msg!r})"
    )
    assert any(
        term in err_msg.lower()
        for term in ("worm protected", "object lock", "cannot be overwritten", "access denied", "retention")
    ), f"Service error message does not establish Object Lock protection: {err_msg!r}"

    # 9. Read back exact protected version and verify SHA-256 digest
    get_resp = client.get_object(Bucket=bucket, Key=object_key, VersionId=version_id)
    readback_bytes = get_resp["Body"].read()
    readback_sha256 = hashlib.sha256(readback_bytes).hexdigest()
    assert readback_sha256 == expected_sha256, (
        f"SHA-256 mismatch after rejected deletion: expected {expected_sha256}, got {readback_sha256}"
    )
    assert readback_bytes == test_bytes

    print(
        f"B04 Server-Side Object Lock Deletion Rejection PASSED: "
        f"key={object_key}, version_id={version_id}, "
        f"mode={server_mode}, retain_until={server_retain_until.isoformat()}, "
        f"server_error_code={err_code}, server_error_message='{err_msg}', "
        f"readback_sha256={readback_sha256}"
    )


def test_live_minio_bucket_requirement_fails_closed(monkeypatch):
    monkeypatch.setenv("CCTV_TEST_MODE", "1")
    monkeypatch.delenv("EVIDENCE_BUCKET", raising=False)
    with pytest.raises(RuntimeError, match="EVIDENCE_BUCKET must be set explicitly"):
        _require_test_bucket()

    for bucket in ("cctv-evidence", "cctv-evidence-locked", "other-bucket"):
        monkeypatch.setenv("EVIDENCE_BUCKET", bucket)
        with pytest.raises(RuntimeError, match="must start with cctv-test-|B-04 MinIO bucket"):
            _require_test_bucket()

    monkeypatch.setenv("EVIDENCE_BUCKET", _REQUIRED_TEST_BUCKET)
    assert _require_test_bucket() == _REQUIRED_TEST_BUCKET


@pytest.mark.parametrize("bucket", [None, "cctv-evidence", "cctv-evidence-locked", "other-bucket"])
def test_live_minio_rejects_wrong_bucket_before_client_setup(monkeypatch, tmp_path, bucket):
    monkeypatch.setenv("CCTV_TEST_MODE", "1")
    if bucket is None:
        monkeypatch.delenv("EVIDENCE_BUCKET", raising=False)
    else:
        monkeypatch.setenv("EVIDENCE_BUCKET", bucket)

    with pytest.raises(RuntimeError):
        _require_test_bucket()


def test_live_minio_object_keys_are_unique_per_run():
    first = _new_object_keys()
    second = _new_object_keys()

    assert set(first) == {"primary", "replica_good", "replica_corrupt"}
    assert set(second) == set(first)
    assert len(set(first.values())) == 3
    assert len(set(second.values())) == 3
    assert set(first.values()).isdisjoint(second.values())
    assert all(key.endswith(".bin") for key in (*first.values(), *second.values()))
    legacy_keys = {
        "live-h2-primary.bin",
        "live-h2-replica-good.bin",
        "live-h2-replica-corrupt.bin",
    }
    assert legacy_keys.isdisjoint(first.values())


def test_live_minio_endpoint_requirement_fails_closed(monkeypatch):
    monkeypatch.setenv("CCTV_TEST_MODE", "1")
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
    with pytest.raises(RuntimeError, match="MINIO_ENDPOINT must be set explicitly"):
        _require_test_endpoint()

    for endpoint in ("http://example.invalid:9000", "ftp://127.0.0.1:9000"):
        monkeypatch.setenv("MINIO_ENDPOINT", endpoint)
        with pytest.raises(RuntimeError):
            _require_test_endpoint()

    monkeypatch.setenv("MINIO_ENDPOINT", _REQUIRED_TEST_ENDPOINT)
    assert _require_test_endpoint() == _REQUIRED_TEST_ENDPOINT
    monkeypatch.setenv("MINIO_ENDPOINT", "http://localhost:9000")
    with pytest.raises(RuntimeError):
        _require_test_endpoint()


@pytest.mark.parametrize(
    "endpoint",
    [None, "http://example.invalid:9000", "ftp://127.0.0.1:9000", "http://user:pass@127.0.0.1:9000"],
)
def test_live_minio_rejects_wrong_endpoint_before_client_setup(monkeypatch, tmp_path, endpoint):
    monkeypatch.setenv("CCTV_TEST_MODE", "1")
    monkeypatch.setenv("EVIDENCE_BUCKET", _REQUIRED_TEST_BUCKET)
    if endpoint is None:
        monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("MINIO_ENDPOINT", endpoint)

    with pytest.raises(RuntimeError):
        _require_test_endpoint()


def test_live_minio_requires_test_mode_before_client_setup(monkeypatch):
    monkeypatch.delenv("CCTV_TEST_MODE", raising=False)
    monkeypatch.setenv("EVIDENCE_BUCKET", _REQUIRED_TEST_BUCKET)
    monkeypatch.setenv("MINIO_ENDPOINT", _REQUIRED_TEST_ENDPOINT)
    with pytest.raises(RuntimeError, match="CCTV_TEST_MODE=1"):
        _require_test_bucket()
