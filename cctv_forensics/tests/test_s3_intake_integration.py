"""Synthetic S3/Object Lock and M1 intake integration coverage."""

import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cctv_forensics.m2_integrity.storage import (
    S3MinIOObjectLockStorage,
    create_storage_backend,
)


class MissingObject(Exception):
    response = {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.put_calls = []
        self.hidden_versions = set()

    def head_bucket(self, **_kwargs):
        return {}

    def list_object_versions(self, Bucket, Prefix, MaxKeys=1000, **_kwargs):
        versions = []
        for bucket, key in self.objects:
            if bucket == Bucket and key.startswith(Prefix):
                versions.append({"Key": key, "VersionId": "existing-version"})
        versions.extend(
            {"Key": key, "VersionId": "hidden-version"}
            for key in self.hidden_versions
            if key.startswith(Prefix)
        )
        return {"Versions": versions, "DeleteMarkers": [], "IsTruncated": False}

    def get_object_lock_configuration(self, **_kwargs):
        return {"ObjectLockConfiguration": {"ObjectLockEnabled": "Enabled"}}

    def head_object(self, Bucket, Key):
        try:
            data, meta = self.objects[(Bucket, Key)]
        except KeyError:
            raise MissingObject("not found")
        return {
            "ContentLength": len(data),
            "ObjectLockMode": meta["mode"],
            "ObjectLockRetainUntilDate": meta["retain_until"],
            "ETag": '"test-etag"',
            "VersionId": meta["version_id"],
        }

    def put_object(self, Bucket, Key, Body, ObjectLockMode, ObjectLockRetainUntilDate, Metadata, IfNoneMatch=None):
        assert IfNoneMatch == "*"
        if (Bucket, Key) in self.objects:
            class Conflict(Exception):
                response = {"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}
            raise Conflict("conditional put rejected an existing object")
        data = Body.read()
        self.put_calls.append((Bucket, Key))
        self.objects[(Bucket, Key)] = (
            data,
            {
                "mode": ObjectLockMode,
                "retain_until": ObjectLockRetainUntilDate,
                "metadata": Metadata,
                "version_id": f"version-{len(self.put_calls)}",
            },
        )
        return {}

    def get_object(self, Bucket, Key):
        try:
            data, _meta = self.objects[(Bucket, Key)]
        except KeyError:
            raise MissingObject("not found")
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}


def _storage(client=None, bucket="cctv-integration-test"):
    return S3MinIOObjectLockStorage(
        endpoint_url="http://silo.test.invalid",
        bucket_name=bucket,
        access_key="test-access",
        secret_key="test-secret",
        s3_client=client,
    )


def _digests(data):
    return hashlib.sha256(data).hexdigest(), hashlib.sha3_256(data).hexdigest()


@pytest.mark.parametrize(
    "uri",
    [
        "s3://other-bucket/key.mp4",
        "s3://cctv-integration-test/",
        "s3://cctv-integration-test/key.mp4?versionId=1",
        "https://cctv-integration-test/key.mp4",
        "s3://user@cctv-integration-test/key.mp4",
    ],
)
def test_s3_uri_validation_rejects_bucket_and_uri_confusion(uri):
    with pytest.raises(ValueError, match="Expected an S3 URI"):
        _storage()._object_key(uri)


def test_s3_uri_validation_accepts_only_configured_bucket():
    assert _storage()._object_key("s3://cctv-integration-test/case/evidence.mp4") == "case/evidence.mp4"


def test_streaming_download_verifies_sha256_sha3_size_and_reopen(tmp_path):
    client = FakeS3()
    data = b"synthetic remote evidence" * 4096
    sha256, sha3 = _digests(data)
    client.objects[("cctv-integration-test", "sample.mp4")] = (
        data,
        {"mode": "COMPLIANCE", "retain_until": datetime.now(timezone.utc) + timedelta(days=1), "version_id": "v1"},
    )
    snapshot = _storage(client).download_verified_snapshot(
        "s3://cctv-integration-test/sample.mp4",
        tmp_path / "snapshots",
        expected_sha256=sha256,
        expected_sha3_256=sha3,
        expected_size=len(data),
    )
    assert snapshot.path.read_bytes() == data
    assert snapshot.sha256 == sha256
    assert snapshot.sha3_256 == sha3
    assert snapshot.size_bytes == len(data)
    assert snapshot.source_inode is None


@pytest.mark.parametrize("bad_field", ["sha256", "sha3_256", "size"])
def test_streaming_download_rejects_wrong_registered_digest_or_size(tmp_path, bad_field):
    client = FakeS3()
    data = b"stream integrity fixture"
    sha256, sha3 = _digests(data)
    client.objects[("cctv-integration-test", "sample.mp4")] = (
        data,
        {"mode": "COMPLIANCE", "retain_until": datetime.now(timezone.utc) + timedelta(days=1), "version_id": "v1"},
    )
    args = {"expected_sha256": sha256, "expected_sha3_256": sha3, "expected_size": len(data)}
    args[{"sha256": "expected_sha256", "sha3_256": "expected_sha3_256", "size": "expected_size"}[bad_field]] = (
        "0" * 64 if bad_field != "size" else len(data) + 1
    )
    with pytest.raises(IOError):
        _storage(client).download_verified_snapshot(
            "s3://cctv-integration-test/sample.mp4", tmp_path / "snapshots", **args
        )
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_incomplete_download_cleans_partial_snapshot(tmp_path):
    class BrokenBody:
        def __init__(self):
            self.calls = 0
            self.closed = False
        def read(self, _size=-1):
            self.calls += 1
            if self.calls == 1:
                return b"partial"
            raise OSError("synthetic truncated stream")
        def close(self):
            self.closed = True

    body = BrokenBody()
    client = FakeS3()
    client.get_object = lambda **_kwargs: {"Body": body, "ContentLength": 100}
    with pytest.raises(OSError, match="synthetic truncated stream"):
        _storage(client).download_verified_snapshot(
            "s3://cctv-integration-test/incomplete.mp4",
            tmp_path / "snapshots",
            expected_sha256="0" * 64,
            expected_size=100,
        )
    assert body.closed is True
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_missing_s3_object_fails_without_creating_snapshot(tmp_path):
    with pytest.raises(MissingObject):
        _storage(FakeS3()).download_verified_snapshot(
            "s3://cctv-integration-test/missing.mp4",
            tmp_path / "snapshots",
            expected_sha256="0" * 64,
        )
    assert not (tmp_path / "snapshots").exists()


def test_duplicate_evidence_id_is_rejected_before_second_put(tmp_path):
    client = FakeS3()
    storage = _storage(client)
    source = tmp_path / "input.mp4"
    source.write_bytes(b"synthetic source")
    storage.store_evidence(source, "CASE-DUPLICATE")
    with pytest.raises(FileExistsError, match="already exists"):
        storage.store_evidence(source, "CASE-DUPLICATE")
    assert len(client.put_calls) == 1


def test_prior_locked_version_is_detected_even_if_current_key_is_absent(tmp_path):
    client = FakeS3()
    client.hidden_versions.add("CASE-HIDDEN.mp4")
    source = tmp_path / "input.mp4"
    source.write_bytes(b"synthetic source")
    with pytest.raises(FileExistsError, match="already exists"):
        _storage(client).store_evidence(source, "CASE-HIDDEN")
    assert client.put_calls == []


def test_backend_factory_defaults_local_and_s3_never_falls_back(monkeypatch, tmp_path):
    from cctv_forensics.m2_integrity.storage import LocalSimulatedWORM
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    assert isinstance(create_storage_backend(), LocalSimulatedWORM)

    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.delenv("MINIO_ACCESS_KEY", raising=False)
    monkeypatch.delenv("MINIO_SECRET_KEY", raising=False)
    with pytest.raises(ValueError, match="requires MINIO_ACCESS_KEY and MINIO_SECRET_KEY"):
        create_storage_backend()

    monkeypatch.setenv("MINIO_ACCESS_KEY", "test-access")
    monkeypatch.setenv("MINIO_SECRET_KEY", "test-secret")
    monkeypatch.setenv("EVIDENCE_BUCKET", "cctv-test-evidence-locked")
    backend = create_storage_backend()
    assert isinstance(backend, S3MinIOObjectLockStorage)
    assert backend.bucket_name == "cctv-test-evidence-locked"
    monkeypatch.setenv("STORAGE_BACKEND", "unknown")
    with pytest.raises(ValueError, match="no fallback was performed"):
        create_storage_backend()


def test_api_intake_uses_storage_dependency_injection():
    import inspect
    from cctv_forensics.api.deps import get_worm_storage
    from cctv_forensics.api.routes.intake import intake_evidence_endpoint

    dependency = inspect.signature(intake_evidence_endpoint).parameters["worm_storage"].default
    assert dependency.dependency is get_worm_storage


def test_standalone_v2_accepts_signed_s3_storage_reference_as_metadata(tmp_path):
    from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
    from cctv_forensics.scripts.tamper_demo import build_test_baseline_bundle
    from cctv_forensics.verifier.standalone_verifier import _validate_bundle_shape

    video = tmp_path / "synthetic-v2.mp4"
    generate_synthetic_cctv_video(str(video), num_frames=4, fps=25)
    bundle = build_test_baseline_bundle(str(video), case_id="CASE-STANDALONE-S3-URI")
    manifest = bundle["manifest"]
    manifest["version"] = "CCTVFORENSIC-v2"
    manifest["verified_snapshot"] = {
        "snapshot_id": "a" * 32,
        "size_bytes": video.stat().st_size,
        "sha256": manifest["file_sha256"],
        "sha3_256": manifest["file_sha3_256"],
        "created_at": "2026-11-20T00:00:00+00:00",
        "source_device": 1,
        "source_inode": 2,
        "source_mtime_ns": 3,
        "snapshot_device": 1,
        "snapshot_inode": 4,
        "stored_path": "s3://cctv-integration-test/EVID-S3-INTAKE.mp4",
        "storage_backend": "S3_MINIO_OBJECT_LOCK_COMPLIANCE",
    }
    assert _validate_bundle_shape(bundle) is None


def test_s3_intake_uses_verified_local_analysis_copy_and_persists_s3_uri(
    tmp_path, monkeypatch, temp_db_session, test_signer
):
    from cctv_forensics.m1_ingest import intake as intake_module
    from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video
    from cctv_forensics.database.models import EvidenceObject, EvidenceManifest

    source = tmp_path / "synthetic-intake.mp4"
    generate_synthetic_cctv_video(str(source), num_frames=8, fps=25)
    original = source.read_bytes()
    client = FakeS3()
    storage = _storage(client)
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    observed_paths = []

    original_detect = intake_module.detect_magic_signature
    original_probe = intake_module.probe_video_stream
    original_demux = intake_module.demux_and_decode_video
    original_normalize = intake_module.create_lossless_working_copy

    def capture_call(fn):
        def wrapped(path, *args, **kwargs):
            local_path = Path(path)
            assert local_path.is_file()
            assert not str(local_path).startswith("s3:")
            observed_paths.append(local_path)
            return fn(path, *args, **kwargs)
        return wrapped

    monkeypatch.setattr(intake_module, "detect_magic_signature", capture_call(original_detect))
    monkeypatch.setattr(intake_module, "probe_video_stream", capture_call(original_probe))
    monkeypatch.setattr(intake_module, "demux_and_decode_video", capture_call(original_demux))

    def normalize(path, evidence_id, *args, expected_sha256=None, **kwargs):
        local_path = Path(path)
        assert local_path.is_file()
        assert not str(local_path).startswith("s3:")
        observed_paths.append(local_path)
        return original_normalize(
            path, evidence_id, *args, output_dir=tmp_path / "working", expected_sha256=expected_sha256, **kwargs
        )
    monkeypatch.setattr(intake_module, "create_lossless_working_copy", normalize)

    result = intake_module.IntakeService(temp_db_session, worm_storage=storage).process_evidence_intake(
        case_id="CASE-S3-INTAKE",
        evidence_id="EVID-S3-INTAKE",
        source_path=source,
        investigator_name="synthetic-test",
        signer=test_signer,
        retention_days=1,
    )
    uri = "s3://cctv-integration-test/EVID-S3-INTAKE.mp4"
    assert result["storage_path"] == uri
    assert result["storage_uri"] == uri
    assert source.read_bytes() == original
    assert observed_paths and all(not path.exists() for path in set(observed_paths))

    evidence = temp_db_session.query(EvidenceObject).filter_by(id="EVID-S3-INTAKE").one()
    manifest = temp_db_session.query(EvidenceManifest).filter_by(evidence_id="EVID-S3-INTAKE").one()
    assert evidence.storage_path == uri
    assert json.loads(manifest.snapshot_metadata_json)["stored_path"] == uri
    assert result["signed_manifest"]["verified_snapshot"]["stored_path"] == uri
    assert result["signed_manifest"]["retention_policy"]["mode"] == "COMPLIANCE"
    assert (tmp_path / "working" / "EVID-S3-INTAKE_working_ffv1.mkv").is_file()


def test_s3_intake_failure_removes_temporary_analysis_copy(
    tmp_path, monkeypatch, temp_db_session, test_signer
):
    from cctv_forensics.m1_ingest import intake as intake_module
    from cctv_forensics.database.models import EvidenceObject

    source = tmp_path / "synthetic-failing-intake.mp4"
    source.write_bytes(b"synthetic bytes for early processing failure")
    monkeypatch.setattr(intake_module.settings, "STAGING_DIR", tmp_path / "staging")
    observed = {}

    def fail_after_snapshot(path, **_kwargs):
        observed["path"] = Path(path)
        assert observed["path"].is_file()
        raise RuntimeError("synthetic processing failure")

    monkeypatch.setattr(intake_module, "classify_evidence_format", lambda *a, **k: {"status": "SUPPORTED_CANDIDATE", "format_id": "MP4"})
    monkeypatch.setattr(intake_module, "detect_magic_signature", fail_after_snapshot)
    with pytest.raises(RuntimeError, match="synthetic processing failure"):
        intake_module.IntakeService(temp_db_session, worm_storage=_storage(FakeS3())).process_evidence_intake(
            case_id="CASE-S3-INTAKE-FAIL",
            evidence_id="EVID-S3-INTAKE-FAIL",
            source_path=source,
            investigator_name="synthetic-test",
            signer=test_signer,
            retention_days=1,
        )
    assert not observed["path"].exists()
    assert temp_db_session.query(EvidenceObject).filter_by(id="EVID-S3-INTAKE-FAIL").first() is None
