"""
API Integration Tests: FastAPI Endpoints.
"""

import uuid
import asyncio
import sys
from pathlib import Path
import pytest
import psutil
import httpx
from cctv_forensics.api.app import app
from cctv_forensics.api.auth import create_access_token
from cctv_forensics.scripts.generate_test_video import generate_synthetic_cctv_video

class ASGITestClient:
    """Sync facade using native asyncio except for a Windows sandbox workaround."""
    def __init__(self, asgi_app):
        self.app = asgi_app

    def request(self, method, url, **kwargs):
        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://testserver",
            ) as client:
                return await client.request(method, url, **kwargs)

        if sys.platform != "win32":
            return asyncio.run(send())

        class ImmediateSelector:
            """The sandbox blocks Windows self-pipe socketpair creation."""
            def select(self, timeout=None):
                return []

            def get_map(self):
                return {}

            def close(self):
                return None

        class NoSocketSelectorLoop(asyncio.SelectorEventLoop):
            """ASGITransport needs no sockets; the sandbox blocks asyncio's self-pipe socketpair."""
            def __init__(self):
                super().__init__(selector=ImmediateSelector())

            def _make_self_pipe(self):
                self._ssock = None
                self._csock = None
                self._internal_fds = 0

            def _write_to_self(self):
                return None

            def _close_self_pipe(self):
                return None

        loop = NoSocketSelectorLoop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(send())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


client = ASGITestClient(app)


def get_auth_headers(roles=["Acquirer"], user_id="OFFICER-01", name="Insp. Roy"):
    token = create_access_token(user_id=user_id, name=name, roles=roles)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory):
    fn = tmp_path_factory.mktemp("api_video") / "api_sample.mp4"
    generate_synthetic_cctv_video(str(fn), num_frames=12)
    return str(fn)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "HEALTHY"


def test_intake_and_verification_pipeline(sample_video):
    unique_suffix = uuid.uuid4().hex[:8]
    case_id = f"CASE-API-{unique_suffix}"
    evidence_id = f"EVID-API-{unique_suffix}"

    auth_headers = get_auth_headers(roles=["Acquirer"], user_id="OFFICER-ROY", name="Insp. Roy")

    # 1. Intake
    with open(sample_video, "rb") as f:
        res = client.post(
            "/api/v1/evidence/intake",
            headers=auth_headers,
            data={
                "case_id": case_id,
                "evidence_id": evidence_id,
                "investigator_name": "Spoofed Name",
            },
            files={"file": ("api_sample.mp4", f, "video/mp4")}
        )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["status"] == "SUCCESS"
    assert "chain_root" in data["data"]
    assert data["data"]["acquired_by_user_id"] == "OFFICER-ROY"

    # 2. Get Evidence
    res_ev = client.get(f"/api/v1/evidence/{evidence_id}", headers=auth_headers)
    assert res_ev.status_code == 200
    assert res_ev.json()["storage_lock_status"] == "locked_simulated_read_only"

    stored_path = Path(data["data"]["storage_path"])
    original_bytes = stored_path.read_bytes()
    import stat
    with open(sample_video, "rb") as f:
        res_duplicate = client.post(
            "/api/v1/evidence/intake",
            headers=auth_headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("replacement.mp4", f, "video/mp4")},
        )
    assert res_duplicate.status_code == 409
    assert stored_path.read_bytes() == original_bytes
    assert not (stat.S_IMODE(stored_path.stat().st_mode) & stat.S_IWUSR)

    # 3. Get Streams
    res_streams = client.get(f"/api/v1/evidence/{evidence_id}/streams", headers=auth_headers)
    assert res_streams.status_code == 200
    assert res_streams.json()["fps"] == 25.0

    # 4. Get Continuity
    res_cont = client.get(f"/api/v1/evidence/{evidence_id}/continuity", headers=auth_headers)
    assert res_cont.status_code == 200
    assert "total_frames" in res_cont.json()

    # 5. Verify Platform Integrity
    res_verify = client.post(f"/api/v1/evidence/{evidence_id}/verify", headers=auth_headers)
    assert res_verify.status_code == 200
    assert res_verify.json()["verdict"] == "TIMESTAMP_NOT_INDEPENDENT"
    assert res_verify.json()["timestamp_provider"] == "SIMULATED"
    assert res_verify.json()["timestamp_status"] == "SIMULATED"
    assert res_verify.json()["timestamp_trust_status"] == "SIMULATED"
    assert "SIMULATED" in res_verify.json()["timestamp_warning"]
    assert res_verify.json()["retention_policy"]["mode"] == "SIMULATED"
    assert res_verify.json()["retention_policy"]["retention_days"] == 2555

    # Flip one byte outside all signed packet ranges in this synthetic upload.
    # The API and standalone verifier must fail using the same classification.
    import json
    import os
    from cctv_forensics.database.session import SessionLocal
    from cctv_forensics.database.models import EvidenceManifest
    db_ranges = SessionLocal()
    try:
        manifest_row = db_ranges.query(EvidenceManifest).filter_by(evidence_id=evidence_id).one()
        packet_ranges = json.loads(manifest_row.packet_ranges_json)
    finally:
        db_ranges.close()
    cursor = 0
    non_packet_offset = None
    for packet in sorted(packet_ranges, key=lambda item: item["packet_offset"]):
        if cursor < packet["packet_offset"]:
            non_packet_offset = cursor
            break
        cursor = packet["packet_offset"] + packet["packet_size"]
    if non_packet_offset is None and cursor < stored_path.stat().st_size:
        non_packet_offset = cursor
    assert non_packet_offset is not None
    stored_mode = stored_path.stat().st_mode
    try:
        os.chmod(stored_path, stored_mode | 0o200)
        with stored_path.open("r+b") as stored:
            stored.seek(non_packet_offset)
            original_byte = stored.read(1)
            stored.seek(non_packet_offset)
            stored.write(bytes([original_byte[0] ^ 1]))
        mutated_verify = client.post(f"/api/v1/evidence/{evidence_id}/verify", headers=auth_headers)
        assert mutated_verify.status_code == 200
        assert mutated_verify.json()["verdict"] == "FAIL"
        assert mutated_verify.json()["failure_type"] == "FILE_HASH_MISMATCH"
        assert mutated_verify.json()["localization"]["kind"] == "non_packet"
        assert mutated_verify.json()["all_failures"][0]["failure_type"] == "FILE_HASH_MISMATCH"
        assert mutated_verify.json()["first_unclassified_offset"] <= non_packet_offset
    finally:
        os.chmod(stored_path, stored_mode | 0o200)
        stored_path.write_bytes(original_bytes)
        os.chmod(stored_path, stored_mode)

    # 6. Clip Proof
    res_proof = client.get(f"/api/v1/evidence/{evidence_id}/clip-proof?start_frame=2&end_frame=5", headers=auth_headers)
    assert res_proof.status_code == 200
    assert "clip_proof" in res_proof.json()

    from cctv_forensics.database.models import AuditLog
    db = SessionLocal()
    try:
        acquisition = db.query(AuditLog).filter_by(case_id=case_id, action="EVIDENCE_ACQUIRED_AND_LOCKED").first()
        assert acquisition.actor == "Insp. Roy (OFFICER-ROY)"
        assert "Spoofed Name" not in acquisition.actor
    finally:
        db.close()


def test_recipe_lifecycle_and_replay_bundle(sample_video, tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    from cctv_forensics.m3_engine.replay import ReplayManager

    test_image_id = "sha256:" + "c" * 64
    monkeypatch.setattr(
        ReplayManager,
        "inspect_image_digest",
        staticmethod(lambda _image_ref: test_image_id),
    )
    monkeypatch.setenv("CCTV_RUNTIME_IMAGE_DIGEST", test_image_id)
    monkeypatch.setenv("JWT_SECRET", "m3-api-replay-test-secret-32chars")

    unique_suffix = uuid.uuid4().hex[:8]
    case_id = f"CASE-REC-{unique_suffix}"
    evidence_id = f"EVID-REC-{unique_suffix}"
    recipe_id = f"REC-API-{unique_suffix}"

    auth_headers = get_auth_headers(roles=["Acquirer"], user_id="OFFICER-ROY", name="Insp. Roy")

    # Ingest evidence for recipe testing
    with open(sample_video, "rb") as f:
        client.post(
            "/api/v1/evidence/intake",
            headers=auth_headers,
            data={
                "case_id": case_id,
                "evidence_id": evidence_id,
            },
            files={"file": ("api_sample.mp4", f, "video/mp4")}
        )

    # 1. Create Recipe
    recipe_payload = {
        "recipe_id": recipe_id,
        "case_id": case_id,
        "evidence_id": evidence_id,
        "name": "API Test Recipe",
        "tier": "evidentiary",
        "determinism_class": "D0",
        "nodes": [
            {
                "node_id": "n1",
                "operation": "clahe_gamma",
                "params": {"clip_limit": 2.0, "gamma": 1.0},
                "inputs": ["SOURCE_EVIDENCE"],
                "tier": "evidentiary",
                "determinism_class": "D0"
            }
        ]
    }
    res_create = client.post("/api/v1/recipes", headers=auth_headers, json=recipe_payload)
    assert res_create.status_code == 200
    assert res_create.json()["status"] == "SUCCESS"

    # 2. Preview Run
    res_preview = client.post(f"/api/v1/recipes/{recipe_id}/run?is_preview=true", headers=auth_headers)
    assert res_preview.status_code == 200

    # 3. Seal Recipe
    res_seal = client.post(f"/api/v1/recipes/{recipe_id}/seal", headers=auth_headers)
    assert res_seal.status_code == 200
    assert res_seal.json()["status"] == "SEALED"

    # 4. Final Production Run
    res_run = client.post(f"/api/v1/recipes/{recipe_id}/run?is_preview=false", headers=auth_headers)
    assert res_run.status_code == 200

    # 5. Get Replay Bundle
    res_bundle = client.get(f"/api/v1/recipes/{recipe_id}/replay-bundle", headers=auth_headers)
    assert res_bundle.status_code == 200
    replay_bundle = res_bundle.json()
    assert replay_bundle["format"] == "CCTVFORENSIC-REPLAY-v2"
    assert replay_bundle["container_image_digest"] == test_image_id
    assert replay_bundle["expected_node_outputs"]["n1"]["pixel_sha256"]
    assert replay_bundle["weights_sha256"] == {}
    assert replay_bundle["attempt_summary"]["total_attempts"] == 2
    assert replay_bundle["attempt_summary"]["by_status"] == {"SUCCEEDED": 2}
    assert replay_bundle["attempt_summary"]["versions"] == [
        {"version_number": 1, "status": "SEALED", "attempt_count": 2}
    ]

    replay_bundle_path = tmp_path / "replay-bundle.json"
    replay_bundle_path.write_text(json.dumps(replay_bundle), encoding="utf-8")
    project_root = Path(__file__).resolve().parents[2]
    fresh_process = subprocess.run(
        [sys.executable, "-m", "cctv_forensics.replay", str(replay_bundle_path)],
        cwd=project_root,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert fresh_process.returncode == 0, fresh_process.stdout + fresh_process.stderr
    fresh_result = json.loads(fresh_process.stdout)
    assert fresh_result["status"] == "PASS"
    assert [entry["verdict"] for entry in fresh_result["node_verdicts"]] == ["IDENTICAL"]

    from cctv_forensics.database.session import SessionLocal
    from cctv_forensics.database.models import Recipe
    db = SessionLocal()
    try:
        stored_recipe = db.query(Recipe).filter_by(id=recipe_id).one()
        dag = json.loads(stored_recipe.dag_json)
        dag["nodes"][0]["params"]["gamma"] = 1.1
        stored_recipe.dag_json = json.dumps(dag)
        db.commit()
    finally:
        db.close()

    tampered_run = client.post(
        f"/api/v1/recipes/{recipe_id}/run?is_preview=false",
        headers=auth_headers,
    )
    assert tampered_run.status_code == 400
    assert "hash" in tampered_run.json()["detail"].lower()


def test_recipe_abandoned_version_and_attempts_remain_queryable(sample_video):
    """A later draft does not erase the old snapshot or attempts tied to it."""
    import json

    suffix = uuid.uuid4().hex[:8]
    case_id = f"CASE-M9-{suffix}"
    evidence_id = f"EVID-M9-{suffix}"
    recipe_id = f"REC-M9-{suffix}"
    auth_headers = get_auth_headers(roles=["Acquirer"], user_id="OFFICER-M9", name="Insp. M9")

    with open(sample_video, "rb") as source:
        intake = client.post(
            "/api/v1/evidence/intake",
            headers=auth_headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("m9_sample.mp4", source, "video/mp4")},
        )
    assert intake.status_code == 200, intake.text

    recipe_payload = {
        "recipe_id": recipe_id,
        "case_id": case_id,
        "evidence_id": evidence_id,
        "name": "M9 version retention",
        "tier": "evidentiary",
        "determinism_class": "D0",
        "nodes": [{
            "node_id": "n1",
            "operation": "clahe_gamma",
            "params": {"clip_limit": 2.0, "gamma": 1.0},
            "inputs": ["SOURCE_EVIDENCE"],
            "tier": "evidentiary",
            "determinism_class": "D0",
        }],
    }
    created = client.post("/api/v1/recipes", headers=auth_headers, json=recipe_payload)
    assert created.status_code == 200, created.text
    original_hash = created.json()["recipe_hash"]

    preview = client.post(
        f"/api/v1/recipes/{recipe_id}/run?is_preview=true", headers=auth_headers
    )
    assert preview.status_code == 200, preview.text
    preview_attempt_id = preview.json()["data"]["run_attempt_id"]

    # Rejected final runs are also durable attempts, even while the version is a draft.
    rejected_final = client.post(
        f"/api/v1/recipes/{recipe_id}/run?is_preview=false", headers=auth_headers
    )
    assert rejected_final.status_code == 400

    next_payload = json.loads(json.dumps(recipe_payload))
    next_payload["nodes"][0]["params"]["gamma"] = 1.5
    version_response = client.post(
        f"/api/v1/recipes/{recipe_id}/versions",
        headers=auth_headers,
        json=next_payload,
    )
    assert version_response.status_code == 200, version_response.text
    assert version_response.json()["version_number"] == 2
    preview_v2 = client.post(
        f"/api/v1/recipes/{recipe_id}/run?is_preview=true", headers=auth_headers
    )
    assert preview_v2.status_code == 200, preview_v2.text
    assert preview_v2.json()["data"]["recipe_version_number"] == 2

    versions_response = client.get(
        f"/api/v1/recipes/{recipe_id}/versions", headers=auth_headers
    )
    assert versions_response.status_code == 200
    versions = versions_response.json()["versions"]
    assert [version["status"] for version in versions] == ["ABANDONED", "DRAFT"]
    assert versions[0]["recipe_hash"] == original_hash
    assert versions[0]["recipe_dag"]["nodes"][0]["params"]["gamma"] == 1.0
    assert versions[1]["recipe_dag"]["nodes"][0]["params"]["gamma"] == 1.5

    attempts_response = client.get(
        f"/api/v1/recipes/{recipe_id}/attempts", headers=auth_headers
    )
    assert attempts_response.status_code == 200
    attempts = attempts_response.json()["attempts"]
    assert len(attempts) == 3
    assert {attempt["version_number"] for attempt in attempts} == {1, 2}
    assert {attempt["recipe_hash"] for attempt in attempts} == {
        versions[0]["recipe_hash"], versions[1]["recipe_hash"]
    }
    assert {attempt["status"] for attempt in attempts} == {"SUCCEEDED", "FAILED"}
    assert any(attempt["attempt_id"] == preview_attempt_id for attempt in attempts)
    assert all(attempt["finished_at"] is not None for attempt in attempts)
    assert all(
        attempt["recipe_version_id"] == versions[attempt["version_number"] - 1]["version_id"]
        for attempt in attempts
    )
    assert all(
        attempt["output_hash"]
        for attempt in attempts
        if attempt["status"] == "SUCCEEDED"
    )


def test_api_intake_role_authorization_and_streaming_hash(sample_video):
    """Task A7: Reject spoofed headers, enforce signed JWTs, check roles, and bind officer identity."""
    from cctv_forensics.shared.crypto import hash_file_dual_streaming

    uid = uuid.uuid4().hex[:8]
    case_id = f"CASE-AUTH-{uid}"
    evidence_id = f"EVID-AUTH-{uid}"

    # 1. Missing Authorization token -> 401
    with open(sample_video, "rb") as f:
        res_no_auth = client.post(
            "/api/v1/evidence/intake",
            headers={"X-User-Role": "Administrator", "X-User-Name": "Spoofed Admin"},
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("no_auth.mp4", f, "video/mp4")}
        )
    assert res_no_auth.status_code == 401

    # 2. Tampered token -> 401
    valid_token = create_access_token("USER-01", "Officer Smith", ["Acquirer"])
    tampered_token = valid_token[:-4] + "ffff"
    with open(sample_video, "rb") as f:
        res_tampered = client.post(
            "/api/v1/evidence/intake",
            headers={"Authorization": f"Bearer {tampered_token}"},
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("tampered.mp4", f, "video/mp4")}
        )
    assert res_tampered.status_code == 401

    # 3. Unauthorized role (e.g. 'Viewer') inside signed JWT -> 403
    viewer_headers = get_auth_headers(roles=["Viewer"], user_id="USER-VIEWER", name="Analyst Smith")
    with open(sample_video, "rb") as f:
        res_unauth = client.post(
            "/api/v1/evidence/intake",
            headers=viewer_headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("unauth.mp4", f, "video/mp4")}
        )
    assert res_unauth.status_code == 403
    assert "Access Denied" in res_unauth.json()["detail"]

    # 4. Upload with authorized role 'Acquirer' in signed JWT -> 200
    acquirer_headers = get_auth_headers(roles=["Acquirer"], user_id="USER-ACQ-99", name="Insp. Sharma")
    with open(sample_video, "rb") as f:
        res_auth = client.post(
            "/api/v1/evidence/intake",
            headers=acquirer_headers,
            data={"case_id": case_id, "evidence_id": evidence_id},
            files={"file": ("auth.mp4", f, "video/mp4")}
        )
    assert res_auth.status_code == 200
    res_json = res_auth.json()
    assert res_json["status"] == "SUCCESS"
    assert res_json["data"]["acquired_by_user_id"] == "USER-ACQ-99"

    # 5. Assert on-the-fly streaming computed hash matches independent file hash
    streaming_sha256 = res_json["data"]["streaming_sha256_verified"]
    expected_sha256, _ = hash_file_dual_streaming(sample_video)
    assert streaming_sha256 == expected_sha256


@pytest.mark.integration
def test_asgi_2gb_upload_stream_stays_under_200mb_rss(tmp_path, monkeypatch):
    """Stream a sparse 2 GiB multipart body through the actual ASGI upload route."""
    import hashlib
    import os
    import threading
    import time

    large_file = tmp_path / "large_2gb_request.bin"
    target_size = int(os.getenv("M11_TEST_SIZE_BYTES", str(2 * 1024 * 1024 * 1024)))
    assert target_size >= 200 * 1024 * 1024, "memory test payload must exceed the 200 MiB RSS bound"
    header = b"CCTV ASGI 2 GiB streaming memory test\n"
    zeros = bytes(1024 * 1024)
    h256 = hashlib.sha256(header)
    h3_256 = hashlib.sha3_256(header)
    with large_file.open("wb") as output:
        output.write(header)
        output.truncate(target_size)
    remaining = target_size - len(header)
    while remaining:
        chunk_size = min(len(zeros), remaining)
        chunk = zeros[:chunk_size]
        h256.update(chunk)
        h3_256.update(chunk)
        remaining -= chunk_size

    calls = {}

    def record_streamed_intake(self, **kwargs):
        staged_path = Path(kwargs["source_path"])
        calls["staged_size"] = staged_path.stat().st_size
        calls["precomputed_hashes"] = kwargs["precomputed_hashes"]
        calls["staged_path"] = staged_path
        return {
            "file_sha256": kwargs["precomputed_hashes"][0],
            "file_sha3_256": kwargs["precomputed_hashes"][1],
            "total_frames": 0,
        }

    monkeypatch.setattr(
        "cctv_forensics.api.routes.intake.IntakeService.process_evidence_intake",
        record_streamed_intake,
    )

    process = psutil.Process()
    rss_before = process.memory_info().rss
    max_rss = [rss_before]
    stop_sampling = threading.Event()

    def sample_rss():
        while not stop_sampling.is_set():
            max_rss[0] = max(max_rss[0], process.memory_info().rss)
            time.sleep(0.01)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    suffix = uuid.uuid4().hex[:12]
    boundary = f"m11-{suffix}"
    case_id = f"CASE-M11-{suffix}"
    evidence_id = f"EVID-M11-{suffix}"
    fields = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"case_id\"\r\n\r\n{case_id}\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"evidence_id\"\r\n\r\n{evidence_id}\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"large.bin\"\r\n"
        "Content-Type: application/octet-stream\r\n\r\n",
    ]
    prefix = "".join(fields).encode("ascii")
    suffix_bytes = f"\r\n--{boundary}--\r\n".encode("ascii")

    class MultipartBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield prefix
            with large_file.open("rb") as uploaded:
                while chunk := uploaded.read(1024 * 1024):
                    yield chunk
            yield suffix_bytes

        async def aclose(self):
            return None

    content_length = len(prefix) + target_size + len(suffix_bytes)
    response = client.post(
        "/api/v1/evidence/intake",
        headers={
            **get_auth_headers(user_id=f"M11-{suffix}"),
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(content_length),
        },
        content=MultipartBody(),
    )
    stop_sampling.set()
    sampler.join(timeout=2)
    max_rss[0] = max(max_rss[0], process.memory_info().rss)

    assert response.status_code == 200, response.text
    assert calls["staged_size"] == target_size
    assert calls["precomputed_hashes"] == (h256.hexdigest(), h3_256.hexdigest(), target_size)
    assert not calls["staged_path"].exists(), "staged upload should be removed after intake"
    peak_growth_mb = (max_rss[0] - rss_before) / (1024 * 1024)
    print(f"ASGI upload bytes={target_size}, peak_RSS_growth_MiB={peak_growth_mb:.2f}")
    assert peak_growth_mb < 200.0, f"ASGI upload RSS grew by {peak_growth_mb:.2f} MiB"


def test_auth_rejects_expired_wrong_audience_and_unauthenticated_routes():
    import hashlib
    import hmac
    import json
    import os
    import subprocess
    import sys
    from fastapi import HTTPException
    from cctv_forensics.api.auth import JWT_SECRET, _base64url_decode, _base64url_encode, verify_access_token

    expired = create_access_token("expired-user", "Expired", ["Acquirer"], expires_in_seconds=-1)
    with pytest.raises(HTTPException) as exp_error:
        verify_access_token(expired)
    assert exp_error.value.status_code == 401
    assert "expired" in exp_error.value.detail.lower()

    valid = create_access_token("wrong-aud", "Wrong Audience", ["Acquirer"])
    header_b64, payload_b64, _ = valid.split(".")
    payload = json.loads(_base64url_decode(payload_b64))
    payload["aud"] = "other-service"
    payload_b64 = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    message = f"{header_b64}.{payload_b64}".encode("utf-8")
    signature = _base64url_encode(hmac.new(JWT_SECRET.encode("utf-8"), message, hashlib.sha256).digest())
    wrong_aud = f"{header_b64}.{payload_b64}.{signature}"
    with pytest.raises(HTTPException) as aud_error:
        verify_access_token(wrong_aud)
    assert aud_error.value.status_code == 401
    assert "audience" in aud_error.value.detail.lower()

    unauthenticated = client.get("/api/v1/evidence/NOT-FOUND/streams")
    assert unauthenticated.status_code == 401

    env = os.environ.copy()
    env.pop("JWT_SECRET", None)
    no_secret = subprocess.run(
        [sys.executable, "-c", "from cctv_forensics.shared.config import settings"],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
    )
    assert no_secret.returncode != 0
    assert "JWT_SECRET must be configured" in no_secret.stderr


def test_eddsa_access_token_verifies_with_public_key_only_and_rejects_mutation(tmp_path, monkeypatch):
    import json
    import time
    from fastapi import HTTPException
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import cctv_forensics.api.auth as auth

    private_key = Ed25519PrivateKey.generate()
    public_path = tmp_path / "jwt-ed25519-public.pem"
    public_path.write_bytes(
        private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    monkeypatch.setattr(auth, "JWT_EDDSA_PUBLIC_KEY_FILE", public_path)
    header = {"alg": "EdDSA", "typ": "JWT"}
    payload = {
        "iss": auth.JWT_ISSUER,
        "aud": auth.JWT_AUDIENCE,
        "sub": "eddsa-verifier-only",
        "name": "External issuer",
        "roles": ["Viewer"],
        "iat": int(time.time()),
        "exp": int(time.time()) + 120,
    }
    message = (
        f"{auth._base64url_encode(json.dumps(header, separators=(',', ':')).encode())}."
        f"{auth._base64url_encode(json.dumps(payload, separators=(',', ':')).encode())}"
    ).encode()
    signature = private_key.sign(message)
    token = message.decode() + "." + auth._base64url_encode(signature)
    assert auth.verify_access_token(token).user_id == "eddsa-verifier-only"

    bad_signature = bytes([signature[0] ^ 1]) + signature[1:]
    tampered = message.decode() + "." + auth._base64url_encode(bad_signature)
    with pytest.raises(HTTPException) as rejected:
        auth.verify_access_token(tampered)
    assert rejected.value.status_code == 401

    monkeypatch.setattr(auth, "JWT_EDDSA_PUBLIC_KEY_FILE", None)
    with pytest.raises(HTTPException, match="verification key is unavailable"):
        auth.verify_access_token(token)


