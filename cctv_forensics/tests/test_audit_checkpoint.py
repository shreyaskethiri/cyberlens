"""Synthetic tests for signed audit checkpoints and an independent-anchor contract."""

import copy
import hashlib
import json
from datetime import datetime, timezone

from cryptography.hazmat.primitives.asymmetric import ed25519

from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m2_integrity.audit_checkpoint import (
    CHECKPOINT_SCHEMA,
    CheckpointConfigurationError,
    IndependentAnchorUnavailable,
    create_audit_checkpoint,
    load_checkpoint_signing_config,
    publish_audit_checkpoint,
    verify_audit_checkpoints,
    verify_anchored_audit,
)
from cctv_forensics.shared.crypto import export_public_key_pem


class MemoryExternalAnchor:
    """Test double only. Not an independently administered production anchor."""
    def __init__(self):
        self.items = {}

    def append_checkpoint(self, checkpoint_id, canonical_envelope):
        if checkpoint_id in self.items:
            raise ValueError("checkpoint is immutable")
        self.items[checkpoint_id] = canonical_envelope

    def list_checkpoints(self, case_id, audit_chain_id):
        decoded = [json.loads(raw) for raw in self.items.values()]
        matching = [item for item in decoded if item["payload"]["case_id"] == case_id and item["payload"]["audit_chain_id"] == audit_chain_id]
        matching.sort(key=lambda item: item["payload"]["checkpoint_index"])
        return [json.dumps(item, sort_keys=True, separators=(",", ":")).encode() for item in matching]


class UnavailableAnchor:
    def append_checkpoint(self, *_args):
        raise OSError("unavailable")

    def list_checkpoints(self, *_args):
        raise OSError("unavailable")


def _key_and_trust():
    key = ed25519.Ed25519PrivateKey.generate()
    pem = export_public_key_pem(key.public_key()).decode("utf-8")
    return key, {"test-audit-key": pem}


def _append(db, case_id, count):
    logger = ForensicAuditLogger(db, case_id)
    for index in range(count):
        logger.log_event("SYNTHETIC_TEST_EVENT", "test-actor", {"n": index + 1})


def test_publish_and_verify_signed_checkpoint_via_external_anchor(temp_db_session):
    case_id = "CASE-CHECKPOINT-VALID"
    _append(temp_db_session, case_id, 2)
    key, trust = _key_and_trust()
    anchor = MemoryExternalAnchor()

    published = publish_audit_checkpoint(
        temp_db_session, case_id, key, "test-audit-key", anchor, trust
    )
    assert published["verification"]["is_valid"] is True
    assert published["verification"]["status"] == "TRUSTED_EXTERNAL_CHECKPOINT"
    verified = verify_anchored_audit(temp_db_session, case_id, anchor, trust)
    assert verified["is_valid"] is True
    assert verified["latest_seq"] == 2


def test_modified_checkpoint_payload_and_signature_fail(temp_db_session):
    case_id = "CASE-CHECKPOINT-MUTATION"
    _append(temp_db_session, case_id, 1)
    key, trust = _key_and_trust()
    from cctv_forensics.m2_integrity.audit_checkpoint import audit_records_from_session
    records = audit_records_from_session(temp_db_session, case_id)
    checkpoint = create_audit_checkpoint(case_id, records, key, "test-audit-key")

    changed_payload = copy.deepcopy(checkpoint)
    changed_payload["payload"]["latest_seq"] = 2
    result = verify_audit_checkpoints([changed_payload], records, trust)
    assert result["is_valid"] is False
    assert result["status"] == "AUDIT_CHECKPOINT_SIGNATURE_INVALID"

    changed_signature = copy.deepcopy(checkpoint)
    changed_signature["signature_hex"] = "0" * 128
    result = verify_audit_checkpoints([changed_signature], records, trust)
    assert result["is_valid"] is False
    assert result["status"] == "AUDIT_CHECKPOINT_SIGNATURE_INVALID"


def test_unknown_and_missing_checkpoint_trust_fail(temp_db_session):
    case_id = "CASE-CHECKPOINT-TRUST"
    _append(temp_db_session, case_id, 1)
    key, trust = _key_and_trust()
    from cctv_forensics.m2_integrity.audit_checkpoint import audit_records_from_session
    records = audit_records_from_session(temp_db_session, case_id)
    checkpoint = create_audit_checkpoint(case_id, records, key, "test-audit-key")
    assert verify_audit_checkpoints([checkpoint], records, None)["status"] == "AUDIT_CHECKPOINT_TRUST_MISSING"
    assert verify_audit_checkpoints([checkpoint], records, {"other": trust["test-audit-key"]})["status"] == "AUDIT_CHECKPOINT_KEY_UNKNOWN"


def test_modified_deleted_and_reordered_audit_records_fail_checkpoint_check(temp_db_session):
    case_id = "CASE-CHECKPOINT-RECORDS"
    _append(temp_db_session, case_id, 3)
    key, trust = _key_and_trust()
    from cctv_forensics.m2_integrity.audit_checkpoint import audit_records_from_session
    records = audit_records_from_session(temp_db_session, case_id)
    checkpoint = create_audit_checkpoint(case_id, records, key, "test-audit-key")

    altered = copy.deepcopy(records)
    altered[0]["details_json"] = altered[0]["details_json"].replace("test-actor", "changed")
    assert verify_audit_checkpoints([checkpoint], altered, trust)["status"] == "AUDIT_CHAIN_BROKEN"

    deleted = [records[0], records[2]]
    assert verify_audit_checkpoints([checkpoint], deleted, trust)["status"] == "AUDIT_CHAIN_BROKEN"

    reordered = [records[1], records[0], records[2]]
    assert verify_audit_checkpoints([checkpoint], reordered, trust)["status"] == "AUDIT_CHAIN_BROKEN"


def test_older_checkpoint_is_stale_and_newer_history_verifies(temp_db_session):
    case_id = "CASE-CHECKPOINT-ROLLBACK"
    _append(temp_db_session, case_id, 1)
    key, trust = _key_and_trust()
    from cctv_forensics.m2_integrity.audit_checkpoint import audit_records_from_session
    first_records = audit_records_from_session(temp_db_session, case_id)
    first = create_audit_checkpoint(case_id, first_records, key, "test-audit-key")

    _append(temp_db_session, case_id, 1)
    all_records = audit_records_from_session(temp_db_session, case_id)
    second = create_audit_checkpoint(
        case_id, all_records, key, "test-audit-key", prior_checkpoints=[first], trusted_public_keys=trust
    )
    assert verify_audit_checkpoints([first, second], all_records, trust)["is_valid"] is True
    assert verify_audit_checkpoints([first], all_records, trust)["status"] == "AUDIT_CHECKPOINT_STALE"
    assert verify_audit_checkpoints([second, first], all_records, trust)["status"] == "AUDIT_CHECKPOINT_REPLAY_OR_ORDER_ERROR"


def test_missing_checkpoint_and_database_only_checkpoint_do_not_prove_anchor(temp_db_session):
    case_id = "CASE-CHECKPOINT-MISSING"
    _append(temp_db_session, case_id, 1)
    _, trust = _key_and_trust()
    result = verify_audit_checkpoints([], [], trust)
    assert result["status"] == "AUDIT_CHECKPOINT_MISSING"
    # No checkpoint model/table is added: local database presence alone cannot satisfy this API.
    assert "AuditCheckpoint" not in __import__("cctv_forensics.database.models", fromlist=["AuditCheckpoint"]).__dict__


def test_anchor_unavailable_is_reported_not_downgraded(temp_db_session):
    result = verify_anchored_audit(temp_db_session, "CASE-NO-ANCHOR", UnavailableAnchor(), {"x": "not a pem"})
    assert result["is_valid"] is False
    assert result["status"] == "EXTERNAL_ANCHOR_UNAVAILABLE"


def test_schema_version_and_canonical_serialization_are_enforced(temp_db_session):
    case_id = "CASE-CHECKPOINT-SCHEMA"
    _append(temp_db_session, case_id, 1)
    key, trust = _key_and_trust()
    from cctv_forensics.m2_integrity.audit_checkpoint import audit_records_from_session
    records = audit_records_from_session(temp_db_session, case_id)
    fixed_time = datetime(2026, 1, 2, tzinfo=timezone.utc)
    first = create_audit_checkpoint(case_id, records, key, "test-audit-key", created_at=fixed_time)
    second = create_audit_checkpoint(case_id, records, key, "test-audit-key", created_at=fixed_time)
    assert first == second
    assert first["payload"]["schema_version"] == CHECKPOINT_SCHEMA
    assert verify_audit_checkpoints([first], records, trust)["is_valid"] is True

    incompatible = copy.deepcopy(first)
    incompatible["payload"]["schema_version"] = "future-schema"
    assert verify_audit_checkpoints([incompatible], records, trust)["status"] == "AUDIT_CHECKPOINT_SCHEMA_UNSUPPORTED"


def test_signing_configuration_fails_without_explicit_key():
    try:
        load_checkpoint_signing_config({})
    except CheckpointConfigurationError:
        pass
    else:
        raise AssertionError("missing key configuration must fail closed")
