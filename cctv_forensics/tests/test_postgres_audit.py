"""
Task A6: PostgreSQL Audit Log and Append-Only Trigger Verification.
Tests cryptographic hash chain verification, trigger enforcement against UPDATE/DELETE,
and chain breakage detection.
Gracefully skips if PostgreSQL is unreachable.
"""

import os
import uuid
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from cctv_forensics.database.models import Base, AuditLog, Case
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.tests.test_safety import UnsafeTestTarget, validate_b04_postgres_url


def _create_case(db, case_id):
    db.add(Case(
        id=case_id,
        title="PostgreSQL audit test case",
        description="Disposable test fixture",
        investigator_name="CI test superuser",
    ))
    db.commit()


def _assert_superuser(db):
    is_superuser = db.execute(text("""
        SELECT rolsuper FROM pg_roles WHERE rolname = current_user
    """)).scalar_one()
    assert is_superuser is True
    actual_user = db.execute(text("SELECT current_user")).scalar_one()
    assert actual_user == "cctv_test_admin"


@pytest.fixture(scope="module")
def postgres_session(request):
    """Establish connection to PostgreSQL or skip if unreachable."""
    try:
        test_url = validate_b04_postgres_url(os.getenv("POSTGRES_TEST_URL", ""), "cctv_test_admin")
    except UnsafeTestTarget as exc:
        pytest.fail(f"PostgreSQL target rejected before connection: {exc}")
    try:
        import psycopg2  # type: ignore
    except ImportError:
        try:
            import asyncpg  # type: ignore
        except ImportError:
            pass

    try:
        engine = create_engine(test_url, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as e:
        if request.config.getoption("--require-integration"):
            pytest.fail(f"REQUIRED integration service PostgreSQL unavailable: {e}")
        pytest.skip(
            f"PostgreSQL test database not available ({e}). "
            "To run, ensure PostgreSQL is running and set POSTGRES_TEST_URL."
        )

    Base.metadata.create_all(bind=engine)

    # Install PostgreSQL triggers
    with engine.connect() as conn:
        conn.execute(
            text("""
            CREATE OR REPLACE FUNCTION audit_logs_no_update_delete()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'Forensic Audit Log is insert-only. % operation prohibited.', TG_OP;
            END;
            $$ LANGUAGE plpgsql;
            """)
        )
        conn.execute(
            text("""
            DROP TRIGGER IF EXISTS trg_audit_logs_no_update ON audit_logs;
            CREATE TRIGGER trg_audit_logs_no_update
            BEFORE UPDATE ON audit_logs
            FOR EACH ROW EXECUTE FUNCTION audit_logs_no_update_delete();
            """)
        )
        conn.execute(
            text("""
            DROP TRIGGER IF EXISTS trg_audit_logs_no_delete ON audit_logs;
            CREATE TRIGGER trg_audit_logs_no_delete
            BEFORE DELETE ON audit_logs
            FOR EACH ROW EXECUTE FUNCTION audit_logs_no_update_delete();
            """)
        )
        conn.commit()

    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


@pytest.fixture(scope="module")
def postgres_app_engine(request):
    """Connect directly as the restricted application role created by migration."""
    app_url = os.getenv("POSTGRES_APP_URL")
    if not app_url:
        message = "POSTGRES_APP_URL is required to test the restricted application role"
        if request.config.getoption("--require-integration"):
            pytest.fail(f"REQUIRED integration configuration missing: {message}")
        pytest.skip(message)
    try:
        validate_b04_postgres_url(app_url, "cctv_app_user")
    except UnsafeTestTarget as exc:
        pytest.fail(f"Restricted PostgreSQL target rejected before connection: {exc}")
    try:
        engine = create_engine(app_url, connect_args={"connect_timeout": 2})
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        if request.config.getoption("--require-integration"):
            pytest.fail(f"REQUIRED restricted PostgreSQL role unavailable: {exc}")
        pytest.skip(f"Restricted PostgreSQL role unavailable ({exc})")
    yield engine
    engine.dispose()


@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_append_only_triggers_block_update_and_delete(postgres_session):
    """Verify PostgreSQL triggers strictly block UPDATE and DELETE."""
    import sqlalchemy.exc

    _assert_superuser(postgres_session)
    case_id = f"CASE-PG-TRIGGER-{uuid.uuid4().hex[:12]}"
    _create_case(postgres_session, case_id)
    logger = ForensicAuditLogger(postgres_session, case_id)
    entry1 = logger.log_event("EVIDENCE_SEALED", "Inspector-Sharma", {"action": "seal"})

    # 1. UPDATE must raise DB Exception
    with pytest.raises(sqlalchemy.exc.DatabaseError, match="prohibited"):
        postgres_session.query(AuditLog).filter(AuditLog.id == entry1.id).update({"actor": "MaliciousAttacker"})
        postgres_session.commit()
    postgres_session.rollback()

    # 2. DELETE must raise DB Exception
    with pytest.raises(sqlalchemy.exc.DatabaseError, match="prohibited"):
        postgres_session.query(AuditLog).filter(AuditLog.id == entry1.id).delete()
        postgres_session.commit()
    postgres_session.rollback()


@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_audit_chain_tamper_detection(postgres_session):
    """As superuser, bypass the trigger and prove stored-entry edits break the chain."""
    _assert_superuser(postgres_session)
    case_id = f"CASE-PG-CHAIN-{uuid.uuid4().hex[:12]}"
    _create_case(postgres_session, case_id)
    logger = ForensicAuditLogger(postgres_session, case_id)
    first = logger.log_event("INGESTION", "Investigator-1", {"file": "feed1.mp4"})
    logger.log_event("HASH_COMPUTED", "System", {"hash": "abc"})

    is_valid, fail_seq, msg = ForensicAuditLogger.verify_case_audit_log(postgres_session, case_id)
    assert is_valid is True
    assert fail_seq is None

    # PostgreSQL superuser bypass is deliberately separate from app-role tests.
    postgres_session.execute(text("ALTER TABLE audit_logs DISABLE TRIGGER USER"))
    postgres_session.commit()
    try:
        postgres_session.execute(
            text("UPDATE audit_logs SET details_json = '{}' WHERE id = :entry_id"),
            {"entry_id": first.id},
        )
        postgres_session.commit()
    finally:
        postgres_session.execute(text("ALTER TABLE audit_logs ENABLE TRIGGER USER"))
        postgres_session.commit()

    is_valid, fail_seq, msg = ForensicAuditLogger.verify_case_audit_log(postgres_session, case_id)
    assert is_valid is False
    assert fail_seq == 1
    assert "hash mismatch" in msg.lower()


@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_restricted_app_role_can_insert_select_only(postgres_session, postgres_app_engine):
    """The app role can append and read audit rows, but cannot alter or truncate them."""
    import sqlalchemy.exc

    case_id = f"CASE-PG-APP-{uuid.uuid4().hex[:12]}"
    _create_case(postgres_session, case_id)
    AppSession = sessionmaker(bind=postgres_app_engine)
    app_session = AppSession()
    try:
        expected_app_user = os.getenv("POSTGRES_APP_USER", "cctv_app_user")
        assert app_session.execute(text("SELECT current_user")).scalar_one() == expected_app_user
        role = app_session.execute(text("""
            SELECT rolsuper, rolcreatedb, rolcreaterole, rolinherit,
                   rolreplication, rolbypassrls
            FROM pg_roles WHERE rolname = current_user
        """)).one()
        assert tuple(role) == (False, False, False, False, False, False)
        assert app_session.execute(text(
            "SELECT has_schema_privilege(current_user, 'public', 'CREATE')"
        )).scalar_one() is False
        assert app_session.execute(text(
            "SELECT has_table_privilege(current_user, 'audit_logs', 'SELECT')"
        )).scalar_one() is True
        assert app_session.execute(text(
            "SELECT has_table_privilege(current_user, 'audit_logs', 'INSERT')"
        )).scalar_one() is True
        for privilege in ("UPDATE", "DELETE", "TRUNCATE"):
            assert app_session.execute(text(
                "SELECT has_table_privilege(current_user, 'audit_logs', :privilege)"
            ), {"privilege": privilege}).scalar_one() is False

        entry = ForensicAuditLogger(app_session, case_id).log_event(
            "APPEND_FROM_RESTRICTED_ROLE", "CI restricted role", {"probe": "insert-select"}
        )
        found = app_session.query(AuditLog).filter(AuditLog.id == entry.id).one()
        assert found.action == "APPEND_FROM_RESTRICTED_ROLE"

        with pytest.raises(sqlalchemy.exc.DatabaseError, match="permission denied"):
            app_session.execute(
                text("UPDATE audit_logs SET actor = 'Denied' WHERE id = :entry_id"),
                {"entry_id": entry.id},
            )
            app_session.commit()
        app_session.rollback()

        with pytest.raises(sqlalchemy.exc.DatabaseError, match="permission denied"):
            app_session.execute(
                text("DELETE FROM audit_logs WHERE id = :entry_id"),
                {"entry_id": entry.id},
            )
            app_session.commit()
        app_session.rollback()

        with pytest.raises(sqlalchemy.exc.DatabaseError, match="permission denied"):
            app_session.execute(text("TRUNCATE TABLE audit_logs"))
            app_session.commit()
        app_session.rollback()
    finally:
        app_session.close()

