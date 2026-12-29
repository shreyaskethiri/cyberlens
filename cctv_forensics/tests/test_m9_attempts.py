"""M9 persistence regression tests for recipe versions and run attempts."""

from cctv_forensics.database.models import Base


def test_recipe_version_and_run_attempt_tables_are_registered():
    assert "recipe_version" in Base.metadata.tables
    assert "run_attempt" in Base.metadata.tables


def test_init_db_migrates_legacy_recipe_and_artifact_rows(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.orm import sessionmaker

    from cctv_forensics.database import session as database_session
    from cctv_forensics.database.models import RecipeVersion

    legacy_engine = create_engine(
        f"sqlite:///{tmp_path / 'legacy.db'}", connect_args={"check_same_thread": False}
    )
    with legacy_engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE recipes (
                id VARCHAR(64) PRIMARY KEY,
                case_id VARCHAR(64) NOT NULL,
                evidence_id VARCHAR(64) NOT NULL,
                name VARCHAR(128) NOT NULL,
                tier VARCHAR(32) NOT NULL,
                determinism_class VARCHAR(16) NOT NULL,
                is_sealed BOOLEAN NOT NULL,
                recipe_hash VARCHAR(64) NOT NULL,
                signature_hex VARCHAR(128),
                signer_key_id VARCHAR(64),
                dag_json TEXT NOT NULL,
                created_at DATETIME NOT NULL,
                sealed_at DATETIME
            )
        """))
        connection.execute(text("""
            CREATE TABLE derived_artifacts (
                id VARCHAR(64) PRIMARY KEY,
                evidence_id VARCHAR(64) NOT NULL,
                recipe_id VARCHAR(64) NOT NULL,
                node_id VARCHAR(64) NOT NULL,
                artifact_type VARCHAR(64) NOT NULL,
                tier VARCHAR(32) NOT NULL,
                determinism_class VARCHAR(16) NOT NULL,
                sha256_hash VARCHAR(64) NOT NULL,
                storage_path VARCHAR(512) NOT NULL,
                operator VARCHAR(128) NOT NULL,
                created_at DATETIME NOT NULL
            )
        """))
        connection.execute(text("""
            INSERT INTO recipes (
                id, case_id, evidence_id, name, tier, determinism_class,
                is_sealed, recipe_hash, dag_json, created_at
            ) VALUES (
                'REC-LEGACY', 'CASE-LEGACY', 'EVID-LEGACY', 'Legacy',
                'evidentiary', 'D0', 0, 'legacy-hash', '{}', :created_at
            )
        """), {"created_at": datetime.now(timezone.utc).isoformat()})

    monkeypatch.setattr(database_session, "engine", legacy_engine)
    monkeypatch.setattr(
        database_session,
        "SessionLocal",
        sessionmaker(autocommit=False, autoflush=False, bind=legacy_engine),
    )
    monkeypatch.setattr(database_session.settings, "DATABASE_URL", "sqlite:///legacy.db")

    database_session.init_db()

    inspector = inspect(legacy_engine)
    assert "current_version_number" in {
        column["name"] for column in inspector.get_columns("recipes")
    }
    assert "run_attempt_id" in {
        column["name"] for column in inspector.get_columns("derived_artifacts")
    }
    assert "ix_derived_artifacts_run_attempt_id" in {
        index["name"] for index in inspector.get_indexes("derived_artifacts")
    }
    migrated_session = database_session.SessionLocal()
    try:
        version = migrated_session.query(RecipeVersion).filter_by(
            recipe_id="REC-LEGACY", version_number=1
        ).one()
        assert version.status == "DRAFT"
        assert version.recipe_hash == "legacy-hash"
        assert version.created_by == "legacy-migration"
    finally:
        migrated_session.close()
