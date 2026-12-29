"""
Database engine and session management.
"""

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, Session
import uuid
from cctv_forensics.shared.config import settings
from cctv_forensics.database.models import Base, Recipe, RecipeVersion

# Support SQLite connect args if sqlite is used
connect_args = {"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables in database and install audit protection triggers."""
    Base.metadata.create_all(bind=engine)
    # Small additive migrations for existing local databases.
    recipe_columns = {column["name"] for column in inspect(engine).get_columns("recipes")}
    if "signer_key_id" not in recipe_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE recipes ADD COLUMN signer_key_id VARCHAR(64)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_recipes_signer_key_id ON recipes (signer_key_id)"))
    if "current_version_number" not in recipe_columns:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE recipes ADD COLUMN current_version_number INTEGER NOT NULL DEFAULT 1"
            ))
    manifest_columns = {column["name"] for column in inspect(engine).get_columns("evidence_manifests")}
    if "retention_policy_json" not in manifest_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evidence_manifests ADD COLUMN retention_policy_json TEXT"))
    if "packet_ranges_json" not in manifest_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evidence_manifests ADD COLUMN packet_ranges_json TEXT"))
    if "snapshot_metadata_json" not in manifest_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evidence_manifests ADD COLUMN snapshot_metadata_json TEXT"))
    evidence_columns = {column["name"] for column in inspect(engine).get_columns("evidence_objects")}
    if "snapshot_id" not in evidence_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evidence_objects ADD COLUMN snapshot_id VARCHAR(64)"))
    if "snapshot_metadata_json" not in evidence_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evidence_objects ADD COLUMN snapshot_metadata_json TEXT"))

    artifact_columns = {column["name"] for column in inspect(engine).get_columns("derived_artifacts")}
    if "run_attempt_id" not in artifact_columns:
        with engine.begin() as conn:
            conn.execute(text(
                "ALTER TABLE derived_artifacts ADD COLUMN run_attempt_id VARCHAR(64) "
                "REFERENCES run_attempt(id) ON DELETE SET NULL"
            ))
    for column in ("recipe_hash", "parent_hash", "output_hash", "node_hash"):
        if column not in artifact_columns:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE derived_artifacts ADD COLUMN {column} VARCHAR(64)"))
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_derived_artifacts_run_attempt_id "
            "ON derived_artifacts (run_attempt_id)"
        ))

    db = SessionLocal()
    try:
        for recipe in db.query(Recipe).all():
            if not recipe.current_version_number:
                recipe.current_version_number = 1
            existing = db.query(RecipeVersion).filter_by(
                recipe_id=recipe.id,
                version_number=recipe.current_version_number,
            ).first()
            if existing:
                continue
            db.add(RecipeVersion(
                id=uuid.uuid4().hex,
                recipe_id=recipe.id,
                version_number=recipe.current_version_number,
                status="SEALED" if recipe.is_sealed else "DRAFT",
                recipe_hash=recipe.recipe_hash,
                dag_json=recipe.dag_json,
                signature_hex=recipe.signature_hex,
                signer_key_id=recipe.signer_key_id,
                created_by="legacy-migration",
                created_at=recipe.created_at,
                sealed_at=recipe.sealed_at,
            ))
        db.commit()
    finally:
        db.close()
    install_audit_triggers()


def install_audit_triggers():
    """
    Install database trigger on `audit_logs` to enforce append-only behavior (prohibit UPDATE and DELETE).
    Supports both SQLite (local development) and PostgreSQL (production deployment).
    """
    with engine.connect() as conn:
        if "sqlite" in settings.DATABASE_URL:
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
        elif "postgres" in settings.DATABASE_URL:
            conn.execute(
                __import__("sqlalchemy").text("""
                CREATE OR REPLACE FUNCTION audit_logs_no_update_delete()
                RETURNS TRIGGER AS $$
                BEGIN
                    RAISE EXCEPTION 'Forensic Audit Log is insert-only. % operation prohibited.', TG_OP;
                END;
                $$ LANGUAGE plpgsql;
                """)
            )
            conn.execute(
                __import__("sqlalchemy").text("""
                DROP TRIGGER IF EXISTS trg_audit_logs_no_update ON audit_logs;
                CREATE TRIGGER trg_audit_logs_no_update
                BEFORE UPDATE ON audit_logs
                FOR EACH ROW EXECUTE FUNCTION audit_logs_no_update_delete();
                """)
            )
            conn.execute(
                __import__("sqlalchemy").text("""
                DROP TRIGGER IF EXISTS trg_audit_logs_no_delete ON audit_logs;
                CREATE TRIGGER trg_audit_logs_no_delete
                BEFORE DELETE ON audit_logs
                FOR EACH ROW EXECUTE FUNCTION audit_logs_no_update_delete();
                """)
            )
            conn.commit()



def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()

