-- Forensic Database Schema DDL with PostgreSQL Insert-Only Audit Log Rules

CREATE TABLE IF NOT EXISTS cases (
    id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    description TEXT,
    investigator_name VARCHAR(128) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_objects (
    id VARCHAR(64) PRIMARY KEY,
    case_id VARCHAR(64) REFERENCES cases(id) ON DELETE RESTRICT,
    original_filename VARCHAR(255) NOT NULL,
    media_type VARCHAR(64) DEFAULT 'video/mp4' NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    sha256_hash VARCHAR(64) NOT NULL,
    sha3_256_hash VARCHAR(64) NOT NULL,
    storage_path VARCHAR(512) NOT NULL,
    snapshot_id VARCHAR(64),
    snapshot_metadata_json TEXT,
    storage_lock_status VARCHAR(32) DEFAULT 'unknown' NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS stream_metadata (
    id SERIAL PRIMARY KEY,
    evidence_id VARCHAR(64) UNIQUE REFERENCES evidence_objects(id) ON DELETE CASCADE,
    codec_name VARCHAR(64) NOT NULL,
    width INT NOT NULL,
    height INT NOT NULL,
    fps DOUBLE PRECISION NOT NULL,
    total_frames INT NOT NULL,
    duration_seconds DOUBLE PRECISION NOT NULL,
    scan_type VARCHAR(32) DEFAULT 'progressive' NOT NULL,
    color_space VARCHAR(64) DEFAULT 'bt709',
    bitrate BIGINT,
    raw_metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frame_hashes (
    id BIGSERIAL PRIMARY KEY,
    evidence_id VARCHAR(64) REFERENCES evidence_objects(id) ON DELETE CASCADE,
    frame_index BIGINT NOT NULL,
    pts BIGINT NOT NULL,
    dts BIGINT,
    packet_size INT NOT NULL,
    packet_hash VARCHAR(64) NOT NULL,
    decoded_hash VARCHAR(64) NOT NULL,
    chain_hash VARCHAR(64) NOT NULL,
    CONSTRAINT uq_evidence_frame_idx UNIQUE (evidence_id, frame_index)
);

CREATE INDEX IF NOT EXISTS ix_frame_hashes_lookup ON frame_hashes (evidence_id, frame_index);

CREATE TABLE IF NOT EXISTS evidence_manifests (
    id SERIAL PRIMARY KEY,
    evidence_id VARCHAR(64) UNIQUE REFERENCES evidence_objects(id) ON DELETE RESTRICT,
    version VARCHAR(32) DEFAULT 'CCTVFORENSIC-v1' NOT NULL,
    chain_root VARCHAR(64) NOT NULL,
    merkle_root VARCHAR(64) NOT NULL,
    total_frames BIGINT NOT NULL,
    pinned_decoder VARCHAR(128) NOT NULL,
    signature_hex VARCHAR(128) NOT NULL,
    public_key_pem TEXT NOT NULL,
    tsa_token_hex TEXT,
    retention_policy_json TEXT,
    packet_ranges_json TEXT,
    snapshot_metadata_json TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS signer_registry (
    id BIGSERIAL PRIMARY KEY,
    key_id VARCHAR(64) UNIQUE NOT NULL,
    fingerprint_sha256 VARCHAR(64) UNIQUE NOT NULL,
    user_id VARCHAR(128) NOT NULL,
    public_key_pem TEXT NOT NULL,
    status VARCHAR(16) NOT NULL DEFAULT 'ACTIVE',
    valid_from TIMESTAMP WITH TIME ZONE NOT NULL,
    valid_to TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_signer_registry_user_id ON signer_registry (user_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    seq BIGINT NOT NULL,
    case_id VARCHAR(64) REFERENCES cases(id) ON DELETE RESTRICT,
    prev_entry_hash VARCHAR(64) NOT NULL,
    entry_hash VARCHAR(64) UNIQUE NOT NULL,
    action VARCHAR(128) NOT NULL,
    actor VARCHAR(128) NOT NULL,
    details_json TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT uq_case_audit_seq UNIQUE (case_id, seq)
);

-- PostgreSQL trigger as second barrier
CREATE OR REPLACE FUNCTION trg_audit_logs_immutable()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Forensic Audit Log is immutable and insert-only. UPDATE and DELETE are prohibited.';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_immutable ON audit_logs;
CREATE TRIGGER trg_audit_immutable
BEFORE UPDATE OR DELETE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION trg_audit_logs_immutable();

-- Application role with INSERT & SELECT ONLY (no UPDATE, DELETE, TRUNCATE).
-- The migration caller supplies a test/deployment-managed password via psql -v.
SELECT set_config('cctv.app_role_password', :'app_role_password', false);

DO $$
DECLARE
    app_password TEXT := current_setting('cctv.app_role_password', true);
BEGIN
    IF app_password IS NULL OR length(app_password) < 32 THEN
        RAISE EXCEPTION 'app_role_password must be supplied and contain at least 32 characters';
    END IF;

    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'cctv_app_user') THEN
        EXECUTE format(
            'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS NOREPLICATION PASSWORD %L',
            'cctv_app_user', app_password
        );
    ELSE
        EXECUTE format(
            'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS NOREPLICATION PASSWORD %L',
            'cctv_app_user', app_password
        );
    END IF;
END
$$;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO cctv_app_user;
REVOKE ALL ON audit_logs FROM PUBLIC, cctv_app_user;
GRANT SELECT, INSERT ON audit_logs TO cctv_app_user;
REVOKE UPDATE, DELETE, TRUNCATE ON audit_logs FROM cctv_app_user;
REVOKE ALL ON SEQUENCE audit_logs_id_seq FROM PUBLIC, cctv_app_user;
GRANT USAGE, SELECT ON SEQUENCE audit_logs_id_seq TO cctv_app_user;

CREATE TABLE IF NOT EXISTS recipes (
    id VARCHAR(64) PRIMARY KEY,
    case_id VARCHAR(64) REFERENCES cases(id) ON DELETE RESTRICT,
    evidence_id VARCHAR(64) REFERENCES evidence_objects(id) ON DELETE RESTRICT,
    name VARCHAR(128) NOT NULL,
    tier VARCHAR(32) DEFAULT 'evidentiary' NOT NULL,
    determinism_class VARCHAR(16) DEFAULT 'D0' NOT NULL,
    is_sealed BOOLEAN DEFAULT FALSE NOT NULL,
    current_version_number INTEGER DEFAULT 1 NOT NULL,
    recipe_hash VARCHAR(64) NOT NULL,
    signature_hex VARCHAR(128),
    signer_key_id VARCHAR(64),
    dag_json TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    sealed_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS ix_recipes_signer_key_id ON recipes (signer_key_id);
ALTER TABLE recipes ADD COLUMN IF NOT EXISTS current_version_number INTEGER DEFAULT 1 NOT NULL;

CREATE TABLE IF NOT EXISTS recipe_version (
    id VARCHAR(64) PRIMARY KEY,
    recipe_id VARCHAR(64) NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
    recipe_hash VARCHAR(64) NOT NULL,
    dag_json TEXT NOT NULL,
    signature_hex VARCHAR(128),
    signer_key_id VARCHAR(64),
    created_by VARCHAR(128) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    sealed_at TIMESTAMP WITH TIME ZONE,
    abandoned_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT uq_recipe_version_number UNIQUE (recipe_id, version_number),
    CONSTRAINT ck_recipe_version_status CHECK (status IN ('DRAFT', 'SEALED', 'ABANDONED'))
);

CREATE INDEX IF NOT EXISTS ix_recipe_version_recipe_status ON recipe_version (recipe_id, status);

CREATE TABLE IF NOT EXISTS run_attempt (
    id VARCHAR(64) PRIMARY KEY,
    recipe_id VARCHAR(64) NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
    recipe_version_id VARCHAR(64) NOT NULL REFERENCES recipe_version(id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL,
    is_preview BOOLEAN NOT NULL,
    status VARCHAR(16) NOT NULL DEFAULT 'RUNNING',
    recipe_hash VARCHAR(64) NOT NULL,
    operator VARCHAR(128) NOT NULL,
    output_hash VARCHAR(64),
    error_message TEXT,
    started_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    finished_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT ck_run_attempt_status CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED'))
);

CREATE INDEX IF NOT EXISTS ix_run_attempt_recipe_started ON run_attempt (recipe_id, started_at);
CREATE INDEX IF NOT EXISTS ix_run_attempt_version ON run_attempt (recipe_version_id);

CREATE TABLE IF NOT EXISTS derived_artifacts (
    id VARCHAR(64) PRIMARY KEY,
    evidence_id VARCHAR(64) REFERENCES evidence_objects(id) ON DELETE RESTRICT,
    recipe_id VARCHAR(64) REFERENCES recipes(id) ON DELETE CASCADE,
    run_attempt_id VARCHAR(64) REFERENCES run_attempt(id) ON DELETE SET NULL,
    node_id VARCHAR(64) NOT NULL,
    artifact_type VARCHAR(64) NOT NULL,
    tier VARCHAR(32) NOT NULL,
    determinism_class VARCHAR(16) NOT NULL,
    recipe_hash VARCHAR(64),
    parent_hash VARCHAR(64),
    output_hash VARCHAR(64),
    node_hash VARCHAR(64),
    sha256_hash VARCHAR(64) NOT NULL,
    storage_path VARCHAR(512) NOT NULL,
    operator VARCHAR(128) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL
);

ALTER TABLE derived_artifacts ADD COLUMN IF NOT EXISTS run_attempt_id VARCHAR(64) REFERENCES run_attempt(id) ON DELETE SET NULL;
ALTER TABLE derived_artifacts ADD COLUMN IF NOT EXISTS recipe_hash VARCHAR(64);
ALTER TABLE derived_artifacts ADD COLUMN IF NOT EXISTS parent_hash VARCHAR(64);
ALTER TABLE derived_artifacts ADD COLUMN IF NOT EXISTS output_hash VARCHAR(64);
ALTER TABLE derived_artifacts ADD COLUMN IF NOT EXISTS node_hash VARCHAR(64);
CREATE INDEX IF NOT EXISTS ix_derived_artifacts_run_attempt_id ON derived_artifacts (run_attempt_id);

CREATE TABLE IF NOT EXISTS processing_jobs (
    id VARCHAR(64) PRIMARY KEY,
    recipe_id VARCHAR(64) NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
    recipe_version_id VARCHAR(64) NOT NULL REFERENCES recipe_version(id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL,
    case_id VARCHAR(64) NOT NULL REFERENCES cases(id) ON DELETE RESTRICT,
    evidence_id VARCHAR(64) NOT NULL REFERENCES evidence_objects(id) ON DELETE RESTRICT,
    is_preview BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(16) NOT NULL DEFAULT 'QUEUED',
    requested_by VARCHAR(128) NOT NULL,
    worker_pid INTEGER,
    worker_workdir VARCHAR(512),
    run_attempt_id VARCHAR(64) REFERENCES run_attempt(id) ON DELETE SET NULL,
    result_json TEXT,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    started_at TIMESTAMP WITH TIME ZONE,
    finished_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT ck_processing_job_status CHECK (status IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED'))
);

CREATE INDEX IF NOT EXISTS ix_processing_jobs_status_created ON processing_jobs (status, created_at);
