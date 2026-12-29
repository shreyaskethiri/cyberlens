"""
SQLAlchemy ORM models for the Digital Video Forensic Platform.
Supports Case management, Evidence Ingestion, Frame Chains, Merkle Roots,
Append-Only Audit Logs, Non-Destructive Recipes, and Provenance Graph.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Integer, BigInteger, Float, Boolean, Text, ForeignKey, DateTime,
    UniqueConstraint, Index, CheckConstraint,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Case(Base):
    __tablename__ = "cases"

    id = Column(String(64), primary_key=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    investigator_name = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    evidence_objects = relationship("EvidenceObject", back_populates="case", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="case", cascade="all, delete-orphan")


class EvidenceObject(Base):
    __tablename__ = "evidence_objects"

    id = Column(String(64), primary_key=True)
    case_id = Column(String(64), ForeignKey("cases.id"), nullable=False)
    original_filename = Column(String(255), nullable=False)
    media_type = Column(String(64), default="video/mp4", nullable=False)
    file_size_bytes = Column(BigInteger, nullable=False)
    sha256_hash = Column(String(64), nullable=False, index=True)
    sha3_256_hash = Column(String(64), nullable=False)
    storage_path = Column(String(512), nullable=False)
    snapshot_id = Column(String(64), nullable=True)
    snapshot_metadata_json = Column(Text, nullable=True)
    storage_lock_status = Column(String(32), default="unknown", nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    case = relationship("Case", back_populates="evidence_objects")
    stream_metadata = relationship("StreamMetadata", back_populates="evidence", uselist=False, cascade="all, delete-orphan")
    frame_hashes = relationship("FrameHash", back_populates="evidence", cascade="all, delete-orphan")
    manifest = relationship("EvidenceManifest", back_populates="evidence", uselist=False, cascade="all, delete-orphan")
    artifacts = relationship("DerivedArtifact", back_populates="evidence", cascade="all, delete-orphan")
    recipes = relationship("Recipe", back_populates="evidence", cascade="all, delete-orphan")


class StreamMetadata(Base):
    __tablename__ = "stream_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False, unique=True)
    codec_name = Column(String(64), nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    fps = Column(Float, nullable=False)
    total_frames = Column(Integer, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    scan_type = Column(String(32), default="progressive", nullable=False)
    color_space = Column(String(64), default="bt709", nullable=True)
    bitrate = Column(BigInteger, nullable=True)
    raw_metadata_json = Column(Text, nullable=False)

    evidence = relationship("EvidenceObject", back_populates="stream_metadata")


class FrameHash(Base):
    __tablename__ = "frame_hashes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False)
    frame_index = Column(BigInteger, nullable=False)
    pts = Column(BigInteger, nullable=False)
    dts = Column(BigInteger, nullable=True)
    packet_size = Column(Integer, nullable=False)
    packet_hash = Column(String(64), nullable=False)
    decoded_hash = Column(String(64), nullable=False)
    chain_hash = Column(String(64), nullable=False)

    evidence = relationship("EvidenceObject", back_populates="frame_hashes")

    __table_args__ = (
        UniqueConstraint("evidence_id", "frame_index", name="uq_evidence_frame_idx"),
        Index("ix_frame_hashes_lookup", "evidence_id", "frame_index"),
    )


class EvidenceManifest(Base):
    __tablename__ = "evidence_manifests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False, unique=True)
    version = Column(String(32), default="CCTVFORENSIC-v1", nullable=False)
    chain_root = Column(String(64), nullable=False)
    merkle_root = Column(String(64), nullable=False)
    total_frames = Column(BigInteger, nullable=False)
    pinned_decoder = Column(String(64), nullable=False)
    signature_hex = Column(String(128), nullable=False)
    public_key_pem = Column(Text, nullable=False)
    tsa_token_hex = Column(Text, nullable=True)
    retention_policy_json = Column(Text, nullable=True)
    packet_ranges_json = Column(Text, nullable=True)
    snapshot_metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    evidence = relationship("EvidenceObject", back_populates="manifest")


class SignerRegistryEntry(Base):
    """Platform-managed signer trust records; manifest keys are never trust anchors."""
    __tablename__ = "signer_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_id = Column(String(64), nullable=False, unique=True, index=True)
    fingerprint_sha256 = Column(String(64), nullable=False, unique=True, index=True)
    user_id = Column(String(128), nullable=False, index=True)
    public_key_pem = Column(Text, nullable=False)
    status = Column(String(16), nullable=False, default="ACTIVE")
    valid_from = Column(DateTime(timezone=True), nullable=False)
    valid_to = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AuditLog(Base):
    """
    Append-only, cryptographically chained audit log.
    Enforced by trigger: UPDATE and DELETE are prohibited.
    """
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    seq = Column(BigInteger, nullable=False)
    case_id = Column(String(64), ForeignKey("cases.id"), nullable=False)
    prev_entry_hash = Column(String(64), nullable=False)
    entry_hash = Column(String(64), nullable=False, unique=True)
    action = Column(String(128), nullable=False)
    actor = Column(String(128), nullable=False)
    details_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    case = relationship("Case", back_populates="audit_logs")

    __table_args__ = (
        UniqueConstraint("case_id", "seq", name="uq_case_audit_seq"),
    )


class Recipe(Base):
    """
    Non-destructive processing recipe (DAG of operations).
    """
    __tablename__ = "recipes"

    id = Column(String(64), primary_key=True)
    case_id = Column(String(64), ForeignKey("cases.id"), nullable=False)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False)
    name = Column(String(128), nullable=False)
    tier = Column(String(32), default="evidentiary", nullable=False)
    determinism_class = Column(String(16), default="D0", nullable=False)
    is_sealed = Column(Boolean, default=False, nullable=False)
    current_version_number = Column(Integer, default=1, nullable=False)
    recipe_hash = Column(String(64), nullable=False)
    signature_hex = Column(String(128), nullable=True)
    signer_key_id = Column(String(64), nullable=True, index=True)
    dag_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    sealed_at = Column(DateTime, nullable=True)

    evidence = relationship("EvidenceObject", back_populates="recipes")
    artifacts = relationship("DerivedArtifact", back_populates="recipe", cascade="all, delete-orphan")
    versions = relationship(
        "RecipeVersion", back_populates="recipe", cascade="all, delete-orphan",
        order_by="RecipeVersion.version_number",
    )
    run_attempts = relationship("RunAttempt", back_populates="recipe", cascade="all, delete-orphan")


class RecipeVersion(Base):
    """Immutable snapshot metadata for each draft, sealed, or abandoned recipe version."""

    __tablename__ = "recipe_version"

    id = Column(String(64), primary_key=True)
    recipe_id = Column(String(64), ForeignKey("recipes.id", ondelete="CASCADE"), nullable=False)
    version_number = Column(Integer, nullable=False)
    status = Column(String(16), nullable=False, default="DRAFT")
    recipe_hash = Column(String(64), nullable=False)
    dag_json = Column(Text, nullable=False)
    signature_hex = Column(String(128), nullable=True)
    signer_key_id = Column(String(64), nullable=True)
    created_by = Column(String(128), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    sealed_at = Column(DateTime(timezone=True), nullable=True)
    abandoned_at = Column(DateTime(timezone=True), nullable=True)

    recipe = relationship("Recipe", back_populates="versions")
    run_attempts = relationship("RunAttempt", back_populates="recipe_version")

    __table_args__ = (
        UniqueConstraint("recipe_id", "version_number", name="uq_recipe_version_number"),
        Index("ix_recipe_version_recipe_status", "recipe_id", "status"),
        CheckConstraint(
            "status IN ('DRAFT', 'SEALED', 'ABANDONED')",
            name="ck_recipe_version_status",
        ),
    )


class RunAttempt(Base):
    """Durable record of an API recipe execution attempt and its final status."""

    __tablename__ = "run_attempt"

    id = Column(String(64), primary_key=True)
    recipe_id = Column(String(64), ForeignKey("recipes.id", ondelete="CASCADE"), nullable=False)
    recipe_version_id = Column(
        String(64), ForeignKey("recipe_version.id", ondelete="RESTRICT"), nullable=False
    )
    version_number = Column(Integer, nullable=False)
    is_preview = Column(Boolean, nullable=False)
    status = Column(String(16), nullable=False, default="RUNNING")
    recipe_hash = Column(String(64), nullable=False)
    operator = Column(String(128), nullable=False)
    output_hash = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    recipe = relationship("Recipe", back_populates="run_attempts")
    recipe_version = relationship("RecipeVersion", back_populates="run_attempts")
    artifacts = relationship("DerivedArtifact", back_populates="run_attempt")

    __table_args__ = (
        Index("ix_run_attempt_recipe_started", "recipe_id", "started_at"),
        Index("ix_run_attempt_version", "recipe_version_id"),
        CheckConstraint(
            "status IN ('RUNNING', 'SUCCEEDED', 'FAILED')",
            name="ck_run_attempt_status",
        ),
    )


class DerivedArtifact(Base):
    """
    Output of a recipe node registered into M2 provenance graph.
    """
    __tablename__ = "derived_artifacts"

    id = Column(String(64), primary_key=True)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False)
    recipe_id = Column(String(64), ForeignKey("recipes.id"), nullable=False)
    run_attempt_id = Column(String(64), ForeignKey("run_attempt.id"), nullable=True, index=True)
    node_id = Column(String(64), nullable=False)
    artifact_type = Column(String(64), nullable=False)
    tier = Column(String(32), nullable=False)
    determinism_class = Column(String(16), nullable=False)
    recipe_hash = Column(String(64), nullable=True)
    parent_hash = Column(String(64), nullable=True)
    output_hash = Column(String(64), nullable=True)
    node_hash = Column(String(64), nullable=True)
    sha256_hash = Column(String(64), nullable=False, index=True)
    storage_path = Column(String(512), nullable=False)
    operator = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    evidence = relationship("EvidenceObject", back_populates="artifacts")
    recipe = relationship("Recipe", back_populates="artifacts")
    run_attempt = relationship("RunAttempt", back_populates="artifacts")


class ProcessingJob(Base):
    """Persistent M3 execution job for isolated worker queue dispatch (E8)."""

    __tablename__ = "processing_jobs"

    id = Column(String(64), primary_key=True)
    recipe_id = Column(String(64), ForeignKey("recipes.id", ondelete="CASCADE"), nullable=False, index=True)
    recipe_version_id = Column(String(64), ForeignKey("recipe_version.id", ondelete="RESTRICT"), nullable=False)
    version_number = Column(Integer, nullable=False)
    case_id = Column(String(64), ForeignKey("cases.id"), nullable=False)
    evidence_id = Column(String(64), ForeignKey("evidence_objects.id"), nullable=False)
    is_preview = Column(Boolean, nullable=False, default=False)
    status = Column(String(16), nullable=False, default="QUEUED")
    requested_by = Column(String(128), nullable=False)
    worker_pid = Column(Integer, nullable=True)
    worker_workdir = Column(String(512), nullable=True)
    run_attempt_id = Column(String(64), ForeignKey("run_attempt.id", ondelete="SET NULL"), nullable=True)
    result_json = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_processing_jobs_status_created", "status", "created_at"),
        CheckConstraint(
            "status IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED')",
            name="ck_processing_job_status",
        ),
    )

