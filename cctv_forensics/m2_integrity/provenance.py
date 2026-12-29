"""
M2: Provenance Graph & Derived Artifact Registrar.
Links all enhanced outputs and intermediate frames back to the locked source evidence.
"""

from pathlib import Path
from typing import Dict, Any, Union, Optional
from sqlalchemy.orm import Session
from cctv_forensics.database.models import DerivedArtifact
from cctv_forensics.shared.crypto import hash_file_dual_streaming
from cctv_forensics.shared.types import OperationalTier, DeterminismClass


class ProvenanceTracker:
    def __init__(self, db: Session):
        self.db = db

    def register_artifact(
        self,
        artifact_id: str,
        evidence_id: str,
        recipe_id: str,
        node_id: str,
        artifact_type: str,
        tier: OperationalTier,
        determinism_class: DeterminismClass,
        storage_path: Union[str, Path],
        operator: str,
        run_attempt_id: Optional[str] = None,
        recipe_hash: Optional[str] = None,
        parent_hash: Optional[str] = None,
        output_hash: Optional[str] = None,
        node_hash: Optional[str] = None,
    ) -> DerivedArtifact:
        """Register a newly generated artifact in the provenance database."""
        p = Path(storage_path)
        if not p.is_file():
            raise FileNotFoundError(f"Artifact output file not found: {storage_path}")

        sha256_hash, _ = hash_file_dual_streaming(p)

        artifact = DerivedArtifact(
            id=artifact_id,
            evidence_id=evidence_id,
            recipe_id=recipe_id,
            run_attempt_id=run_attempt_id,
            node_id=node_id,
            artifact_type=artifact_type,
            tier=tier.value,
            determinism_class=determinism_class.value,
            recipe_hash=recipe_hash,
            parent_hash=parent_hash,
            output_hash=output_hash,
            node_hash=node_hash,
            sha256_hash=sha256_hash,
            storage_path=str(p.resolve()),
            operator=operator
        )
        self.db.add(artifact)
        self.db.commit()
        self.db.refresh(artifact)
        return artifact

