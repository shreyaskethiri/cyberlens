"""
M3: Non-Destructive Execution Engine.
Executes recipe DAG over immutable raw evidence working copies.
Registers outputs into M2 Provenance Graph and enforces sealed recipe integrity.
"""

import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from cctv_forensics.shared.config import settings
from cctv_forensics.shared.types import OperationalTier, DeterminismClass
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.m3_engine.registry import registry
from cctv_forensics.m3_engine.cache import ContentAddressedCache
from cctv_forensics.m2_integrity.provenance import ProvenanceTracker
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.m2_integrity.hasher import hash_decoded_frame
from cctv_forensics.database.models import Recipe, EvidenceObject
from cctv_forensics.database.models import SignerRegistryEntry
from cctv_forensics.m2_integrity.trust import find_active_signer
from cctv_forensics.shared.crypto import load_public_key_pem, verify_signature_ed25519
from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader


class ExecutionEngine:
    def __init__(self, db: Session):
        self.db = db
        self.cache = ContentAddressedCache(settings.ARTIFACTS_DIR / "cache")
        self.provenance = ProvenanceTracker(db)

    def execute_recipe(
        self,
        recipe: RecipeDAG,
        operator: str,
        is_preview: bool = False,
        run_attempt_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute a complete recipe DAG.
        - Sealed recipes are strictly enforced.
        - Evidentiary recipes reject D2 stochastic nodes and LEAD nodes.
        - Outputs are registered in M2 provenance.
        """
        audit_logger = ForensicAuditLogger(self.db, recipe.case_id)

        if not is_preview:
            stored_recipe = self.db.query(Recipe).filter(Recipe.id == recipe.recipe_id).first()
            if not stored_recipe or not stored_recipe.is_sealed:
                raise PermissionError("Final execution requires a stored sealed recipe")
            try:
                stored_dag = RecipeDAG(**json.loads(stored_recipe.dag_json))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise PermissionError("Stored recipe DAG is invalid") from exc
            stored_hash = stored_dag.compute_recipe_hash()
            if stored_hash != stored_recipe.recipe_hash or recipe.compute_recipe_hash() != stored_recipe.recipe_hash:
                raise PermissionError("Stored recipe DAG hash does not match its sealed recipe hash")
            if not stored_recipe.signer_key_id or not stored_recipe.signature_hex:
                raise PermissionError("Sealed recipe has no registered signer key or signature")
            signer = self.db.query(SignerRegistryEntry).filter(
                SignerRegistryEntry.key_id == stored_recipe.signer_key_id
            ).first()
            trusted = find_active_signer(self.db, signer.fingerprint_sha256) if signer else None
            if not trusted or trusted.key_id != stored_recipe.signer_key_id:
                raise PermissionError("Sealed recipe signer is not active in the signer registry")
            public_key = load_public_key_pem(trusted.public_key_pem.encode("utf-8"))
            if not verify_signature_ed25519(public_key, stored_recipe.signature_hex, stored_recipe.recipe_hash.encode("utf-8")):
                raise PermissionError("Sealed recipe signature is invalid")

        # 1. Plan and validate DAG
        sorted_nodes = DAGPlanner.validate_and_sort(recipe)

        # 2. Taint propagation & operational tier verification
        TaintEngine.apply_taint_and_validate(recipe, sorted_nodes)

        # 3. Load Source Evidence working frames (Read-Only)
        ev_obj = self.db.query(EvidenceObject).filter(EvidenceObject.id == recipe.evidence_id).first()
        if not ev_obj:
            raise ValueError(f"Evidence object '{recipe.evidence_id}' not found in database")

        cap = EvidenceReader().open_video(ev_obj.storage_path, ev_obj.sha256_hash)
        source_frames: List[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            source_frames.append(frame)
        cap.release()

        if not source_frames:
            raise ValueError(f"No frames could be read from evidence storage: {ev_obj.storage_path}")

        # Compute initial source hash
        source_hash = ev_obj.sha256_hash

        node_hashes: Dict[str, str] = {"SOURCE_EVIDENCE": source_hash}
        for node in sorted_nodes:
            node.node_hash = node.compute_node_hash(node_hashes)
            node_hashes[node.node_id] = node.node_hash
        # Freeze the recipe identity before operations add run-time diagnostics to params.
        recipe_hash = recipe.compute_recipe_hash()

        node_outputs: Dict[str, List[np.ndarray]] = {"SOURCE_EVIDENCE": source_frames}
        output_hashes: Dict[str, str] = {"SOURCE_EVIDENCE": source_hash}
        execution_records = []

        # 4. Sequential execution of sorted nodes
        for node in sorted_nodes:
            op = registry.get(node.operation)

            # Check model weights integrity if registered or supplied
            if node.operation in registry._model_weights_hashes or node.model_weights_sha256:
                if not node.model_weights_sha256 or not registry.verify_model_weights(
                    node.operation, node.model_weights_sha256
                ):
                    raise PermissionError(
                        f"Execution aborted! Model weights hash mismatch or missing for '{node.operation}'. "
                        f"Provided: {node.model_weights_sha256}"
                    )

            # Determine input frames
            primary_input_id = node.inputs[0]
            curr_input_frames = node_outputs[primary_input_id]
            curr_input_hash = output_hashes[primary_input_id]

            # Check cache
            cached_frames = self.cache.get(node.node_hash, curr_input_hash)
            if cached_frames is not None:
                result_frames = cached_frames
            else:
                op.validate_params(node.params)
                result_frames = op.execute(curr_input_frames, node.params, seed=node.seed)
                self.cache.put(node.node_hash, curr_input_hash, result_frames)

            # Preview watermarking
            if is_preview:
                preview_watermarked = []
                for f in result_frames:
                    pw = f.copy()
                    cv2.putText(
                        pw,
                        "PREVIEW - NOT FOR EVIDENCE",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA
                    )
                    preview_watermarked.append(pw)
                result_frames = preview_watermarked

            # Calculate output frame array hash
            out_hash_calc = hash_decoded_frame(result_frames[-1])
            node.output_hash = out_hash_calc
            node_outputs[node.node_id] = result_frames
            node_hashes[node.node_id] = node.node_hash
            output_hashes[node.node_id] = out_hash_calc

            # Save artifact file to unique run-scoped storage path (no overwrite or traversal)
            import uuid
            run_suffix = "prev" if is_preview else "final"
            art_unique_id = f"ART-{recipe.recipe_id}-{node.node_id}-{run_suffix}-{uuid.uuid4().hex[:8]}"
            artifacts_root = settings.ARTIFACTS_DIR.resolve()
            artifacts_root.mkdir(parents=True, exist_ok=True)
            artifact_file = (artifacts_root / f"{art_unique_id}.png").resolve()
            if artifact_file.parent != artifacts_root:
                raise ValueError("Artifact path escapes artifacts directory")
            if not cv2.imwrite(str(artifact_file), result_frames[-1]):
                raise IOError(f"Failed to write derived artifact image: {artifact_file}")

            artifact = self.provenance.register_artifact(
                artifact_id=art_unique_id,
                evidence_id=recipe.evidence_id,
                recipe_id=recipe.recipe_id,
                node_id=node.node_id,
                artifact_type="image/png",
                tier=node.tier,
                determinism_class=node.determinism_class,
                storage_path=artifact_file,
                operator=operator,
                run_attempt_id=run_attempt_id,
                recipe_hash=recipe_hash,
                parent_hash=curr_input_hash,
                output_hash=out_hash_calc,
                node_hash=node.node_hash,
            )

            execution_records.append({
                "node_id": node.node_id,
                "operation": node.operation,
                "tier": node.tier.value,
                "determinism_class": node.determinism_class.value,
                "node_hash": node.node_hash,
                "parent_hash": curr_input_hash,
                "recipe_hash": recipe_hash,
                "output_hash": out_hash_calc,
                "artifact_id": artifact.id,
                "artifact_path": str(artifact_file)
            })

        # Holistic recipe hash
        recipe.recipe_hash = recipe_hash

        # Audit log event
        audit_logger.log_event(
            action="RECIPE_EXECUTED",
            actor=operator,
            details={
                "recipe_id": recipe.recipe_id,
                "recipe_hash": recipe.recipe_hash,
                "tier": recipe.tier.value,
                "is_preview": is_preview,
                "final_output_hash": output_hashes[sorted_nodes[-1].node_id]
            }
        )

        return {
            "recipe_id": recipe.recipe_id,
            "recipe_hash": recipe.recipe_hash,
            "tier": recipe.tier.value,
            "determinism_class": recipe.determinism_class.value,
            "final_output_hash": output_hashes[sorted_nodes[-1].node_id],
            "execution_records": execution_records
        }
