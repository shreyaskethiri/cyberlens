"""
API Endpoints: Non-Destructive Recipe Management & Sealing.
"""

from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from datetime import datetime, timezone
from typing import Dict, Any
import json
import uuid

from cctv_forensics.database.session import get_db
from cctv_forensics.m3_engine.schemas import RecipeDAG
from cctv_forensics.m3_engine.dag import DAGPlanner
from cctv_forensics.m3_engine.taint import TaintEngine
from cctv_forensics.m2_integrity.signer import ForensicSigner
from cctv_forensics.m2_integrity.audit_log import ForensicAuditLogger
from cctv_forensics.database.models import Recipe, EvidenceObject, RecipeVersion, RunAttempt
from cctv_forensics.shared.canonical_json import canonical_json_dumps
from cctv_forensics.shared.types import UserRole, validate_safe_identifier
from cctv_forensics.api.deps import get_current_user, require_roles
from cctv_forensics.api.auth import AuthenticatedUser
from cctv_forensics.m2_integrity.trust import enroll_signer
from cctv_forensics.m3_engine.registry import registry

router = APIRouter(prefix="/recipes", tags=["M3: Non-Destructive Recipes"], dependencies=[Depends(get_current_user)])
_OPERATOR_ROLES = (
    UserRole.ACQUIRER.value,
    UserRole.ANALYST.value,
    UserRole.REVIEWER.value,
    UserRole.ADMINISTRATOR.value,
)


@router.post("")
def create_recipe_endpoint(
    recipe_dag: RecipeDAG,
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
):
    """
    Create a new non-destructive enhancement recipe DAG.
    Validates DAG acyclicity and enforces taint constraints.
    """
    if db.query(Recipe).filter(Recipe.id == recipe_dag.recipe_id).first():
        raise HTTPException(status_code=409, detail=f"Recipe ID '{recipe_dag.recipe_id}' already exists")
    ev = db.query(EvidenceObject).filter(EvidenceObject.id == recipe_dag.evidence_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Referenced evidence not found")

    try:
        sorted_nodes = DAGPlanner.validate_and_sort(recipe_dag)
        for node in sorted_nodes:
            registry.get(node.operation)
        TaintEngine.apply_taint_and_validate(recipe_dag, sorted_nodes)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    recipe_hash = recipe_dag.compute_recipe_hash()
    recipe_dag.recipe_hash = recipe_hash

    recipe_model = Recipe(
        id=recipe_dag.recipe_id,
        case_id=recipe_dag.case_id,
        evidence_id=recipe_dag.evidence_id,
        name=recipe_dag.name,
        tier=recipe_dag.tier.value,
        determinism_class=recipe_dag.determinism_class.value,
        is_sealed=False,
        current_version_number=1,
        recipe_hash=recipe_hash,
        dag_json=canonical_json_dumps(recipe_dag.model_dump())
    )
    db.add(recipe_model)
    db.add(RecipeVersion(
        id=uuid.uuid4().hex,
        recipe_id=recipe_dag.recipe_id,
        version_number=1,
        status="DRAFT",
        recipe_hash=recipe_hash,
        dag_json=canonical_json_dumps(recipe_dag.model_dump()),
        created_by=current_user.user_id,
    ))
    db.commit()

    audit = ForensicAuditLogger(db, recipe_dag.case_id)
    audit.log_event(
        action="RECIPE_CREATED",
        actor=f"{current_user.name} ({current_user.user_id})",
        details={
            "recipe_id": recipe_dag.recipe_id,
            "recipe_hash": recipe_hash,
            "tier": recipe_dag.tier.value,
            "nodes_count": len(recipe_dag.nodes)
        }
    )

    return {
        "status": "SUCCESS",
        "recipe_id": recipe_dag.recipe_id,
        "recipe_hash": recipe_hash,
        "version_number": 1,
        "tier": recipe_dag.tier.value,
        "determinism_class": recipe_dag.determinism_class.value
    }


@router.post("/{recipe_id}/versions")
def create_recipe_version_endpoint(
    recipe_id: str,
    recipe_dag: RecipeDAG,
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db),
):
    """Append a new draft snapshot without overwriting prior version records."""
    recipe = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")
    if recipe_dag.recipe_id != recipe_id:
        raise HTTPException(status_code=400, detail="Recipe ID in the version payload does not match the route")
    if recipe_dag.case_id != recipe.case_id or recipe_dag.evidence_id != recipe.evidence_id:
        raise HTTPException(status_code=400, detail="A recipe version cannot change its case or source evidence")

    try:
        sorted_nodes = DAGPlanner.validate_and_sort(recipe_dag)
        for node in sorted_nodes:
            registry.get(node.operation)
        TaintEngine.apply_taint_and_validate(recipe_dag, sorted_nodes)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    current_version = db.query(RecipeVersion).filter_by(
        recipe_id=recipe_id,
        version_number=recipe.current_version_number,
    ).first()
    if not current_version:
        raise HTTPException(status_code=409, detail="Current recipe version record is missing")
    previous_status = current_version.status
    if current_version.status == "DRAFT":
        current_version.status = "ABANDONED"
        current_version.abandoned_at = datetime.now(timezone.utc)

    version_number = recipe.current_version_number + 1
    recipe_dag.is_sealed = False
    recipe_dag.signature_hex = None
    recipe_dag.recipe_hash = recipe_dag.compute_recipe_hash()
    dag_json = canonical_json_dumps(recipe_dag.model_dump())
    new_version = RecipeVersion(
        id=uuid.uuid4().hex,
        recipe_id=recipe_id,
        version_number=version_number,
        status="DRAFT",
        recipe_hash=recipe_dag.recipe_hash,
        dag_json=dag_json,
        created_by=current_user.user_id,
    )
    db.add(new_version)

    recipe.current_version_number = version_number
    recipe.name = recipe_dag.name
    recipe.tier = recipe_dag.tier.value
    recipe.determinism_class = recipe_dag.determinism_class.value
    recipe.is_sealed = False
    recipe.recipe_hash = recipe_dag.recipe_hash
    recipe.signature_hex = None
    recipe.signer_key_id = None
    recipe.sealed_at = None
    recipe.dag_json = dag_json
    db.commit()

    ForensicAuditLogger(db, recipe.case_id).log_event(
        action="RECIPE_VERSION_CREATED",
        actor=f"{current_user.name} ({current_user.user_id})",
        details={
            "recipe_id": recipe_id,
            "version_number": version_number,
            "previous_version_number": current_version.version_number,
            "previous_version_status": previous_status,
            "recipe_hash": recipe.recipe_hash,
        },
    )
    return {
        "status": "SUCCESS",
        "recipe_id": recipe_id,
        "version_number": version_number,
        "recipe_hash": recipe.recipe_hash,
        "version_status": "DRAFT",
    }


@router.get("/{recipe_id}/versions")
def get_recipe_versions_endpoint(
    recipe_id: str,
    db: Session = Depends(get_db),
):
    recipe = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")
    versions = db.query(RecipeVersion).filter_by(recipe_id=recipe_id).order_by(
        RecipeVersion.version_number.asc()
    ).all()
    return {
        "recipe_id": recipe_id,
        "current_version_number": recipe.current_version_number,
        "versions": [
            {
                "version_id": version.id,
                "version_number": version.version_number,
                "status": version.status,
                "recipe_hash": version.recipe_hash,
                "created_by": version.created_by,
                "created_at": version.created_at.isoformat(),
                "sealed_at": version.sealed_at.isoformat() if version.sealed_at else None,
                "abandoned_at": version.abandoned_at.isoformat() if version.abandoned_at else None,
                "recipe_dag": json.loads(version.dag_json),
            }
            for version in versions
        ],
    }


@router.get("/{recipe_id}/attempts")
def get_recipe_attempts_endpoint(
    recipe_id: str,
    db: Session = Depends(get_db),
):
    recipe = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not recipe:
        raise HTTPException(status_code=404, detail="Recipe not found")
    attempts = db.query(RunAttempt).filter_by(recipe_id=recipe_id).order_by(
        RunAttempt.started_at.asc()
    ).all()
    return {
        "recipe_id": recipe_id,
        "attempts": [
            {
                "attempt_id": attempt.id,
                "recipe_version_id": attempt.recipe_version_id,
                "version_number": attempt.version_number,
                "recipe_hash": attempt.recipe_hash,
                "is_preview": attempt.is_preview,
                "status": attempt.status,
                "operator": attempt.operator,
                "output_hash": attempt.output_hash,
                "error_message": attempt.error_message,
                "started_at": attempt.started_at.isoformat(),
                "finished_at": attempt.finished_at.isoformat() if attempt.finished_at else None,
            }
            for attempt in attempts
        ],
    }


@router.post("/{recipe_id}/seal")
def seal_recipe_endpoint(
    recipe_id: str,
    current_user: AuthenticatedUser = Depends(require_roles(*_OPERATOR_ROLES)),
    db: Session = Depends(get_db)
):
    """
    Cryptographically seal recipe with Ed25519 digital signature.
    Once sealed, modifying any parameter invalidates the seal.
    """
    rec = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recipe not found")

    if rec.is_sealed:
        return {"status": "ALREADY_SEALED", "recipe_id": recipe_id, "signature": rec.signature_hex}

    try:
        signer = current_user.get_forensic_signer()
        signer_entry = enroll_signer(db, signer.public_key_pem, current_user.user_id)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    sig_hex = signer.sign_manifest(rec.recipe_hash.encode("utf-8"))

    rec.is_sealed = True
    rec.signature_hex = sig_hex
    rec.signer_key_id = signer_entry.key_id
    rec.sealed_at = datetime.now(timezone.utc)
    version = db.query(RecipeVersion).filter_by(
        recipe_id=rec.id,
        version_number=rec.current_version_number,
    ).first()
    if not version:
        raise HTTPException(status_code=409, detail="Current recipe version record is missing")
    version.status = "SEALED"
    version.signature_hex = sig_hex
    version.signer_key_id = signer_entry.key_id
    version.sealed_at = rec.sealed_at
    db.commit()

    audit = ForensicAuditLogger(db, rec.case_id)
    audit.log_event(
        action="RECIPE_SEALED",
        actor=f"{current_user.name} ({current_user.user_id})",
        details={
            "recipe_id": recipe_id,
            "recipe_hash": rec.recipe_hash,
            "signature_hex": sig_hex
        }
    )

    return {
        "status": "SEALED",
        "recipe_id": recipe_id,
        "recipe_hash": rec.recipe_hash,
        "signature_hex": sig_hex,
        "public_key_pem": signer.public_key_pem,
        "signer_key_id": signer_entry.key_id,
    }

