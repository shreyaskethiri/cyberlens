"""
API Endpoints: Operation Registry & Math Cards (Exit Gate E7).
"""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from cctv_forensics.api.deps import get_current_user
from cctv_forensics.database.models import Recipe
from cctv_forensics.database.session import get_db
from cctv_forensics.m3_engine.registry import registry

router = APIRouter(
    tags=["M3: Operations & Math Cards"],
    dependencies=[Depends(get_current_user)],
)


def _serialize_operation(op) -> dict:
    return {
        "name": op.name,
        "version": op.version,
        "determinism_class": op.determinism_class.value,
        "default_tier": op.default_tier.value,
        "math_card": op.math_card,
    }


@router.get("/operations")
def list_operations_endpoint():
    """Return all registered forensic operations with determinism class, tier, and Math Card."""
    operations = [
        _serialize_operation(op)
        for _name, op in sorted(registry._ops.items(), key=lambda item: item[0])
    ]
    return {"operations": operations}


@router.get("/operations/{operation_name}/math-card")
def get_operation_math_card_endpoint(operation_name: str):
    """Retrieve the mathematical transparency card for a specific registered operation."""
    try:
        op = registry.get(operation_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Operation '{operation_name}' not found") from exc
    return _serialize_operation(op)


@router.get("/recipes/{recipe_id}/math-cards")
def get_recipe_math_cards_endpoint(recipe_id: str, db: Session = Depends(get_db)):
    """Return the Math Cards for every node in a stored recipe."""
    rec = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Recipe not found")
    dag = json.loads(rec.dag_json)
    node_cards = []
    for node in dag.get("nodes", []):
        op_name = node.get("operation")
        try:
            op = registry.get(op_name)
            card_info = _serialize_operation(op)
        except KeyError:
            card_info = {"name": op_name, "error": "Operation not found in registry"}
        node_cards.append({
            "node_id": node.get("node_id"),
            **card_info,
        })
    return {
        "recipe_id": rec.id,
        "version_number": rec.current_version_number,
        "node_math_cards": node_cards,
    }
