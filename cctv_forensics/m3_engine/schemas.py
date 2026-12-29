"""
M3: Non-Destructive Processing Engine Schemas.
Defines Node and Recipe structures with RFC 8785 Canonical JSON hashing.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator
from cctv_forensics.shared.types import (
    DeterminismClass, OperationalTier, ParameterSource, validate_safe_identifier,
)
from cctv_forensics.shared.canonical_json import canonical_json_dumps, canonical_json_sha256


class RecipeNode(BaseModel):
    node_id: str
    operation: str
    op_version: str = "1.0.0"
    params: Dict[str, Any] = Field(default_factory=dict)
    param_source: ParameterSource = ParameterSource.AUTO_ESTIMATED
    operator_reason: Optional[str] = None
    inputs: List[str] = Field(default_factory=lambda: ["SOURCE_EVIDENCE"])
    roi: Optional[List[int]] = None  # [x, y, w, h]
    determinism_class: DeterminismClass = DeterminismClass.D0
    tier: OperationalTier = OperationalTier.EVIDENTIARY
    model_weights_sha256: Optional[str] = None
    seed: Optional[int] = 42
    environment: Dict[str, str] = Field(default_factory=dict)
    output_hash: Optional[str] = None
    node_hash: Optional[str] = None

    @field_validator("node_id")
    @classmethod
    def _validate_node_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "node_id")

    def compute_node_hash(self, parent_hashes: Dict[str, str] = None) -> str:
        """
        Compute deterministic node hash incorporating operation, params, and parent node hashes.
        """
        parent_hashes = parent_hashes or {}
        payload = {
            "node_id": self.node_id,
            "operation": self.operation,
            "op_version": self.op_version,
            "params": self.params,
            "param_source": self.param_source.value,
            "inputs": self.inputs,
            "parent_hashes": {inp: parent_hashes.get(inp, "SOURCE") for inp in self.inputs},
            "roi": self.roi,
            "determinism_class": self.determinism_class.value,
            "tier": self.tier.value,
            "model_weights_sha256": self.model_weights_sha256,
            "seed": self.seed
        }
        return canonical_json_sha256(payload)


class RecipeDAG(BaseModel):
    recipe_id: str
    case_id: str
    evidence_id: str
    name: str
    tier: OperationalTier = OperationalTier.EVIDENTIARY
    determinism_class: DeterminismClass = DeterminismClass.D0
    nodes: List[RecipeNode]
    is_sealed: bool = False
    recipe_hash: Optional[str] = None
    signature_hex: Optional[str] = None

    @field_validator("recipe_id", "case_id", "evidence_id")
    @classmethod
    def _validate_identifiers(cls, value: str, info) -> str:
        return validate_safe_identifier(value, info.field_name)

    def compute_recipe_hash(self) -> str:
        """Compute holistic recipe hash over canonical JSON of all nodes in topological order."""
        nodes_canonical = [
            {
                "node_id": n.node_id,
                "operation": n.operation,
                "op_version": n.op_version,
                "params": n.params,
                "inputs": n.inputs,
                "roi": n.roi,
                "determinism_class": n.determinism_class.value,
                "tier": n.tier.value,
                "node_hash": n.node_hash
            }
            for n in self.nodes
        ]
        payload = {
            "recipe_id": self.recipe_id,
            "case_id": self.case_id,
            "evidence_id": self.evidence_id,
            "tier": self.tier.value,
            "determinism_class": self.determinism_class.value,
            "nodes": nodes_canonical
        }
        return canonical_json_sha256(payload)

