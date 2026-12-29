"""
M3: Taint Propagation & Operational Tier Enforcement.
Rules:
1. Any node that consumes output from a LEAD node becomes tainted and forced to LEAD.
2. Evidentiary recipes CANNOT contain D2 (stochastic) or LEAD nodes.
3. Propagates highest determinism class (D0 -> D1 -> D2).
"""

from typing import List, Dict, Set
from cctv_forensics.shared.types import OperationalTier, DeterminismClass
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode


class TaintEngine:
    @staticmethod
    def apply_taint_and_validate(recipe: RecipeDAG, sorted_nodes: List[RecipeNode]) -> RecipeDAG:
        """
        Propagate taint across topological execution path and enforce forensic boundaries.
        """
        lead_tainted_nodes: Set[str] = set()
        highest_det_rank = 0  # 0: D0, 1: D1, 2: D2
        det_map = {DeterminismClass.D0: 0, DeterminismClass.D1: 1, DeterminismClass.D2: 2}
        det_rev = {0: DeterminismClass.D0, 1: DeterminismClass.D1, 2: DeterminismClass.D2}

        from cctv_forensics.m3_engine.registry import registry

        for node in sorted_nodes:
            registered_op = registry._ops.get(node.operation)

            # Enforce authoritative registry tier & determinism floor so client payloads
            # cannot disguise LEAD or non-D0 operations as evidentiary/D0.
            is_registry_lead = registered_op is not None and registered_op.default_tier == OperationalTier.LEAD
            is_parent_lead = any(inp in lead_tainted_nodes for inp in node.inputs)
            if is_parent_lead or is_registry_lead or node.tier == OperationalTier.LEAD:
                node.tier = OperationalTier.LEAD
                lead_tainted_nodes.add(node.node_id)

            # Update highest determinism rank
            node_rank = det_map[node.determinism_class]
            if registered_op is not None:
                op_rank = det_map[registered_op.determinism_class]
                if op_rank > node_rank:
                    node_rank = op_rank
                    node.determinism_class = det_rev[node_rank]
            if node_rank > highest_det_rank:
                highest_det_rank = node_rank

        # Recipe-level determinism class
        recipe.determinism_class = det_rev[highest_det_rank]

        # Check recipe-level constraints
        if recipe.tier == OperationalTier.EVIDENTIARY:
            if lead_tainted_nodes:
                raise ValueError(
                    f"Evidentiary recipe cannot contain LEAD-tier or tainted nodes: {list(lead_tainted_nodes)}. "
                    "Use OperationalTier.LEAD for generative or unconstrained workflows."
                )
            if recipe.determinism_class == DeterminismClass.D2:
                raise ValueError(
                    "Evidentiary recipe cannot contain D2 (stochastic) nodes! "
                    "All evidentiary operations must be D0 (bit-exact) or D1 (seeded/bounded)."
                )

        if lead_tainted_nodes:
            recipe.tier = OperationalTier.LEAD

        return recipe

