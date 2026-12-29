"""
M3: DAG Validation and Topological Planner.
Validates dependencies and orders execution graph.
"""

from typing import List, Dict, Set
from cctv_forensics.m3_engine.schemas import RecipeDAG, RecipeNode


class DAGPlanner:
    @staticmethod
    def validate_and_sort(recipe: RecipeDAG) -> List[RecipeNode]:
        """
        Validates the DAG structure and returns nodes in topological order.
        Raises ValueError on cycle or missing inputs.
        """
        node_map: Dict[str, RecipeNode] = {}
        for n in recipe.nodes:
            if n.node_id in node_map:
                raise ValueError(f"Duplicate node_id '{n.node_id}' in recipe DAG")
            if not n.inputs:
                raise ValueError(f"Node '{n.node_id}' must declare at least one input")
            node_map[n.node_id] = n
        adj: Dict[str, List[str]] = {n.node_id: [] for n in recipe.nodes}
        in_degree: Dict[str, int] = {n.node_id: 0 for n in recipe.nodes}

        for node in recipe.nodes:
            for inp in node.inputs:
                if inp == "SOURCE_EVIDENCE":
                    continue
                if inp not in node_map:
                    raise ValueError(f"Node {node.node_id} references non-existent input node: {inp}")
                adj[inp].append(node.node_id)
                in_degree[node.node_id] += 1

        # Kahn's algorithm
        queue = [n_id for n_id, deg in in_degree.items() if deg == 0]
        sorted_ids: List[str] = []

        while queue:
            curr = queue.pop(0)
            sorted_ids.append(curr)
            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(sorted_ids) != len(recipe.nodes):
            raise ValueError("Cycle detected in recipe DAG! Execution rejected.")

        return [node_map[n_id] for n_id in sorted_ids]

