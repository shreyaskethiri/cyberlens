"""
Binary Merkle Tree implementation with domain separation for frame digest verification.
Supports:
- Per-frame leaf hashing with prefix 'LEAF-v1'
- Intermediate node hashing with prefix 'NODE-v1'
- Generation of Merkle inclusion proofs (audit paths) for arbitrary frames or sub-clips
- Offline verification of inclusion proofs
"""

import hashlib
import struct
from typing import List, Dict, Any, Optional, Tuple


LEAF_PREFIX = b"LEAF-v1"
NODE_PREFIX = b"NODE-v1"


def hash_leaf(index: int, frame_chain_hash: bytes) -> bytes:
    """
    Leaf digest: SHA256('LEAF-v1' || uint64_be(index) || 32-byte frame_chain_hash)
    """
    if len(frame_chain_hash) != 32:
        raise ValueError("frame_chain_hash must be exactly 32 bytes")
    idx_bytes = struct.pack(">Q", index)
    return hashlib.sha256(LEAF_PREFIX + idx_bytes + frame_chain_hash).digest()


def hash_internal_node(left: bytes, right: bytes) -> bytes:
    """
    Internal node digest: SHA256('NODE-v1' || 32-byte left || 32-byte right)
    """
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


class MerkleTree:
    """
    Merkle tree over ordered frame hashes.
    """
    def __init__(self, frame_chain_hashes: List[bytes]):
        if not frame_chain_hashes:
            raise ValueError("Cannot construct empty Merkle tree")
        
        self.leaves: List[bytes] = [
            hash_leaf(i, h) for i, h in enumerate(frame_chain_hashes)
        ]
        self.levels: List[List[bytes]] = [self.leaves]
        self._build_tree()

    def _build_tree(self) -> None:
        current_level = self.leaves
        while len(current_level) > 1:
            next_level = []
            for i in range(0, len(current_level), 2):
                if i + 1 < len(current_level):
                    combined = hash_internal_node(current_level[i], current_level[i + 1])
                    next_level.append(combined)
                else:
                    # Solitary node promoted to next level
                    next_level.append(current_level[i])
            self.levels.append(next_level)
            current_level = next_level

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def root_hex(self) -> str:
        return self.root.hex()

    def get_proof(self, index: int) -> List[Dict[str, str]]:
        """
        Generate inclusion proof for frame at `index`.
        Returns list of {'direction': 'left' | 'right', 'hash': hex_string}
        """
        if index < 0 or index >= len(self.leaves):
            raise IndexError("Frame index out of bounds for Merkle proof")

        proof = []
        idx = index
        for level in self.levels[:-1]:
            is_right_child = (idx % 2 == 1)
            sibling_idx = idx - 1 if is_right_child else idx + 1
            if sibling_idx < len(level):
                proof.append({
                    "direction": "left" if is_right_child else "right",
                    "hash": level[sibling_idx].hex()
                })
            # Move up
            idx //= 2
        return proof

    def get_clip_proof(self, start_frame: int, end_frame: int) -> Dict[str, Any]:
        """
        Produce a clip proof for frames in range [start_frame, end_frame].
        """
        if start_frame < 0 or end_frame >= len(self.leaves) or start_frame > end_frame:
            raise ValueError("Invalid frame range for clip proof")

        frame_proofs = {}
        for f in range(start_frame, end_frame + 1):
            frame_proofs[f] = self.get_proof(f)

        return {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "merkle_root": self.root_hex,
            "frame_proofs": frame_proofs
        }


def verify_merkle_proof(index: int, frame_chain_hash: bytes, proof: List[Dict[str, str]], expected_root_hex: str) -> bool:
    """
    Verify that `frame_chain_hash` at `index` belongs to tree with `expected_root_hex`.
    """
    current = hash_leaf(index, frame_chain_hash)
    idx = index
    for step in proof:
        sibling = bytes.fromhex(step["hash"])
        if step["direction"] == "left":
            current = hash_internal_node(sibling, current)
        else:
            current = hash_internal_node(current, sibling)
        idx //= 2
    return current.hex().lower() == expected_root_hex.lower()

