"""
M2: Frame Hash Chaining & Chain Validator.
Computes and verifies:
- Genesis anchor H_0
- Recursive frame-by-frame hashes H_n
- Merkle Root over frame hashes
- First-failing frame index detection
"""

from typing import List, Dict, Any, Tuple, Optional
from cctv_forensics.m2_integrity.hasher import (
    compute_genesis_hash,
    compute_frame_chain_hash
)
from cctv_forensics.shared.merkle import MerkleTree


class FrameChainResult:
    def __init__(
        self,
        chain_hashes: List[bytes],
        chain_root: str,
        merkle_tree: MerkleTree,
        total_frames: int
    ):
        self.chain_hashes = chain_hashes
        self.chain_root = chain_root
        self.merkle_tree = merkle_tree
        self.merkle_root = merkle_tree.root_hex
        self.total_frames = total_frames


def build_frame_chain(
    case_id: str,
    file_sha256_hex: str,
    stream_params_hash_hex: str,
    frames_data: List[Dict[str, Any]]
) -> FrameChainResult:
    """
    Build H_0 ... H_N frame hash chain and Merkle tree.
    Each item in `frames_data` must contain:
    - 'frame_index': int
    - 'pts': int
    - 'packet_hash': hex str
    - 'decoded_hash': hex str
    """
    h_current = compute_genesis_hash(case_id, file_sha256_hex, stream_params_hash_hex)
    chain_hashes: List[bytes] = []

    for frame in frames_data:
        h_current = compute_frame_chain_hash(
            prev_chain_hash=h_current,
            frame_index=frame["frame_index"],
            pts=frame["pts"],
            packet_hash_hex=frame["packet_hash"],
            decoded_hash_hex=frame["decoded_hash"]
        )
        chain_hashes.append(h_current)

    chain_root_hex = h_current.hex()
    merkle_tree = MerkleTree(chain_hashes)

    return FrameChainResult(
        chain_hashes=chain_hashes,
        chain_root=chain_root_hex,
        merkle_tree=merkle_tree,
        total_frames=len(frames_data)
    )


def verify_frame_chain(
    case_id: str,
    file_sha256_hex: str,
    stream_params_hash_hex: str,
    frames_data: List[Dict[str, Any]],
    expected_chain_root_hex: str,
    expected_merkle_root_hex: str
) -> Tuple[bool, Optional[int], str]:
    """
    Verify frame chain.
    Returns:
    (is_valid, first_failing_index, failure_reason)
    """
    if not frames_data:
        return False, 0, "Frames list is empty"

    h_current = compute_genesis_hash(case_id, file_sha256_hex, stream_params_hash_hex)
    recomputed_chain_hashes: List[bytes] = []

    for idx, frame in enumerate(frames_data):
        # Check frame continuity
        if frame["frame_index"] != idx:
            return False, idx, f"Frame sequence broken: expected index {idx}, got {frame['frame_index']}"

        # If the stored frame record has a registered chain_hash, check step-by-step
        expected_step_chain = frame.get("chain_hash")
        
        h_current = compute_frame_chain_hash(
            prev_chain_hash=h_current,
            frame_index=frame["frame_index"],
            pts=frame["pts"],
            packet_hash_hex=frame["packet_hash"],
            decoded_hash_hex=frame["decoded_hash"]
        )
        
        if expected_step_chain and h_current.hex().lower() != expected_step_chain.lower():
            return False, idx, f"Chain broken at frame {idx}: recomputed {h_current.hex()} != recorded {expected_step_chain}"

        recomputed_chain_hashes.append(h_current)

    # Check terminal chain root
    if h_current.hex().lower() != expected_chain_root_hex.lower():
        return False, len(frames_data) - 1, f"Terminal chain root mismatch: {h_current.hex()} != {expected_chain_root_hex}"

    # Check Merkle root
    tree = MerkleTree(recomputed_chain_hashes)
    if tree.root_hex.lower() != expected_merkle_root_hex.lower():
        return False, 0, f"Merkle root mismatch: {tree.root_hex} != {expected_merkle_root_hex}"

    return True, None, "Chain and Merkle root verified successfully"

