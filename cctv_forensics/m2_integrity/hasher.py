"""
M2: Evidence Integrity Hasher.
Implements:
- Dual streaming file hash (SHA-256 + SHA3-256)
- Frame-by-frame hash chaining with fixed-width big-endian fields and domain-separated prefixes
- Bitstream packet hashing and decoded frame pixel array hashing
"""

import hashlib
import struct
from pathlib import Path
from typing import Dict, Any, Tuple, Union
import numpy as np


GENESIS_PREFIX = b"CCTVFORENSIC-v1"
FRAME_PREFIX = b"FRAME-v1"


def compute_file_evidence_hashes(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Streaming file hashing.
    Computes both SHA-256 and SHA3-256 over raw file bytes.
    Returns file size and hex strings.
    """
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Evidence file not found: {file_path}")

    size_bytes = p.stat().st_size
    from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

    sha256_hex, sha3_256_hex = EvidenceReader.hash_file_dual(p)

    return {
        "file_size_bytes": size_bytes,
        "sha256_hash": sha256_hex,
        "sha3_256_hash": sha3_256_hex,
    }


def compute_genesis_hash(case_id: str, file_sha256_hex: str, stream_params_hash_hex: str) -> bytes:
    """
    Compute Genesis Chain Anchor H_0:
    H_0 = SHA256(b"CCTVFORENSIC-v1" || uint32_be(len(case_id)) || case_id || file_sha256 || stream_params_hash)
    """
    case_bytes = case_id.encode("utf-8")
    case_len_bytes = struct.pack(">I", len(case_bytes))
    file_sha256_raw = bytes.fromhex(file_sha256_hex)
    stream_params_raw = bytes.fromhex(stream_params_hash_hex)

    payload = GENESIS_PREFIX + case_len_bytes + case_bytes + file_sha256_raw + stream_params_raw
    return hashlib.sha256(payload).digest()


def compute_frame_chain_hash(
    prev_chain_hash: bytes,
    frame_index: int,
    pts: int,
    packet_hash_hex: str,
    decoded_hash_hex: str
) -> bytes:
    """
    Compute Frame Chain Digest H_n:
    H_n = SHA256(b"FRAME-v1" || H_(n-1) || uint64_be(n) || int64_be(pts_n) || packet_hash_n || decoded_hash_n)
    """
    if len(prev_chain_hash) != 32:
        raise ValueError("prev_chain_hash must be 32 bytes")

    n_bytes = struct.pack(">Q", frame_index)
    pts_bytes = struct.pack(">q", pts)
    packet_raw = bytes.fromhex(packet_hash_hex)
    decoded_raw = bytes.fromhex(decoded_hash_hex)

    payload = FRAME_PREFIX + prev_chain_hash + n_bytes + pts_bytes + packet_raw + decoded_raw
    return hashlib.sha256(payload).digest()


def hash_raw_packet(packet_bytes: bytes) -> str:
    """Compute SHA-256 of demuxed elementary bitstream packet."""
    return hashlib.sha256(packet_bytes).hexdigest()


def hash_decoded_frame(frame_ndarray: np.ndarray) -> str:
    """
    Compute SHA-256 of decoded raw pixel buffer.
    Ensures C-contiguous array for bit-level consistency.
    """
    contiguous = np.ascontiguousarray(frame_ndarray)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()

