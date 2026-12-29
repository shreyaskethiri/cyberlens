"""
Cryptographic primitives for digital forensics:
- Streaming dual hashing (SHA-256 + SHA3-256)
- Ed25519 digital signatures (RFC 8032)
- Domain-separated frame chaining buffers
"""

import hashlib
import struct
from pathlib import Path
from typing import Tuple, Union
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature


def hash_file_dual_streaming(file_path: Union[str, Path], chunk_size: int = 1024 * 1024) -> Tuple[str, str]:
    """
    Compute SHA-256 and SHA3-256 simultaneously over a file stream.
    Returns (sha256_hex, sha3_256_hex).
    """
    from cctv_forensics.m2_integrity.evidence_reader import EvidenceReader

    return EvidenceReader.hash_file_dual(file_path, chunk_size=chunk_size)


def hash_bytes_sha256(data: bytes) -> bytes:
    """Return raw 32-byte SHA-256 digest."""
    return hashlib.sha256(data).digest()


def hash_bytes_sha256_hex(data: bytes) -> str:
    """Return hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


# Key management
def generate_ed25519_keypair() -> Tuple[ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey]:
    """Generate an Ed25519 private/public key pair."""
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return priv, pub


def export_private_key_pem(priv_key: ed25519.Ed25519PrivateKey) -> bytes:
    """Export private key as unencrypted PEM PKCS8 bytes."""
    return priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption()
    )


def export_public_key_pem(pub_key: ed25519.Ed25519PublicKey) -> bytes:
    """Export public key as PEM SubjectPublicKeyInfo bytes."""
    return pub_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )


def load_private_key_pem(pem_bytes: bytes) -> ed25519.Ed25519PrivateKey:
    """Load an Ed25519 private key from PEM bytes."""
    return serialization.load_pem_private_key(pem_bytes, password=None)


def load_public_key_pem(pem_bytes: bytes) -> ed25519.Ed25519PublicKey:
    """Load an Ed25519 public key from PEM bytes."""
    return serialization.load_pem_public_key(pem_bytes)


def sign_data_ed25519(priv_key: ed25519.Ed25519PrivateKey, data: bytes) -> str:
    """Sign data using Ed25519 and return signature as hex string."""
    sig_bytes = priv_key.sign(data)
    return sig_bytes.hex()


def verify_signature_ed25519(pub_key: ed25519.Ed25519PublicKey, signature_hex: str, data: bytes) -> bool:
    """Verify Ed25519 signature. Returns True if valid, False otherwise."""
    try:
        sig_bytes = bytes.fromhex(signature_hex)
        pub_key.verify(sig_bytes, data)
        return True
    except (InvalidSignature, ValueError):
        return False

