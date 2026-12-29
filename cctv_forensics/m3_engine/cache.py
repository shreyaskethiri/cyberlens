"""
M3: Content-Addressed Execution Cache.
Avoids redundant mathematical computation across identical recipe node parameters.
"""

import hashlib
import hmac
import os
from pathlib import Path
from typing import Optional, List
import numpy as np
from cctv_forensics.shared.config import settings


class ContentAddressedCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _compute_key(self, node_hash: str, input_hash: str) -> str:
        return hashlib.sha256(f"{node_hash}:{input_hash}".encode("utf-8")).hexdigest()

    def _compute_mac(self, key: str, raw_bytes: bytes) -> str:
        mac_secret = (os.getenv("CACHE_HMAC_KEY") or settings.JWT_SECRET).encode("utf-8")
        return hmac.new(
            mac_secret,
            key.encode("utf-8") + b":" + raw_bytes,
            hashlib.sha256,
        ).hexdigest()

    def get(self, node_hash: str, input_hash: str) -> Optional[List[np.ndarray]]:
        key = self._compute_key(node_hash, input_hash)
        entry_file = self.cache_dir / f"{key}.npz"
        mac_file = self.cache_dir / f"{key}.hmac"
        if not entry_file.exists() or not mac_file.exists():
            return None
        try:
            raw_bytes = entry_file.read_bytes()
            recorded_mac = mac_file.read_text(encoding="utf-8").strip()
            expected_mac = self._compute_mac(key, raw_bytes)
            if not hmac.compare_digest(recorded_mac, expected_mac):
                return None
            with np.load(entry_file, allow_pickle=False) as data:
                return [data[f"arr_{i}"] for i in range(len(data.files))]
        except Exception:
            return None

    def put(self, node_hash: str, input_hash: str, frames: List[np.ndarray]) -> str:
        key = self._compute_key(node_hash, input_hash)
        entry_file = self.cache_dir / f"{key}.npz"
        mac_file = self.cache_dir / f"{key}.hmac"
        np.savez_compressed(entry_file, *frames)
        mac_file.write_text(self._compute_mac(key, entry_file.read_bytes()), encoding="utf-8")
        return key

