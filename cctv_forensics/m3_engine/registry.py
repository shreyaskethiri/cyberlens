"""
M3: Operation Registry & Model Weights Verifier.
Registers valid mathematical operations and enforces model weights integrity.
"""

import hashlib
from pathlib import Path
from typing import Dict, Optional, Type, Union
from cctv_forensics.m3_engine.operations.base import BaseOperation
from cctv_forensics.m3_engine.operations.d0_deinterlace import DeinterlaceOperation
from cctv_forensics.m3_engine.operations.d0_temporal_median import TemporalMedianDenoiseOperation
from cctv_forensics.m3_engine.operations.d0_clahe_gamma import CLAHEGammaOperation
from cctv_forensics.m3_engine.operations.d0_stabilize import HomographyStabilizerOperation
from cctv_forensics.m3_engine.operations.lead_stub_sr import LeadGenerativeSRStubOperation
from cctv_forensics.m4_geometry.operations import (
    M4ComposeWarpOperation,
    M4StabilizeEstimateOperation,
    M4DetectInterlacingOperation,
    M4DeinterlaceEvidentiaryOperation,
    M4DeinterlaceInterpolatedOperation
)


class OperationRegistry:
    def __init__(self):
        self._ops: Dict[str, BaseOperation] = {}
        self._model_weights_hashes: Dict[str, str] = {}
        self._register_default_operations()

    def _register_default_operations(self):
        self.register(DeinterlaceOperation())
        self.register(TemporalMedianDenoiseOperation())
        self.register(CLAHEGammaOperation())
        self.register(HomographyStabilizerOperation())
        self.register(LeadGenerativeSRStubOperation())
        # M4 Geometric Restoration Operations
        self.register(M4ComposeWarpOperation())
        self.register(M4StabilizeEstimateOperation())
        self.register(M4DetectInterlacingOperation())
        self.register(M4DeinterlaceEvidentiaryOperation())
        self.register(M4DeinterlaceInterpolatedOperation())


    def register(self, op: BaseOperation):
        self._ops[op.name] = op

    def get(self, name: str) -> BaseOperation:
        if name not in self._ops:
            raise KeyError(f"Operation '{name}' not found in forensic registry")
        return self._ops[name]

    def verify_model_weights(self, model_identifier: str, provided_weights_hash: str) -> bool:
        """
        Verify that model weights match the registered pinned cryptographic hash.
        Refuses model execution on hash mismatch.
        """
        expected_hash = self._model_weights_hashes.get(model_identifier)
        if not expected_hash or not provided_weights_hash:
            return False
        return expected_hash.lower() == provided_weights_hash.lower()

    def register_model_weights(self, model_identifier: str, expected_sha256: str) -> None:
        """Register a trusted model file digest supplied by deployment configuration."""
        if len(expected_sha256) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in expected_sha256):
            raise ValueError("Model weights digest must be a 64-character SHA-256 hex string")
        self._model_weights_hashes[model_identifier] = expected_sha256.lower()

    def verify_model_weights_file(self, model_identifier: str, weights_path: Union[str, Path]) -> bool:
        """Hash the actual weights file and compare it with the trusted registry digest."""
        expected_hash = self._model_weights_hashes.get(model_identifier)
        if not expected_hash:
            return False
        digest = hashlib.sha256()
        try:
            with Path(weights_path).open("rb") as weights_file:
                for chunk in iter(lambda: weights_file.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            return False
        return digest.hexdigest() == expected_hash


registry = OperationRegistry()

