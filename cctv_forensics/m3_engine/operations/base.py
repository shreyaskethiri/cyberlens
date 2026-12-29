"""
M3: Base Operation Contract & Mathematical Specification Card.
All forensic operations must adhere to this contract.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np
from cctv_forensics.shared.types import DeterminismClass, OperationalTier


class BaseOperation(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def version(self) -> str:
        pass

    @property
    @abstractmethod
    def determinism_class(self) -> DeterminismClass:
        pass

    @property
    @abstractmethod
    def default_tier(self) -> OperationalTier:
        pass

    @property
    @abstractmethod
    def math_card(self) -> Dict[str, Any]:
        """Mathematical transparency card documenting algorithms and assumptions."""
        pass

    @abstractmethod
    def validate_params(self, params: Dict[str, Any]) -> None:
        pass

    @abstractmethod
    def execute(
        self,
        input_frames: List[np.ndarray],
        params: Dict[str, Any],
        seed: Optional[int] = None
    ) -> List[np.ndarray]:
        """Execute deterministic frame processing."""
        pass

