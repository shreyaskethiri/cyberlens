"""
Plugin Interfaces for Modules M4 to M13.
Establishes typed extension contracts for future implementation.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np


class IGeometricRestorationPlugin(ABC):
    """M4: Geometric Restoration (Stabilization, Deinterlacing, Rolling Shutter)."""
    @abstractmethod
    def stabilize_sequence(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        pass


class IPhotometricRestorationPlugin(ABC):
    """M5: Photometric Restoration (Low Light, Noise, IR, Weather)."""
    @abstractmethod
    def restore_photometric(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        pass


class IDetailRestorationPlugin(ABC):
    """M6: Detail Restoration (Deblur, Super-Resolution, Fusion)."""
    @abstractmethod
    def restore_detail(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        pass


class IDetectionTrackingPlugin(ABC):
    """M7: Object Detection & Tracking (Vehicles, Pedestrians, Traffic)."""
    @abstractmethod
    def detect_and_track(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[Dict[str, Any]]:
        pass


class IALPRPlugin(ABC):
    """M8: Automatic License Plate Recognition (Indian Number Plates)."""
    @abstractmethod
    def recognize_plates(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[Dict[str, Any]]:
        pass


class IFaceEnhancementPlugin(ABC):
    """M9: Facial Analysis & Enhancement (Anti-Hallucination Guardrails)."""
    @abstractmethod
    def enhance_face(self, face_crop: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        pass


class IMultiCameraReIDPlugin(ABC):
    """M10: Multi-Camera Re-Identification (Person & Vehicle Cross-Camera Graph)."""
    @abstractmethod
    def match_signatures(self, query_feature: np.ndarray, gallery_features: List[np.ndarray], camera_graph: Any) -> List[Dict[str, Any]]:
        pass


class ITrustValidationPlugin(ABC):
    """M11: Trust, Anti-Hallucination & Uncertainty Estimation."""
    @abstractmethod
    def evaluate_uncertainty(self, candidate_image: np.ndarray, original_image: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        pass


class IForensicReportingPlugin(ABC):
    """M12: Court Reporting & BSA 2023 Section 63 Certificate Generation."""
    @abstractmethod
    def generate_bsa_certificate(self, evidence_id: str, case_id: str, context: Dict[str, Any]) -> bytes:
        pass


class IPlatformDeploymentPlugin(ABC):
    """M13: Hardware Acceleration & Cluster Management."""
    @abstractmethod
    def dispatch_gpu_task(self, task_name: str, payload: Dict[str, Any]) -> str:
        pass

