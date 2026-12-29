"""
Plugin Stubs for Modules M4 to M13.
Placeholder implementations ready for subsequent development phases.
"""

from typing import List, Dict, Any
import numpy as np
from cctv_forensics.plugins.interfaces import (
    IGeometricRestorationPlugin,
    IPhotometricRestorationPlugin,
    IDetailRestorationPlugin,
    IDetectionTrackingPlugin,
    IALPRPlugin,
    IFaceEnhancementPlugin,
    IMultiCameraReIDPlugin,
    ITrustValidationPlugin,
    IForensicReportingPlugin,
    IPlatformDeploymentPlugin
)


class GeometricRestorationStub(IGeometricRestorationPlugin):
    def stabilize_sequence(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        raise NotImplementedError("M4 Geometric Restoration is a future module stub.")


class PhotometricRestorationStub(IPhotometricRestorationPlugin):
    def restore_photometric(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        raise NotImplementedError("M5 Photometric Restoration is a future module stub.")


class DetailRestorationStub(IDetailRestorationPlugin):
    def restore_detail(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[np.ndarray]:
        raise NotImplementedError("M6 Detail Restoration is a future module stub.")


class DetectionTrackingStub(IDetectionTrackingPlugin):
    def detect_and_track(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError("M7 Detection & Tracking is a future module stub.")


class ALPRStub(IALPRPlugin):
    def recognize_plates(self, frames: List[np.ndarray], config: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError("M8 ALPR is a future module stub.")


class FaceEnhancementStub(IFaceEnhancementPlugin):
    def enhance_face(self, face_crop: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("M9 Face Enhancement is a future module stub.")


class MultiCameraReIDStub(IMultiCameraReIDPlugin):
    def match_signatures(self, query_feature: np.ndarray, gallery_features: List[np.ndarray], camera_graph: Any) -> List[Dict[str, Any]]:
        raise NotImplementedError("M10 Multi-Camera Re-ID is a future module stub.")


class TrustValidationStub(ITrustValidationPlugin):
    def evaluate_uncertainty(self, candidate_image: np.ndarray, original_image: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("M11 Trust & Validation is a future module stub.")


class ForensicReportingStub(IForensicReportingPlugin):
    def generate_bsa_certificate(self, evidence_id: str, case_id: str, context: Dict[str, Any]) -> bytes:
        raise NotImplementedError("M12 Forensic Reporting is a future module stub.")


class PlatformDeploymentStub(IPlatformDeploymentPlugin):
    def dispatch_gpu_task(self, task_name: str, payload: Dict[str, Any]) -> str:
        raise NotImplementedError("M13 Platform Deployment is a future module stub.")

