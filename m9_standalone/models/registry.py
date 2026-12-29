"""M9 Model Registry and Verification Metadata (No Facial Recognition / Zero Biometrics)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List


MODELS_DIR = Path(__file__).resolve().parent
ONNX_DIR = MODELS_DIR / "onnx"
WEIGHTS_DIR = MODELS_DIR / "weights"


@dataclass(frozen=True)
class M9ModelSpec:
    model_id: str
    display_name: str
    family: str
    task: str  # "face_detection" | "face_restoration_lead"
    tier: str  # "detection" | "lead_only"
    license_name: str
    license_commercial_note: str
    relative_path: str
    source_url: str
    expected_size_bytes: int
    expected_sha256: str
    supported_runtimes: List[str]
    input_size: List[int]
    supports_landmarks: bool = False
    supports_fidelity_control: bool = False
    is_identity_biometric: bool = False
    notes: str = ""

    @property
    def absolute_path(self) -> Path:
        return MODELS_DIR / self.relative_path

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["absolute_path"] = str(self.absolute_path)
        return data


M9_MODEL_REGISTRY: Dict[str, M9ModelSpec] = {
    "yunet_2023mar": M9ModelSpec(
        model_id="yunet_2023mar",
        display_name="YuNet Face Detector (2023mar)",
        family="YuNet",
        task="face_detection",
        tier="detection",
        license_name="MIT",
        license_commercial_note="Permissive commercial use",
        relative_path="onnx/face_detection_yunet_2023mar.onnx",
        source_url="https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        expected_size_bytes=232589,
        expected_sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        supported_runtimes=["opencv_yn", "onnxruntime", "openvino"],
        input_size=[640, 640],
        supports_landmarks=True,
        supports_fidelity_control=False,
        is_identity_biometric=False,
        notes="Ultra-lightweight WIDER FACE detector with 5-point anatomical landmarks; zero biometric embeddings.",
    ),
    "scrfd_500m_bn": M9ModelSpec(
        model_id="scrfd_500m_bn",
        display_name="SCRFD-500M-BN (Open Images V7)",
        family="SCRFD",
        task="face_detection",
        tier="detection",
        license_name="Apache-2.0",
        license_commercial_note="Open Images V7 weights under Apache-2.0 (non-InsightFace research dataset)",
        relative_path="onnx/scrfd_500m_bn_fp32.onnx",
        source_url="https://huggingface.co/jeandudey/scrfd-500m-bn/resolve/main/scrfd_500m_bn-fp32.onnx",
        expected_size_bytes=2622171,
        expected_sha256="39144b7e6768bf4da009fd6040b7f16791546d878c39d9ec280e96a675f566e5",
        supported_runtimes=["onnxruntime", "openvino"],
        input_size=[640, 640],
        supports_landmarks=False,
        supports_fidelity_control=False,
        is_identity_biometric=False,
        notes="Bounding-box face detector trained on Open Images V7; paired with manual/crop geometry when YuNet misses angled faces.",
    ),
    "gfpgan_v1_4": M9ModelSpec(
        model_id="gfpgan_v1_4",
        display_name="GFPGAN v1.4 (512px Aligned Face Prior)",
        family="GFPGAN",
        task="face_restoration_lead",
        tier="lead_only",
        license_name="Apache-2.0",
        license_commercial_note="Permissive Apache-2.0 license (TencentARC/GFPGAN)",
        relative_path="weights/GFPGANv1.4.pth",
        source_url="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        expected_size_bytes=348632874,
        expected_sha256="e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
        supported_runtimes=["pytorch_cpu"],
        input_size=[512, 512],
        supports_landmarks=False,
        supports_fidelity_control=True,
        is_identity_biometric=False,
        notes="Generative StyleGAN2-SFT facial prior; STRICTLY LEAD-ONLY with persistent warning and blend weight.",
    ),
    "codeformer_v0_1": M9ModelSpec(
        model_id="codeformer_v0_1",
        display_name="CodeFormer v0.1 (Controllable Codebook Transformer)",
        family="CodeFormer",
        task="face_restoration_lead",
        tier="lead_only",
        license_name="NTU S-Lab License 1.0",
        license_commercial_note="Research/non-commercial demo & forensic prototyping license; commercial redistribution restricted.",
        relative_path="weights/codeformer.pth",
        source_url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        expected_size_bytes=376637898,
        expected_sha256="1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
        supported_runtimes=["pytorch_cpu"],
        input_size=[512, 512],
        supports_landmarks=False,
        supports_fidelity_control=True,
        is_identity_biometric=False,
        notes="Discrete VQ-codebook + Transformer facial prior with controllable fidelity weight w in [0.0..1.0]; STRICTLY LEAD-ONLY.",
    ),
}


EXCLUDED_CAPABILITIES_POLICY = {
    "facial_identity_recognition": "EXCLUDED — zero ArcFace/CosFace/FaceNet embedding models or identity matching.",
    "biometric_gallery_search": "EXCLUDED — zero watchlist or cross-footage gallery ranking/matching.",
    "biometric_verification": "EXCLUDED — zero same-person / different-person biometric verification scores.",
    "cross_camera_person_reid": "EXCLUDED — zero cross-camera person re-identification.",
    "demographic_profiling": "EXCLUDED — zero age, gender, race, or skin-tone inference.",
}


def get_model_spec(model_id: str) -> M9ModelSpec:
    if model_id not in M9_MODEL_REGISTRY:
        raise KeyError(f"Unknown M9 model_id '{model_id}'. Available: {sorted(M9_MODEL_REGISTRY.keys())}")
    return M9_MODEL_REGISTRY[model_id]


def list_model_specs() -> List[M9ModelSpec]:
    return list(M9_MODEL_REGISTRY.values())
