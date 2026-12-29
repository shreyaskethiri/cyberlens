"""Authoritative M10 Vehicle Appearance Model Registry (Strictly Vehicle-Only; Zero Person/Face Biometrics)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Dict, List


MODELS_DIR = Path(__file__).resolve().parent
ONNX_DIR = MODELS_DIR / "onnx"
OV_DIR = MODELS_DIR / "openvino"


@dataclass(frozen=True)
class M10VehicleModelSpec:
    model_id: str
    display_name: str
    architecture: str
    training_dataset: str
    license_name: str
    commercial_use_allowed: bool
    source_url: str
    onnx_filename: str
    ov_xml_filename: str
    expected_onnx_sha256: str
    expected_onnx_size_bytes: int
    embedding_dim: int
    supported_runtimes: List[str]
    recommended_runtime: str
    intended_task: str = "vehicle_appearance_reid"
    strictly_vehicle_only: bool = True
    person_reid_allowed: bool = False
    limitations: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def onnx_path(self) -> Path:
        return ONNX_DIR / self.onnx_filename

    @property
    def ov_xml_path(self) -> Path:
        return OV_DIR / self.ov_xml_filename if self.ov_xml_filename else Path("")

    @property
    def default_runtime(self) -> str:
        return self.recommended_runtime

    @property
    def sha256(self) -> str:
        return self.expected_onnx_sha256

    @property
    def model_version(self) -> str:
        return "1.0.0"

    @property
    def family(self) -> str:
        return self.architecture

    @property
    def license(self) -> str:
        return self.license_name

    def to_dict(self, check_hash: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        d["onnx_path"] = str(self.onnx_path)
        d["onnx_exists"] = self.onnx_path.is_file()
        d["ov_xml_path"] = str(self.ov_xml_path) if self.ov_xml_filename else None
        d["ov_exists"] = bool(self.ov_xml_filename and self.ov_xml_path.is_file())
        if check_hash and self.onnx_path.is_file():
            h = hashlib.sha256()
            with self.onnx_path.open("rb") as fp:
                while chunk := fp.read(1024 * 1024):
                    h.update(chunk)
            actual = h.hexdigest()
            d["actual_onnx_sha256"] = actual
            d["checksum_verified"] = (actual.lower() == self.expected_onnx_sha256.lower())
        return d


BUILTIN_M10_MODELS: Dict[str, M10VehicleModelSpec] = {
    "osnet_ain_x1_0_vehicle_reid": M10VehicleModelSpec(
        model_id="osnet_ain_x1_0_vehicle_reid",
        display_name="Intel OMZ vehicle-reid-0001 (OSNet-AIN x1.0 VeRi-776)",
        architecture="OSNet-AIN x1.0 (OmniScale Feature Learning)",
        training_dataset="VeRi-776",
        license_name="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx",
        onnx_filename="osnet_ain_x1_0_vehicle_reid.onnx",
        ov_xml_filename="osnet_ain_x1_0_vehicle_reid.xml",
        expected_onnx_sha256="4aaad3e5db648618b0df3d2ff21c61323985ff9e50194c3d2edd4fb87c92d91f",
        expected_onnx_size_bytes=8836743,
        embedding_dim=512,
        supported_runtimes=["openvino", "onnxruntime"],
        recommended_runtime="openvino",
        limitations="Fixed 208x208 input size; trained on VeRi-776 daytime/multi-angle traffic; degrades under extreme motion blur or tiny <24px crops.",
    ),
    "vehicle_reid_siglip2_naflex_512d": M10VehicleModelSpec(
        model_id="vehicle_reid_siglip2_naflex_512d",
        display_name="Vehicle Re-ID SigLIP2-NaFlex 512d (Aspect-Preserving ViT)",
        architecture="SigLIP-2 NaFlex ViT-B/16 + 512-D Metric Projection",
        training_dataset="VeRi-776 + Multi-Day Fixed Camera Vehicle Benchmark",
        license_name="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/occurra/vehicle_reid_siglip2_naflex_512d/resolve/main/vehicle_reid_siglip2_naflex_512d.onnx",
        onnx_filename="vehicle_reid_siglip2_naflex_512d.onnx",
        ov_xml_filename="",
        expected_onnx_sha256="1e8b7ec49712559f6fb9496fd09aaede0607f83936db2c781a98e5f6e6dd630c",
        expected_onnx_size_bytes=377712495,
        embedding_dim=512,
        supported_runtimes=["onnxruntime"],
        recommended_runtime="onnxruntime",
        limitations="Higher CPU latency (~150-300 ms/crop) and ~380 MB RAM; used selectively in MAXIMUM RECOVERY profile or manual re-ranking.",
    ),
    "vehicle_dino_dinov2_int8": M10VehicleModelSpec(
        model_id="vehicle_dino_dinov2_int8",
        display_name="VehicleDINO DINOv2 ViT-B/14 INT8 (VeRi-776 Multi-Task)",
        architecture="DINOv2 ViT-B/14 (LoRA) + SimpleFPN + RT-DETR Attribute/Re-ID Head (INT8 ONNX)",
        training_dataset="VeRi-776 + CompCars",
        license_name="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/wms2537/VehicleDINO/resolve/main/vehicledino_dinov2_int8.onnx",
        onnx_filename="vehicledino_dinov2_int8.onnx",
        ov_xml_filename="",
        expected_onnx_sha256="c8ad401d0fe1f319ab59a12ad0033ac932741823dc732ab461c73d614467870c",
        expected_onnx_size_bytes=145542519,
        embedding_dim=256,
        supported_runtimes=["onnxruntime"],
        recommended_runtime="onnxruntime",
        limitations="560x560 fixed square resize; higher CPU latency (~400-800 ms/crop); complementary DINOv2 256-d geometric/structural representation.",
    ),
}


def get_m10_model_spec(model_id: str) -> M10VehicleModelSpec:
    if model_id not in BUILTIN_M10_MODELS:
        raise ValueError(f"Unknown M10 vehicle model '{model_id}'. Available: {list(BUILTIN_M10_MODELS.keys())}")
    spec = BUILTIN_M10_MODELS[model_id]
    if not spec.strictly_vehicle_only or spec.person_reid_allowed:
        raise RuntimeError(f"Safety violation: model '{model_id}' is not strictly restricted to vehicles.")
    return spec
