"""Authoritative M7 Detection & Segmentation Model Registry (permissive Apache-2.0 / BSD-3-Clause)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List


MODELS_DIR = Path(__file__).resolve().parent
ONNX_DIR = MODELS_DIR / "onnx"
WEIGHTS_DIR = MODELS_DIR / "weights"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


@dataclass
class M7ModelSpec:
    model_id: str
    display_name: str
    task: str  # detection | instance_segmentation
    architecture: str
    license: str
    commercial_use_allowed: bool
    source_url: str
    upstream_repo: str
    filename: str
    is_onnx: bool
    expected_sha256: str
    expected_size_bytes: int
    default_input_size: int
    supported_runtimes: List[str]
    recommended_runtime: str
    num_classes: int = 80
    limitations: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def file_path(self) -> Path:
        return (ONNX_DIR if self.is_onnx else WEIGHTS_DIR) / self.filename

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["file_path"] = str(self.file_path)
        d["file_exists"] = self.file_path.is_file()
        return d


BUILTIN_M7_MODELS: Dict[str, M7ModelSpec] = {
    "yolox_nano": M7ModelSpec(
        model_id="yolox_nano",
        display_name="YOLOX-Nano (COCO 80-Class Fast CPU Detector)",
        task="detection",
        architecture="YOLOX-Nano CSPDarknet (Depthwise-Separable)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_nano.onnx",
        upstream_repo="https://github.com/Megvii-BaseDetection/YOLOX",
        filename="yolox_nano.onnx",
        is_onnx=True,
        expected_sha256="c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        expected_size_bytes=3659407,
        default_input_size=416,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="openvino",
        limitations="Tiny 0.91M-param model tuned for fast CPU throughput; reduced recall on very small distant CCTV targets without tiling.",
    ),
    "yolox_s": M7ModelSpec(
        model_id="yolox_s",
        display_name="YOLOX-S (COCO 80-Class Balanced Detector)",
        task="detection",
        architecture="YOLOX-S CSPDarknet + PAFPN",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_s.onnx",
        upstream_repo="https://github.com/Megvii-BaseDetection/YOLOX",
        filename="yolox_s.onnx",
        is_onnx=True,
        expected_sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        expected_size_bytes=35858002,
        default_input_size=640,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="onnxruntime",
        limitations="COCO-trained daytime bias; does not include native Indian auto-rickshaw/helmet/plate sub-classes; selected instead of Ultralytics AGPL-3.0 models.",
    ),
    "rtmdet_ins_tiny": M7ModelSpec(
        model_id="rtmdet_ins_tiny",
        display_name="RTMDet-Ins-Tiny (COCO 80-Class Instance Segmentation)",
        task="instance_segmentation",
        architecture="OpenMMLab RTMDet-Ins-Tiny (CSPNeXt + Mask Head)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/tori29umai/rtmdet-ins-onnx-person-masks/resolve/main/models/tiny/rtmdet-ins_tiny_640x640.onnx",
        upstream_repo="https://github.com/open-mmlab/mmdetection",
        filename="rtmdet_ins_tiny.onnx",
        is_onnx=True,
        expected_sha256="99ee670820c4493aa13e20578b6a8e39781c319846dc41796a77765734beac5c",
        expected_size_bytes=24032356,
        default_input_size=640,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="onnxruntime",
        limitations="Fixed 640x640 static ONNX graph; mask boundaries smooth coarse contours on heavily compressed distant subjects.",
    ),
    "ssdlite320_mobilenet_v3": M7ModelSpec(
        model_id="ssdlite320_mobilenet_v3",
        display_name="SSDlite320 MobileNetV3-Large (TorchVision Native PyTorch)",
        task="detection",
        architecture="MobileNetV3-Large + SSDLite",
        license="BSD-3-Clause",
        commercial_use_allowed=True,
        source_url="https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        upstream_repo="https://github.com/pytorch/vision",
        filename="ssdlite320_mobilenet_v3_large.pth",
        is_onnx=False,
        expected_sha256="a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
        expected_size_bytes=14069355,
        default_input_size=320,
        supported_runtimes=["pytorch"],
        recommended_runtime="pytorch",
        limitations="320x320 mobile native input misses very small distant objects; retained as BSD-3-Clause PyTorch native baseline.",
    ),
}


def get_model_catalog() -> Dict[str, M7ModelSpec]:
    specs = {k: M7ModelSpec(**{**asdict(v), "extra": dict(v.extra)}) for k, v in BUILTIN_M7_MODELS.items()}
    if MANIFEST_PATH.is_file():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for mid, rec in data.get("models", {}).items():
                if mid in specs:
                    if rec.get("expected_sha256"):
                        specs[mid].expected_sha256 = str(rec["expected_sha256"])
                    if rec.get("expected_size_bytes"):
                        specs[mid].expected_size_bytes = int(rec["expected_size_bytes"])
        except Exception:
            pass
    return specs


def get_model_spec(model_id: str) -> M7ModelSpec:
    cat = get_model_catalog()
    if model_id not in cat:
        raise KeyError(f"Unknown M7 model '{model_id}'. Available: {sorted(cat.keys())}")
    return cat[model_id]


def list_model_specs() -> List[Dict[str, Any]]:
    return [s.to_dict() for s in get_model_catalog().values()]
