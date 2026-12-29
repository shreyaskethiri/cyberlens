"""Authoritative M8 Plate Detection & OCR Model Registry (MIT / Apache-2.0 — No AGPL)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

MODELS_DIR = Path(__file__).resolve().parent
ONNX_DIR = MODELS_DIR / "onnx"
WEIGHTS_DIR = MODELS_DIR / "weights"
DICT_DIR = MODELS_DIR / "dictionaries"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


@dataclass
class M8ModelSpec:
    model_id: str
    display_name: str
    task: str  # plate_detection | plate_ocr | ocr_baseline
    architecture: str
    license: str
    commercial_use_allowed: bool
    source_url: str
    upstream_repo: str
    filename: str
    subdir: str  # onnx | weights | dictionaries | external
    expected_sha256: str
    expected_size_bytes: int
    supported_runtimes: List[str]
    recommended_runtime: str
    limitations: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def file_path(self) -> Path:
        if self.subdir == "onnx":
            return ONNX_DIR / self.filename
        if self.subdir == "weights":
            return WEIGHTS_DIR / self.filename
        if self.subdir == "dictionaries":
            return DICT_DIR / self.filename
        return Path(self.filename)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["file_path"] = str(self.file_path)
        d["file_exists"] = self.file_path.is_file()
        return d


BUILTIN_M8_MODELS: Dict[str, M8ModelSpec] = {
    "yolov9_t384_plate": M8ModelSpec(
        model_id="yolov9_t384_plate",
        display_name="YOLOv9-T384 Plate Detector (Open Image Models)",
        task="plate_detection",
        architecture="YOLOv9-Tiny (End2End ONNX w/ NMS, 384x384)",
        license="MIT",
        commercial_use_allowed=True,
        source_url="https://github.com/ankandrew/fast-plate-ocr / open-image-models",
        upstream_repo="https://github.com/ankandrew/open-image-models",
        filename="yolov9_t384_plate.onnx",
        subdir="onnx",
        expected_sha256="888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
        expected_size_bytes=7771218,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="openvino",
        limitations="384x384 full-frame input drops recall on small distant CCTV plates unless combined with M7 vehicle ROI crop proposals.",
    ),
    "yolov9_s608_plate": M8ModelSpec(
        model_id="yolov9_s608_plate",
        display_name="YOLOv9-S608 Plate Detector (Open Image Models)",
        task="plate_detection",
        architecture="YOLOv9-Small (End2End ONNX w/ NMS, 608x608)",
        license="UNVERIFIED_ASSET_LICENSE",
        commercial_use_allowed=False,
        source_url="https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-s-608-license-plates-end2end.onnx",
        upstream_repo="https://github.com/ankandrew/open-image-models",
        filename="yolov9_s608_plate.onnx",
        subdir="onnx",
        expected_sha256="2b878b38d9aa07b6ddc3ea75c4ffcb39869bc5c218e0a14002f60ab2f7b0be9a",
        expected_size_bytes=28612350,
        supported_runtimes=["onnxruntime"],
        recommended_runtime="onnxruntime",
        limitations="Optional, slower CPU detector; OpenVINO behavior, release-asset rights and independent MP4 accuracy remain unverified.",
    ),
    "plate_rtdetr": M8ModelSpec(
        model_id="plate_rtdetr",
        display_name="RT-DETR License Plate Detector",
        task="plate_detection",
        architecture="RT-DETR ResNet-50/Transformer Plate Detector (640x640)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://huggingface.co/nickmuchi/rtdetr-license-plate-detection",
        upstream_repo="https://github.com/lyuwenyu/RT-DETR",
        filename="plate_rtdetr.onnx",
        subdir="onnx",
        expected_sha256="50f9bf9d7eaa97ade59063ba608107203d0575a84c0fb27e0ebf3bab6f594366",
        expected_size_bytes=80671879,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="onnxruntime",
        limitations="Higher CPU latency (~150-300 ms); optimal for ROI crop or keyframe verification.",
    ),
    "ppocr_v4_rec": M8ModelSpec(
        model_id="ppocr_v4_rec",
        display_name="PaddleOCR v4 CTC Recognizer (SVTR/LCNet)",
        task="plate_ocr",
        architecture="ch_PP-OCRv4_rec ONNX (height=48, dynamic width, 6625-token CTC softmax)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://pypi.org/project/rapidocr-onnxruntime/",
        upstream_repo="https://github.com/PaddlePaddle/PaddleOCR",
        filename="ch_PP-OCRv4_rec_infer.onnx",
        subdir="onnx",
        expected_sha256="48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
        expected_size_bytes=10857958,
        supported_runtimes=["onnxruntime", "openvino"],
        recommended_runtime="onnxruntime",
        limitations="Tuned for horizontal scene text lines; double-line Indian plates require row splitting before inference.",
    ),
    "parseq_tiny": M8ModelSpec(
        model_id="parseq_tiny",
        display_name="PARSeq-Tiny Permutation Scene Text Transformer",
        task="plate_ocr",
        architecture="PARSeq ViT-Tiny (192-dim, 32x128, iterative refinement, 95-class)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt",
        upstream_repo="https://github.com/baudm/parseq",
        filename="parseq_tiny.pt",
        subdir="weights",
        expected_sha256="e7a21b543c98e67414a584c93b1dbb71c26e9463ae4aaa391d54e833660a4711",
        expected_size_bytes=24136675,
        supported_runtimes=["pytorch"],
        recommended_runtime="pytorch",
        limitations=" trained on mixed scene-text charset including lowercase/symbols; uppercase alphanumeric filtering separates visual probabilities from Indian plate grammar.",
    ),
    "parseq_base": M8ModelSpec(
        model_id="parseq_base",
        display_name="PARSeq-Base High-Accuracy Transformer",
        task="plate_ocr",
        architecture="PARSeq ViT-Small/Base (384-dim, 32x128, iterative refinement, 95-class)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        source_url="https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt",
        upstream_repo="https://github.com/baudm/parseq",
        filename="parseq_base.pt",
        subdir="weights",
        expected_sha256="bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",
        expected_size_bytes=95392675,
        supported_runtimes=["pytorch"],
        recommended_runtime="pytorch",
        limitations="Higher CPU latency than PP-OCRv4; yields strongest ambiguity margins on degraded fonts.",
    ),
}


def get_model_catalog() -> Dict[str, M8ModelSpec]:
    return dict(BUILTIN_M8_MODELS)


def get_model_spec(model_id: str) -> M8ModelSpec:
    if model_id not in BUILTIN_M8_MODELS:
        raise KeyError(f"Unknown M8 model_id '{model_id}'. Available: {list(BUILTIN_M8_MODELS.keys())}")
    return BUILTIN_M8_MODELS[model_id]
