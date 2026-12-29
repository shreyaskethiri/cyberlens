"""Genuine CPU-compatible Vehicle Re-ID feature extraction via OpenVINO & ONNX Runtime.

Supported checked-in Apache-2.0 checkpoints:
1. `osnet_ain_x1_0_vehicle_reid` (Intel OMZ vehicle-reid-0001, OpenVINO IR + ONNX, 512-d)
2. `vehicle_reid_siglip2_naflex_512d` (SigLIP2-NaFlex patch-16 Re-ID ONNX, 512-d)

Strict forensic enforcement:
- Strictly rejects non-vehicle classes (`person`, `pedestrian`, `face`) so M10 never computes
  or stores human biometric Re-ID embeddings.
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from m10_standalone.ingestion.track_adapter import PERSON_CLASSES, VEHICLE_CLASSES
from m10_standalone.models.registry import M10VehicleModelSpec, get_m10_model_spec


# Prevent OpenVINO telemetry initialization failures in locked-down/sandboxed Windows shells
os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
if "LOCALAPPDATA" not in os.environ or not os.access(os.environ.get("LOCALAPPDATA", ""), os.W_OK):
    os.environ["LOCALAPPDATA"] = tempfile.gettempdir()

_SESSION_LOCK = threading.RLock()
_CACHED_EXTRACTORS: "OrderedDict[Tuple[str, str], VehicleReIDExtractor]" = OrderedDict()
_MAX_CACHED_EXTRACTORS = 1


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _preprocess_osnet_rgb_208(bgr_crop: np.ndarray) -> np.ndarray:
    """Intel OMZ `vehicle-reid-0001` expects [1, 3, 208, 208] float32 RGB in [0, 255]."""
    resized = cv2.resize(bgr_crop, (208, 208), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    chw = np.transpose(rgb, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _preprocess_vehicledino_560(bgr_crop: np.ndarray) -> np.ndarray:
    """VehicleDINO DINOv2 INT8 expects [1, 3, 560, 560] ImageNet-normalized RGB float32."""
    resized = cv2.resize(bgr_crop, (560, 560), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def _choose_naflex_grid(width: int, height: int, patch_size: int = 16, max_patches: int = 256) -> Tuple[int, int]:
    """Select integer (rows, cols) grid preserving aspect ratio with rows * cols <= max_patches."""
    aspect = max(0.15, min(6.5, float(width) / max(float(height), 1.0)))
    cols_est = math.sqrt(max_patches * aspect)
    rows_est = max_patches / max(cols_est, 1.0)
    cols = max(1, int(round(cols_est)))
    rows = max(1, int(round(rows_est)))
    while rows * cols > max_patches:
        if cols >= rows and cols > 1:
            cols -= 1
        elif rows > 1:
            rows -= 1
        else:
            break
    # Ensure minimum 4x4 grid when crop is tiny
    if rows * cols < 16:
        rows = max(rows, 4)
        cols = max(cols, 4)
    return rows, cols


def _preprocess_siglip2_naflex(bgr_crop: np.ndarray, patch_size: int = 16, max_patches: int = 256) -> Dict[str, np.ndarray]:
    """Verified SigLIP2 NaFlex tokenization for `[B, 256, 768]` ONNX input."""
    h, w = bgr_crop.shape[:2]
    rows, cols = _choose_naflex_grid(w, h, patch_size=patch_size, max_patches=max_patches)
    target_w = cols * patch_size
    target_h = rows * patch_size

    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm_img = (resized / 255.0 - 0.5) / 0.5  # [-1, 1]

    # Reshape (rows, 16, cols, 16, 3) -> (rows, cols, 16, 16, 3) -> (rows*cols, 768)
    patches = (
        norm_img.reshape(rows, patch_size, cols, patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(rows * cols, patch_size * patch_size * 3)
    )
    num_patches = rows * cols
    pixel_values = np.zeros((1, max_patches, patch_size * patch_size * 3), dtype=np.float32)
    pixel_values[0, :num_patches, :] = patches

    attention_mask = np.zeros((1, max_patches), dtype=np.int64)
    attention_mask[0, :num_patches] = 1

    spatial_shapes = np.array([[rows, cols]], dtype=np.int64)
    return {
        "pixel_values": pixel_values,
        "pixel_attention_mask": attention_mask,
        "spatial_shapes": spatial_shapes,
    }


class VehicleReIDExtractor:
    """Lazy-loading cached Vehicle Re-ID embedding extractor."""

    def __init__(self, model_id: str, preferred_runtime: Optional[str] = None) -> None:
        self.spec: M10VehicleModelSpec = get_m10_model_spec(model_id)
        if not self.spec.strictly_vehicle_only or self.spec.person_reid_allowed:
            raise PermissionError("Model violates M10 strict non-biometric policy.")
        self.runtime = preferred_runtime or self.spec.default_runtime
        self._ov_compiled = None
        self._ort_session = None
        self._load_ms: float = 0.0
        self._init_backend()

    @classmethod
    def get_cached(cls, model_id: str, preferred_runtime: Optional[str] = None) -> "VehicleReIDExtractor":
        spec = get_m10_model_spec(model_id)
        rt = preferred_runtime or spec.default_runtime
        key = (model_id, rt)
        with _SESSION_LOCK:
            if key in _CACHED_EXTRACTORS:
                _CACHED_EXTRACTORS.move_to_end(key)
                return _CACHED_EXTRACTORS[key]
            while len(_CACHED_EXTRACTORS) >= _MAX_CACHED_EXTRACTORS:
                _CACHED_EXTRACTORS.popitem(last=False)
                gc.collect()
            _CACHED_EXTRACTORS[key] = cls(model_id=model_id, preferred_runtime=rt)
            return _CACHED_EXTRACTORS[key]

    def _init_backend(self) -> None:
        t0 = time.perf_counter()
        if self.runtime == "openvino" and self.spec.ov_xml_path and Path(self.spec.ov_xml_path).is_file():
            try:
                import openvino as ov

                core = ov.Core()
                model = core.read_model(self.spec.ov_xml_path)
                self._ov_compiled = core.compile_model(model, "CPU")
                self._load_ms = (time.perf_counter() - t0) * 1000.0
                return
            except Exception:
                # Transparently fall back to ONNX Runtime on Windows if OpenVINO runtime fails
                if self.spec.onnx_path and Path(self.spec.onnx_path).is_file():
                    self.runtime = "onnxruntime"
                else:
                    raise

        if self.spec.onnx_path and Path(self.spec.onnx_path).is_file():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
            opts.inter_op_num_threads = 1
            self._ort_session = ort.InferenceSession(
                self.spec.onnx_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.runtime = "onnxruntime"
            self._load_ms = (time.perf_counter() - t0) * 1000.0
            return

        raise FileNotFoundError(f"No valid model checkpoint found for {self.spec.model_id}")

    def extract_embedding(
        self,
        image_bgr: np.ndarray,
        class_name: str = "car",
    ) -> Tuple[np.ndarray, float]:
        """Extract single L2-normalized 512-d vehicle embedding. Strictly refuses person crops."""
        cls_norm = str(class_name or "car").lower().strip()
        if cls_norm in PERSON_CLASSES or cls_norm not in VEHICLE_CLASSES:
            raise ValueError(
                f"M10 biometric block: refusing Re-ID embedding extraction for non-vehicle class '{class_name}'."
            )
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Cannot extract vehicle embedding from empty crop.")

        t0 = time.perf_counter()
        if self.spec.model_id == "osnet_ain_x1_0_vehicle_reid":
            inp = _preprocess_osnet_rgb_208(image_bgr)
            if self._ov_compiled is not None:
                res = self._ov_compiled([inp])
                first_out = next(iter(res.values()))
                raw_vec = np.asarray(first_out, dtype=np.float32).reshape(-1)
            elif self._ort_session is not None:
                in_name = self._ort_session.get_inputs()[0].name
                raw_vec = np.asarray(self._ort_session.run(None, {in_name: inp})[0], dtype=np.float32).reshape(-1)
            else:
                raise RuntimeError("OSNet extractor session is not initialized.")
        elif self.spec.model_id == "vehicle_reid_siglip2_naflex_512d":
            if self._ort_session is None:
                raise RuntimeError("SigLIP2 NaFlex ONNX session is not initialized.")
            feeds = _preprocess_siglip2_naflex(image_bgr)
            raw_vec = np.asarray(self._ort_session.run(None, feeds)[0], dtype=np.float32).reshape(-1)
        elif self.spec.model_id == "vehicle_dino_dinov2_int8":
            if self._ort_session is None:
                raise RuntimeError("VehicleDINO INT8 ONNX session is not initialized.")
            inp = _preprocess_vehicledino_560(image_bgr)
            raw_vec = np.asarray(self._ort_session.run(["reid_embeds"], {"images": inp})[0], dtype=np.float32).reshape(-1)
        else:
            raise ValueError(f"Unsupported M10 extractor model: {self.spec.model_id}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _l2_normalize(raw_vec), round(elapsed_ms, 3)

    def extract_batch_pooled(
        self,
        crops_bgr: List[np.ndarray],
        weights: Optional[List[float]] = None,
        class_name: str = "car",
    ) -> Tuple[np.ndarray, float, int]:
        """Compute quality-weighted pooled L2-normalized embedding across K vehicle observations."""
        if not crops_bgr:
            raise ValueError("No vehicle crops provided for pooling.")
        vecs: List[np.ndarray] = []
        total_ms = 0.0
        for idx, crop in enumerate(crops_bgr):
            v, ms = self.extract_embedding(crop, class_name=class_name)
            w = float(weights[idx]) if weights and idx < len(weights) else 1.0
            vecs.append(v * max(0.05, w))
            total_ms += ms
        pooled = np.sum(np.stack(vecs, axis=0), axis=0)
        return _l2_normalize(pooled), round(total_ms, 3), len(crops_bgr)


def unload_all_m10_models() -> int:
    """Release cached OpenVINO/ONNX extractor sessions to free RAM cleanly."""
    with _SESSION_LOCK:
        n = len(_CACHED_EXTRACTORS)
        _CACHED_EXTRACTORS.clear()
        gc.collect()
        return n
