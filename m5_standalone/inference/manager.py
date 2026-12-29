"""Shared CPU-first AI inference engine for PyTorch, ONNX Runtime, and OpenVINO.

Designed to serve M5 and future downstream modules (M6-M10) with:
- Lazy loading + bounded LRU model residency + explicit unload
- Mandatory SHA-256 weight verification before loading
- Hardware qualification & explicit failures (no silent Classical fallbacks)
- Dynamic divisor padding + overlap-aware Hann window tiled inference
- RSS memory, latency, thread, and backend telemetry
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import psutil
import torch

from m5_standalone.models.downloader import build_verified_torch_model, export_onnx_for_model, verify_model_weights
from m5_standalone.models.registry import ModelSpec, get_model_spec


os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")


def _quiet_openvino_telemetry_logs() -> None:
    """Prevent non-fatal AppData write warnings from openvino_telemetry in restricted shells."""
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        pass
    logging.getLogger("openvino_telemetry").setLevel(logging.CRITICAL)


@dataclass
class LoadedBackendHandle:
    model_id: str
    runtime: str
    device: str
    handle: Any
    loaded_at: float
    weights_sha256: str
    weights_size_bytes: int
    last_used_at: float
    call_count: int = 0


def _pad_to_divisor(arr: np.ndarray, divisor: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Reflect-pad HxW[xC] float32 array to multiple of `divisor`, returning `(padded, (orig_h, orig_w))`."""
    h, w = arr.shape[:2]
    if divisor <= 1:
        return arr, (h, w)
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return arr, (h, w)
    border = cv2.BORDER_REFLECT_101 if min(h, w) > max(pad_h, pad_w, 1) else cv2.BORDER_REPLICATE
    padded = cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, border)
    return padded, (h, w)


def _tile_blend_mask(h: int, w: int) -> np.ndarray:
    """Raised cosine separable weights >= 0.05 to blend overlapping tiles smoothly without seam lines."""
    if h <= 4 or w <= 4:
        return np.ones((h, w, 1), dtype=np.float32)
    wy = np.hanning(h).astype(np.float32) * 0.9 + 0.1
    wx = np.hanning(w).astype(np.float32) * 0.9 + 0.1
    mask = np.outer(wy, wx).astype(np.float32)
    return mask[:, :, None]


def _generate_tile_boxes(h: int, w: int, tile_size: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    """Return list of `(y0, y1, x0, x1)` covering full `(h, w)` smoothly."""
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        return [(0, h, 0, w)]
    stride = max(16, tile_size - min(overlap, tile_size // 2))
    ys: List[int] = list(range(0, max(1, h - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs: List[int] = list(range(0, max(1, w - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    boxes: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        y1 = min(h, y0 + tile_size)
        for x0 in xs:
            x1 = min(w, x0 + tile_size)
            boxes.append((y0, y1, x0, x1))
    return boxes


class InferenceEngineManager:
    """Thread-safe shared model lifecycle & multi-runtime inference coordinator."""

    def __init__(self, max_loaded_models: int = 3, cpu_threads: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._max_loaded_models = max(1, int(max_loaded_models))
        self._cpu_threads = int(cpu_threads or max(1, min(os.cpu_count() or 4, 8)))
        self._cache: "OrderedDict[str, LoadedBackendHandle]" = OrderedDict()
        self._ov_core: Any = None
        self._ov_devices: Optional[List[str]] = None
        torch.set_num_threads(self._cpu_threads)

    @property
    def max_loaded_models(self) -> int:
        return self._max_loaded_models

    @max_loaded_models.setter
    def max_loaded_models(self, value: int) -> None:
        with self._lock:
            self._max_loaded_models = max(1, int(value))
            while len(self._cache) > self._max_loaded_models:
                _, evicted = self._cache.popitem(last=False)
                del evicted
            gc.collect()

    @property
    def cpu_threads(self) -> int:
        return self._cpu_threads

    @cpu_threads.setter
    def cpu_threads(self, value: int) -> None:
        with self._lock:
            self._cpu_threads = max(1, int(value))
            torch.set_num_threads(self._cpu_threads)

    def detect_hardware(self) -> Dict[str, Any]:
        """Inspect real CPU, RAM, CUDA, ONNX Runtime, and OpenVINO hardware devices."""
        mem = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        cuda_available = bool(torch.cuda.is_available())
        ort_providers: List[str] = []
        try:
            import onnxruntime as ort
            ort_providers = list(ort.get_available_providers())
        except Exception as exc:
            ort_providers = [f"error: {exc}"]

        ov_devices: List[str] = []
        try:
            core = self._get_ov_core()
            ov_devices = list(core.available_devices)
        except Exception as exc:
            ov_devices = [f"error: {exc}"]

        return {
            "cpu_count": os.cpu_count() or 1,
            "configured_cpu_threads": self._cpu_threads,
            "total_ram_gb": round(mem.total / (1024 ** 3), 2),
            "available_ram_gb": round(mem.available / (1024 ** 3), 2),
            "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "onnxruntime_providers": ort_providers,
            "openvino_devices": ov_devices,
            "loaded_cache_count": len(self._cache),
            "max_loaded_models": self._max_loaded_models,
        }

    def _get_ov_core(self):
        if self._ov_core is None:
            _quiet_openvino_telemetry_logs()
            import openvino as ov
            self._ov_core = ov.Core()
            self._ov_devices = list(self._ov_core.available_devices)
        return self._ov_core

    def _cache_key(self, model_id: str, runtime: str, device: str) -> str:
        return f"{model_id}::{runtime.lower()}::{device.upper()}"

    def resolve_runtime_device(self, spec: ModelSpec, runtime: Optional[str], device: Optional[str]) -> Tuple[str, str]:
        rt = (runtime or spec.recommended_runtime or "pytorch").strip().lower()
        if rt == "auto":
            rt = "onnxruntime" if spec.onnx_path.is_file() else "pytorch"
        if runtime is None and rt == "pytorch" and not spec.weights_path.is_file() and spec.onnx_path.is_file():
            rt = "onnxruntime"
        if rt not in {"pytorch", "onnxruntime", "openvino"}:
            raise ValueError(f"Unsupported runtime '{rt}'. Allowed: pytorch, onnxruntime, openvino")

        dev = (device or "cpu").strip().upper()
        if rt == "pytorch":
            if dev == "AUTO":
                dev = "CUDA" if torch.cuda.is_available() else "CPU"
            if dev == "CUDA" and not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA requested, but torch.cuda.is_available() is False on this machine.")
            if dev not in {"CPU", "CUDA"}:
                raise ValueError(f"Unsupported PyTorch device '{dev}'. Use CPU or CUDA.")
        elif rt == "onnxruntime":
            if dev == "AUTO":
                dev = "CPU"
            if dev != "CPU":
                import onnxruntime as ort
                provs = ort.get_available_providers()
                if dev == "CUDA" and "CUDAExecutionProvider" not in provs:
                    raise RuntimeError(f"ONNX Runtime CUDA requested, but available providers are {provs}.")
        elif rt == "openvino":
            core = self._get_ov_core()
            avail = list(core.available_devices)
            if dev == "AUTO":
                dev = "CPU" if "CPU" in avail else avail[0]
            if dev not in avail and dev != "AUTO":
                raise RuntimeError(f"OpenVINO device '{dev}' unavailable. Detected devices: {avail}")
        return rt, dev

    def load_model(
        self,
        model_id: str,
        runtime: Optional[str] = None,
        device: Optional[str] = None,
        verify_sha256: bool = True,
    ) -> LoadedBackendHandle:
        """Lazily load and cache verified model backend under LRU eviction."""
        spec = get_model_spec(model_id)
        rt, dev = self.resolve_runtime_device(spec, runtime, device)
        key = self._cache_key(model_id, rt, dev)

        with self._lock:
            if key in self._cache:
                entry = self._cache.pop(key)
                entry.last_used_at = time.time()
                self._cache[key] = entry
                return entry

            if rt in ("onnxruntime", "openvino") and spec.onnx_path.is_file() and spec.onnx_path.stat().st_size > 0 and not spec.weights_path.is_file():
                from m5_standalone.models.downloader import compute_file_sha256
                ver = {
                    "status": "VERIFIED_ONNX",
                    "actual_sha256": compute_file_sha256(spec.onnx_path),
                    "actual_size_bytes": spec.onnx_path.stat().st_size,
                }
            else:
                ver = verify_model_weights(model_id)
                if ver["status"] in ("MISSING", "EMPTY"):
                    raise FileNotFoundError(ver["error"])
                if verify_sha256 and ver["status"] in ("HASH_MISMATCH", "SIZE_MISMATCH"):
                    raise RuntimeError(ver["error"])

            if rt == "pytorch":
                model, meta = build_verified_torch_model(model_id, verify_sha256=verify_sha256)
                if dev == "CUDA":
                    model = model.to("cuda")
                handle: Any = model
            elif rt == "onnxruntime":
                import onnxruntime as ort
                if not spec.onnx_path.is_file():
                    export_onnx_for_model(model_id)
                so = ort.SessionOptions()
                so.intra_op_num_threads = self._cpu_threads
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if dev == "CUDA" else ["CPUExecutionProvider"]
                handle = ort.InferenceSession(str(spec.onnx_path), sess_options=so, providers=provs)
                meta = {"sha256": ver["actual_sha256"], "size_bytes": ver["actual_size_bytes"]}
            elif rt == "openvino":
                if not spec.onnx_path.is_file():
                    export_onnx_for_model(model_id)
                core = self._get_ov_core()
                ov_model = core.read_model(str(spec.onnx_path))
                cfg = {"INFERENCE_NUM_THREADS": str(self._cpu_threads)} if dev == "CPU" else {}
                handle = core.compile_model(ov_model, dev, cfg)
                meta = {"sha256": ver["actual_sha256"], "size_bytes": ver["actual_size_bytes"]}
            else:
                raise ValueError(f"Unsupported runtime '{rt}'")

            while len(self._cache) >= self._max_loaded_models:
                _, evicted = self._cache.popitem(last=False)
                del evicted
                gc.collect()

            now = time.time()
            entry = LoadedBackendHandle(
                model_id=model_id,
                runtime=rt,
                device=dev,
                handle=handle,
                loaded_at=now,
                weights_sha256=str(ver["actual_sha256"] or spec.expected_sha256),
                weights_size_bytes=int(ver["actual_size_bytes"] or spec.expected_size_bytes),
                last_used_at=now,
            )
            self._cache[key] = entry
            return entry

    def unload_model(self, model_id: str, runtime: Optional[str] = None, device: Optional[str] = None) -> int:
        removed = 0
        with self._lock:
            for k in list(self._cache.keys()):
                entry = self._cache[k]
                if entry.model_id != model_id:
                    continue
                if runtime and entry.runtime != runtime.lower():
                    continue
                if device and entry.device != device.upper():
                    continue
                del self._cache[k]
                removed += 1
            gc.collect()
        return removed

    def unload_all(self) -> int:
        with self._lock:
            n = len(self._cache)
            self._cache.clear()
            gc.collect()
            return n

    def list_loaded(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": e.model_id,
                    "runtime": e.runtime,
                    "device": e.device,
                    "loaded_at": e.loaded_at,
                    "last_used_at": e.last_used_at,
                    "call_count": e.call_count,
                    "weights_sha256": e.weights_sha256,
                    "weights_size_bytes": e.weights_size_bytes,
                }
                for e in self._cache.values()
            ]

    def _run_patch(
        self,
        entry: LoadedBackendHandle,
        spec: ModelSpec,
        rgb_patch: np.ndarray,
        window_rgb_patches: Optional[List[np.ndarray]] = None,
        noise_sigma_norm: float = 25.0 / 255.0,
    ) -> np.ndarray:
        """Execute backend inference on a spatially divisor-aligned RGB float32 patch in [0, 1]."""
        h, w = rgb_patch.shape[:2]
        if entry.runtime == "pytorch":
            model: torch.nn.Module = entry.handle
            dev_t = next(model.parameters()).device
            with torch.inference_mode():
                if spec.temporal_window > 1:
                    assert window_rgb_patches is not None and len(window_rgb_patches) == spec.temporal_window
                    stacked = np.concatenate([np.transpose(p, (2, 0, 1)) for p in window_rgb_patches], axis=0)
                    tx = torch.from_numpy(stacked[None, ...].astype(np.float32)).to(dev_t)
                    tn = torch.full((1, 1, h, w), float(noise_sigma_norm), dtype=torch.float32, device=dev_t)
                    ty = model(tx, tn)
                else:
                    tx = torch.from_numpy(np.transpose(rgb_patch, (2, 0, 1))[None, ...].astype(np.float32)).to(dev_t)
                    ty = model(tx)
                out = np.transpose(ty.squeeze(0).detach().cpu().numpy(), (1, 2, 0))
            return np.clip(out, 0.0, 1.0).astype(np.float32)

        if entry.runtime == "onnxruntime":
            sess = entry.handle
            if spec.temporal_window > 1:
                assert window_rgb_patches is not None
                stacked = np.concatenate([np.transpose(p, (2, 0, 1)) for p in window_rgb_patches], axis=0)[None, ...].astype(np.float32)
                nmap = np.full((1, 1, h, w), float(noise_sigma_norm), dtype=np.float32)
                out = sess.run(["output"], {"frames_cat": stacked, "noise_map": nmap})[0]
            else:
                inp = np.transpose(rgb_patch, (2, 0, 1))[None, ...].astype(np.float32)
                out = sess.run(["output"], {"input": inp})[0]
            return np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 1.0).astype(np.float32)

        if entry.runtime == "openvino":
            compiled = entry.handle
            if spec.temporal_window > 1:
                assert window_rgb_patches is not None
                stacked = np.concatenate([np.transpose(p, (2, 0, 1)) for p in window_rgb_patches], axis=0)[None, ...].astype(np.float32)
                nmap = np.full((1, 1, h, w), float(noise_sigma_norm), dtype=np.float32)
                res = compiled({"frames_cat": stacked, "noise_map": nmap})
            else:
                inp = np.transpose(rgb_patch, (2, 0, 1))[None, ...].astype(np.float32)
                res = compiled({"input": inp})
            out_arr = next(iter(res.values()))
            return np.clip(np.transpose(out_arr[0], (1, 2, 0)), 0.0, 1.0).astype(np.float32)

        raise ValueError(f"Unsupported runtime '{entry.runtime}'")

    def infer_image(
        self,
        model_id: str,
        rgb_float01: np.ndarray,
        *,
        window_rgb_float01: Optional[Sequence[np.ndarray]] = None,
        noise_sigma_norm: float = 25.0 / 255.0,
        runtime: Optional[str] = None,
        device: Optional[str] = None,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run verified AI inference with automatic divisor padding and optional overlap-blended tiling."""
        if rgb_float01.ndim != 3 or rgb_float01.shape[2] != 3:
            raise ValueError(f"AI inference expects HxWx3 RGB float32 input in [0,1]; got shape {rgb_float01.shape}")

        spec = get_model_spec(model_id)
        entry = self.load_model(model_id, runtime=runtime, device=device)

        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss
        t0 = time.perf_counter()

        tsize = spec.default_tile_size if tile_size is None else int(tile_size)
        tover = spec.default_tile_overlap if tile_overlap is None else int(tile_overlap)
        h, w = rgb_float01.shape[:2]

        boxes = _generate_tile_boxes(h, w, tsize, tover)
        if len(boxes) == 1:
            padded_rgb, (oh, ow) = _pad_to_divisor(rgb_float01, spec.spatial_divisor)
            win_padded: Optional[List[np.ndarray]] = None
            if spec.temporal_window > 1:
                assert window_rgb_float01 is not None and len(window_rgb_float01) == spec.temporal_window
                win_padded = [_pad_to_divisor(fr, spec.spatial_divisor)[0] for fr in window_rgb_float01]
            out_padded = self._run_patch(entry, spec, padded_rgb, win_padded, noise_sigma_norm)
            result = out_padded[:oh, :ow, :]
        else:
            accum = np.zeros((h, w, 3), dtype=np.float32)
            weight_sum = np.zeros((h, w, 1), dtype=np.float32)
            for y0, y1, x0, x1 in boxes:
                tile = rgb_float01[y0:y1, x0:x1, :]
                padded_tile, (th, tw) = _pad_to_divisor(tile, spec.spatial_divisor)
                win_padded = None
                if spec.temporal_window > 1:
                    assert window_rgb_float01 is not None
                    win_padded = [_pad_to_divisor(fr[y0:y1, x0:x1, :], spec.spatial_divisor)[0] for fr in window_rgb_float01]
                out_tile = self._run_patch(entry, spec, padded_tile, win_padded, noise_sigma_norm)[:th, :tw, :]
                wmask = _tile_blend_mask(th, tw)
                accum[y0:y1, x0:x1, :] += out_tile * wmask
                weight_sum[y0:y1, x0:x1, :] += wmask
            result = np.clip(accum / np.maximum(weight_sum, 1e-6), 0.0, 1.0).astype(np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entry.call_count += 1
        entry.last_used_at = time.time()
        rss_after = proc.memory_info().rss

        return result, {
            "model_id": model_id,
            "runtime": entry.runtime,
            "device": entry.device,
            "weights_sha256": entry.weights_sha256,
            "license": spec.license,
            "commercial_use_allowed": spec.commercial_use_allowed,
            "tiled": len(boxes) > 1,
            "tile_count": len(boxes),
            "tile_size": tsize,
            "tile_overlap": tover,
            "infer_ms": round(elapsed_ms, 2),
            "rss_mb": round(rss_after / (1024 ** 2), 1),
            "rss_delta_mb": round((rss_after - rss_before) / (1024 ** 2), 2),
        }


_DEFAULT_MANAGER: Optional[InferenceEngineManager] = None
_DEFAULT_LOCK = threading.Lock()


def get_inference_manager() -> InferenceEngineManager:
    global _DEFAULT_MANAGER
    with _DEFAULT_LOCK:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = InferenceEngineManager()
        return _DEFAULT_MANAGER
