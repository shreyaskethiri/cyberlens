"""Thread-safe lazy multi-runtime inference engine for M7 (PyTorch, ONNX Runtime, OpenVINO CPU/GPU)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
import torchvision

from m7_standalone.models.registry import M7ModelSpec, get_model_spec
from m7_standalone.models.verifier import verify_model_weights


os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
logging.getLogger("openvino_telemetry").setLevel(logging.CRITICAL)


@dataclass
class LoadedM7Handle:
    model_id: str
    runtime: str
    device: str
    handle: Any
    loaded_at: float
    last_used_at: float
    weights_sha256: str
    weights_size_bytes: int
    call_count: int = 0


class M7InferenceManager:
    """Shared lazy-loading, LRU-bounded runtime manager across ONNX Runtime, OpenVINO & PyTorch."""

    def __init__(self, max_loaded_models: int = 3, cpu_threads: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._max_loaded_models = max(1, int(max_loaded_models))
        self._cpu_threads = int(cpu_threads or max(1, min(os.cpu_count() or 4, 8)))
        self._cache: "OrderedDict[str, LoadedM7Handle]" = OrderedDict()
        self._ov_core: Any = None
        torch.set_num_threads(self._cpu_threads)

    @property
    def max_loaded_models(self) -> int:
        return self._max_loaded_models

    @max_loaded_models.setter
    def max_loaded_models(self, val: int) -> None:
        with self._lock:
            self._max_loaded_models = max(1, int(val))
            while len(self._cache) > self._max_loaded_models:
                _, ev = self._cache.popitem(last=False)
                del ev
            gc.collect()

    @property
    def cpu_threads(self) -> int:
        return self._cpu_threads

    @cpu_threads.setter
    def cpu_threads(self, val: int) -> None:
        with self._lock:
            self._cpu_threads = max(1, int(val))
            torch.set_num_threads(self._cpu_threads)

    def _get_ov_core(self):
        if self._ov_core is None:
            import openvino as ov
            self._ov_core = ov.Core()
        return self._ov_core

    def detect_hardware(self) -> Dict[str, Any]:
        mem = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        ort_providers: List[str] = []
        try:
            import onnxruntime as ort
            ort_providers = list(ort.get_available_providers())
        except Exception as exc:
            ort_providers = [f"error: {exc}"]
        ov_devices: List[str] = []
        try:
            ov_devices = list(self._get_ov_core().available_devices)
        except Exception as exc:
            ov_devices = [f"error: {exc}"]
        return {
            "cpu_count": os.cpu_count() or 1,
            "configured_cpu_threads": self._cpu_threads,
            "total_ram_gb": round(mem.total / (1024 ** 3), 2),
            "available_ram_gb": round(mem.available / (1024 ** 3), 2),
            "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "onnxruntime_providers": ort_providers,
            "openvino_devices": ov_devices,
            "intel_gpu_available": any(str(d).upper().startswith("GPU") for d in ov_devices),
            "loaded_cache_count": len(self._cache),
            "max_loaded_models": self._max_loaded_models,
        }

    def resolve_runtime_device(
        self, spec: M7ModelSpec, runtime: Optional[str], device: Optional[str]
    ) -> Tuple[str, str]:
        rt = (runtime or spec.recommended_runtime).strip().lower()
        if rt == "auto":
            rt = spec.recommended_runtime
        if rt not in spec.supported_runtimes:
            raise ValueError(
                f"Runtime '{rt}' is not supported by '{spec.model_id}'. Supported: {spec.supported_runtimes}"
            )
        dev = (device or "cpu").strip().upper()
        if dev == "AUTO":
            dev = "CPU"
        if rt == "pytorch":
            if dev == "CUDA" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for PyTorch, but torch.cuda.is_available() is False.")
            if dev not in {"CPU", "CUDA"}:
                raise ValueError(f"Unsupported PyTorch device '{dev}'. Use CPU or CUDA.")
        elif rt == "onnxruntime":
            import onnxruntime as ort
            provs = ort.get_available_providers()
            if dev == "CUDA" and "CUDAExecutionProvider" not in provs:
                raise RuntimeError(f"ONNX Runtime CUDA requested, available providers: {provs}")
            if dev != "CPU" and dev != "CUDA":
                raise ValueError(f"ONNX Runtime device '{dev}' not supported; use CPU.")
        elif rt == "openvino":
            avail = list(self._get_ov_core().available_devices)
            if dev not in avail:
                raise RuntimeError(f"OpenVINO device '{dev}' unavailable. Detected devices: {avail}")
        return rt, dev

    def load_model(
        self,
        model_id: str,
        runtime: Optional[str] = None,
        device: Optional[str] = None,
        verify_sha256: bool = True,
    ) -> LoadedM7Handle:
        spec = get_model_spec(model_id)
        rt, dev = self.resolve_runtime_device(spec, runtime, device)
        key = f"{model_id}::{rt}::{dev}"

        with self._lock:
            if key in self._cache:
                entry = self._cache.pop(key)
                entry.last_used_at = time.time()
                self._cache[key] = entry
                return entry

            ver = verify_model_weights(model_id)
            if ver["status"] in ("MISSING", "EMPTY"):
                raise FileNotFoundError(ver["error"])
            if verify_sha256 and ver["status"] in ("HASH_MISMATCH", "SIZE_MISMATCH"):
                raise RuntimeError(ver["error"])

            if rt == "onnxruntime":
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.intra_op_num_threads = self._cpu_threads
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if dev == "CUDA" else ["CPUExecutionProvider"]
                handle: Any = ort.InferenceSession(str(spec.file_path), sess_options=so, providers=provs)
            elif rt == "openvino":
                core = self._get_ov_core()
                ov_mod = core.read_model(str(spec.file_path))
                cfg = {"INFERENCE_NUM_THREADS": str(self._cpu_threads)} if dev == "CPU" else {}
                handle = core.compile_model(ov_mod, dev, cfg)
            elif rt == "pytorch":
                if model_id != "ssdlite320_mobilenet_v3":
                    raise ValueError(f"No native PyTorch graph loader for '{model_id}'.")
                model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
                sd = torch.load(str(spec.file_path), map_location="cpu", weights_only=True)
                model.load_state_dict(sd, strict=True)
                model.eval()
                if dev == "CUDA":
                    model = model.to("cuda")
                handle = model
            else:
                raise ValueError(f"Unsupported runtime: {rt}")

            while len(self._cache) >= self._max_loaded_models:
                _, evicted = self._cache.popitem(last=False)
                del evicted
                gc.collect()

            now = time.time()
            entry = LoadedM7Handle(
                model_id=model_id,
                runtime=rt,
                device=dev,
                handle=handle,
                loaded_at=now,
                last_used_at=now,
                weights_sha256=str(ver["actual_sha256"] or spec.expected_sha256),
                weights_size_bytes=int(ver["actual_size_bytes"] or spec.expected_size_bytes),
            )
            self._cache[key] = entry
            return entry

    def run_onnx_like(self, entry: LoadedM7Handle, input_array: Any) -> List[Any]:
        with self._lock:
            entry.last_used_at = time.time()
            entry.call_count += 1
        if entry.runtime == "onnxruntime":
            sess = entry.handle
            inp_name = sess.get_inputs()[0].name
            return list(sess.run(None, {inp_name: input_array}))
        if entry.runtime == "openvino":
            compiled = entry.handle
            res = compiled([input_array])
            return [res[compiled.output(i)] for i in range(len(compiled.outputs))]
        raise ValueError(f"run_onnx_like called on non-ONNX runtime '{entry.runtime}'")

    def unload_model(self, model_id: str) -> int:
        removed = 0
        with self._lock:
            for k in list(self._cache.keys()):
                if self._cache[k].model_id == model_id:
                    del self._cache[k]
                    removed += 1
            gc.collect()
        return removed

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


_M7_MANAGER: Optional[M7InferenceManager] = None
_MGR_LOCK = threading.Lock()


def get_inference_manager() -> M7InferenceManager:
    global _M7_MANAGER
    with _MGR_LOCK:
        if _M7_MANAGER is None:
            _M7_MANAGER = M7InferenceManager()
        return _M7_MANAGER
