"""Thread-safe lazy model loader, LRU memory cache & CPU/OpenVINO/ONNX execution manager."""

from __future__ import annotations

from collections import OrderedDict
import gc
import os
from threading import RLock
import time
from typing import Any, Dict, List, Optional, Tuple

from m9_standalone.models.registry import M9_MODEL_REGISTRY, get_model_spec
from m9_standalone.models.verifier import verify_model_file


os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")


def detect_available_runtimes() -> Dict[str, Any]:
    """Detect locally available CPU/iGPU runtimes on Windows without guessing."""
    info: Dict[str, Any] = {
        "opencv_yn": False,
        "onnxruntime_providers": [],
        "openvino_devices": [],
        "pytorch_cpu": False,
        "pytorch_threads": 0,
    }
    try:
        import cv2

        info["opencv_yn"] = hasattr(cv2, "FaceDetectorYN")
    except Exception:
        pass
    try:
        import onnxruntime as ort

        info["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception:
        pass
    try:
        import openvino as ov

        core = ov.Core()
        info["openvino_devices"] = list(core.available_devices)
    except Exception:
        pass
    try:
        import torch

        info["pytorch_cpu"] = True
        info["pytorch_threads"] = int(torch.get_num_threads())
    except Exception:
        pass
    return info


class M9InferenceManager:
    """Lazy-loading LRU manager for YuNet, SCRFD, GFPGANv1.4, and CodeFormer."""

    def __init__(self, *, max_heavy_models: int = 2, cpu_threads: Optional[int] = None) -> None:
        self._lock = RLock()
        self._cache: OrderedDict[Tuple[str, str], Any] = OrderedDict()
        self._load_times_ms: Dict[str, float] = {}
        self._max_heavy_models = max(1, int(max_heavy_models))
        self._cpu_threads = cpu_threads or max(2, min(8, (os.cpu_count() or 4)))
        self._configure_threads()

    def _configure_threads(self) -> None:
        try:
            import torch

            torch.set_num_threads(self._cpu_threads)
        except Exception:
            pass

    def _evict_if_needed(self) -> None:
        heavy_keys = [k for k in self._cache.keys() if k[0] in ("gfpgan_v1_4", "codeformer_v0_1")]
        while len(heavy_keys) > self._max_heavy_models:
            oldest = heavy_keys.pop(0)
            self._cache.pop(oldest, None)
            gc.collect()

    def load_model(self, model_id: str, *, runtime: str = "auto") -> Tuple[Any, str]:
        spec = get_model_spec(model_id)
        if runtime == "auto":
            runtime = spec.supported_runtimes[0]
        if runtime not in spec.supported_runtimes:
            raise ValueError(f"Runtime '{runtime}' not supported for {model_id}: {spec.supported_runtimes}")

        key = (model_id, runtime)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key], runtime

            ver = verify_model_file(spec, check_hash=False)
            if not ver["verified"]:
                raise FileNotFoundError(
                    f"Model file for '{model_id}' missing or size mismatch at {spec.absolute_path}"
                )

            t0 = time.perf_counter()
            obj = self._instantiate(model_id, str(spec.absolute_path), runtime)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._load_times_ms[f"{model_id}:{runtime}"] = round(elapsed_ms, 2)
            self._cache[key] = obj
            self._cache.move_to_end(key)
            self._evict_if_needed()
            return obj, runtime

    def _instantiate(self, model_id: str, path: str, runtime: str) -> Any:
        if runtime == "opencv_yn" and model_id == "yunet_2023mar":
            import cv2

            return cv2.FaceDetectorYN.create(path, "", (640, 640), 0.45, 0.30, 5000)

        if runtime == "onnxruntime":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._cpu_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

        if runtime == "openvino":
            import openvino as ov

            core = ov.Core()
            device = "CPU"
            ov_model = core.read_model(path)
            return core.compile_model(ov_model, device_name=device)

        if runtime == "pytorch_cpu" and model_id == "gfpgan_v1_4":
            import torch
            from m9_standalone.models._upstream_ref.gfpgan import GFPGANv1Clean

            net = GFPGANv1Clean(
                out_size=512,
                num_style_feat=512,
                channel_multiplier=2,
                decoder_load_path=None,
                fix_decoder=True,
                num_mlp=8,
                input_is_latent=True,
                different_w=True,
                narrow=1,
                sft_half=True,
            )
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = ckpt.get("params_ema") or ckpt.get("params") or ckpt
            net.load_state_dict(state, strict=True)
            net.eval()
            for p in net.parameters():
                p.requires_grad = False
            return net

        if runtime == "pytorch_cpu" and model_id == "codeformer_v0_1":
            import torch
            from m9_standalone.models._upstream_ref.codeformer import CodeFormer

            net = CodeFormer(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            )
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = ckpt.get("params_ema") or ckpt.get("params") or ckpt
            net.load_state_dict(state, strict=True)
            net.eval()
            for p in net.parameters():
                p.requires_grad = False
            return net

        raise RuntimeError(f"Unsupported instantiation combination: {model_id} on {runtime}")

    def unload(self, model_id: Optional[str] = None) -> List[str]:
        with self._lock:
            if model_id is None:
                removed = [f"{k[0]}:{k[1]}" for k in self._cache.keys()]
                self._cache.clear()
                gc.collect()
                return removed
            removed = []
            for k in list(self._cache.keys()):
                if k[0] == model_id:
                    self._cache.pop(k, None)
                    removed.append(f"{k[0]}:{k[1]}")
            if removed:
                gc.collect()
            return removed

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded": [f"{k[0]}:{k[1]}" for k in self._cache.keys()],
                "load_times_ms": dict(self._load_times_ms),
                "cpu_threads": self._cpu_threads,
                "max_heavy_models": self._max_heavy_models,
                "runtimes": detect_available_runtimes(),
            }


_DEFAULT_MANAGER: Optional[M9InferenceManager] = None


def get_inference_manager() -> M9InferenceManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = M9InferenceManager()
    return _DEFAULT_MANAGER
