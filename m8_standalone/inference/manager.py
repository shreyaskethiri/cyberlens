"""Multi-Runtime Lazy LRU Inference Engine for M8 (ONNX Runtime, OpenVINO CPU/GPU, Pure-PyTorch PARSeq)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

import psutil
import torch

from m8_standalone.models.registry import DICT_DIR, get_model_spec
from m8_standalone.models.verifier import check_supporting_assets, verify_model_weights

os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
logging.getLogger("openvino_telemetry").setLevel(logging.CRITICAL)


@dataclass
class LoadedM8Handle:
    model_id: str
    runtime: str
    device: str
    handle: Any
    weights_sha256: str
    call_count: int = 0


def _load_parseq_pure_pytorch(model_id: str, weights_path: Path) -> Dict[str, Any]:
    from m8_standalone.models._upstream_ref.parseq import PARSeq, Tokenizer

    charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    yaml_p = DICT_DIR / "parseq_94_charset.yaml"
    if yaml_p.is_file():
        for line in yaml_p.read_text(encoding="utf-8").splitlines():
            if "charset_train:" in line:
                raw = line.split("charset_train:", 1)[1].strip()
                if raw.startswith('"') and raw.endswith('"'):
                    raw = bytes(raw[1:-1], "utf-8").decode("unicode_escape")
                if len(raw) >= 90:
                    charset = raw
                break

    tokenizer = Tokenizer(charset)
    is_tiny = model_id == "parseq_tiny"
    model = PARSeq(
        num_tokens=len(tokenizer),
        max_label_length=25,
        img_size=(32, 128),
        patch_size=(4, 8),
        embed_dim=192 if is_tiny else 384,
        enc_num_heads=3 if is_tiny else 6,
        enc_mlp_ratio=4,
        enc_depth=12,
        dec_num_heads=6 if is_tiny else 12,
        dec_mlp_ratio=4,
        dec_depth=1,
        decode_ar=True,
        refine_iters=3,
        dropout=0.1,
    )
    sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    clean_sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return {"model": model, "tokenizer": tokenizer}


class M8InferenceManager:
    """Thread-safe LRU-cached model loader across ONNX Runtime, OpenVINO, and Pure-PyTorch PARSeq."""

    def __init__(self, max_loaded: int = 4, cpu_threads: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._max_loaded = max(1, int(max_loaded))
        self._cpu_threads = int(cpu_threads or max(1, min(os.cpu_count() or 4, 8)))
        self._cache: "OrderedDict[str, LoadedM8Handle]" = OrderedDict()
        self._ov_core: Any = None
        torch.set_num_threads(self._cpu_threads)

    def _get_ov_core(self):
        if self._ov_core is None:
            import openvino as ov
            self._ov_core = ov.Core()
        return self._ov_core

    def detect_hardware(self) -> Dict[str, Any]:
        mem = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        ort_providers = []
        try:
            import onnxruntime as ort
            ort_providers = list(ort.get_available_providers())
        except Exception:
            pass
        ov_devices = []
        try:
            ov_devices = list(self._get_ov_core().available_devices)
        except Exception:
            pass
        return {
            "cpu_count": os.cpu_count() or 1,
            "configured_cpu_threads": self._cpu_threads,
            "total_ram_gb": round(mem.total / (1024 ** 3), 2),
            "available_ram_gb": round(mem.available / (1024 ** 3), 2),
            "process_rss_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
            "onnxruntime_providers": ort_providers,
            "openvino_devices": ov_devices,
            "assets": check_supporting_assets(),
        }

    def get_model(self, model_id: str, runtime: str = "onnxruntime", device: str = "cpu") -> LoadedM8Handle:
        rt = runtime.lower()
        dev = device.lower()
        key = f"{model_id}:{rt}:{dev}"
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                h = self._cache[key]
                h.call_count += 1
                return h

            ver = verify_model_weights(model_id)
            if not ver["verified"]:
                raise RuntimeError(f"M8 model '{model_id}' failed integrity check: {ver['error']}")
            spec = get_model_spec(model_id)

            if rt not in spec.supported_runtimes:
                rt = spec.recommended_runtime

            if rt == "pytorch":
                handle = _load_parseq_pure_pytorch(model_id, spec.file_path)
                used_dev = "cpu"
            elif rt == "openvino":
                core = self._get_ov_core()
                ov_dev = "GPU" if (dev == "gpu" and "GPU" in core.available_devices) else "CPU"
                ov_model = core.read_model(str(spec.file_path))
                compiled = core.compile_model(ov_model, ov_dev)
                handle = {"compiled": compiled}
                used_dev = ov_dev.lower()
            else:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._cpu_threads
                sess = ort.InferenceSession(str(spec.file_path), sess_options=opts, providers=["CPUExecutionProvider"])
                handle = {"session": sess, "input_name": sess.get_inputs()[0].name}
                used_dev = "cpu"

            while len(self._cache) >= self._max_loaded:
                self._cache.popitem(last=False)
                gc.collect()

            entry = LoadedM8Handle(
                model_id=model_id,
                runtime=rt,
                device=used_dev,
                handle=handle,
                weights_sha256=str(ver["actual_sha256"]),
                call_count=1,
            )
            self._cache[key] = entry
            return entry


_DEFAULT_M8_MGR: Optional[M8InferenceManager] = None


def get_inference_manager() -> M8InferenceManager:
    global _DEFAULT_M8_MGR
    if _DEFAULT_M8_MGR is None:
        _DEFAULT_M8_MGR = M8InferenceManager()
    return _DEFAULT_M8_MGR
