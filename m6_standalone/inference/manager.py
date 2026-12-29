"""Thread-safe CPU-first multi-runtime inference engine for M6 (PyTorch, ONNX Runtime, OpenVINO).

Supports:
- Mandatory SHA-256 weight/ONNX verification before loading
- Bounded LRU model cache + explicit unload
- Dynamic divisor padding + scale-aware (1x / 2x / 4x) Hann-blended tiled stitching
- Sequence 5D temporal execution for BasicVSR++ with spatial tiling
- Explicit error reporting on unsupported runtime/device (no silent fake fallbacks)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gc
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

from m5_standalone.inference.manager import _generate_tile_boxes, _pad_to_divisor, _tile_blend_mask
from m6_standalone.models.downloader import build_verified_torch_model, export_onnx_for_model, verify_model_weights
from m6_standalone.models.registry import ModelSpec, get_model_spec


os.environ.setdefault("OPENVINO_TELEMETRY_OPT_OUT", "1")
logging.getLogger("openvino_telemetry").setLevel(logging.CRITICAL)


@dataclass
class LoadedM6Handle:
    model_id: str
    runtime: str
    device: str
    handle: Any
    loaded_at: float
    weights_sha256: str
    weights_size_bytes: int
    last_used_at: float
    call_count: int = 0


def _pad_sequence_to_divisor(seq: np.ndarray, divisor: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Reflect-pad `(T, H, W, C)` float32 array spatially to multiple of `divisor`."""
    t, h, w, c = seq.shape
    if divisor <= 1:
        return seq, (h, w)
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return seq, (h, w)
    border = cv2.BORDER_REFLECT_101 if min(h, w) > max(pad_h, pad_w, 1) else cv2.BORDER_REPLICATE
    padded = np.stack([cv2.copyMakeBorder(seq[i], 0, pad_h, 0, pad_w, border) for i in range(t)], axis=0)
    return padded, (h, w)


class M6InferenceManager:
    """Thread-safe shared model lifecycle & scale-aware inference engine for M6."""

    def __init__(self, max_loaded_models: int = 2) -> None:
        self._max_loaded = max(1, int(max_loaded_models))
        self._lock = threading.RLock()
        self._cache: "OrderedDict[Tuple[str, str, str], LoadedM6Handle]" = OrderedDict()
        self._ov_core: Any = None
        self._device_caps: Optional[Dict[str, Any]] = None

    def get_device_capabilities(self, refresh: bool = False) -> Dict[str, Any]:
        if self._device_caps is not None and not refresh:
            return dict(self._device_caps)
        caps: Dict[str, Any] = {
            "cpu_count": os.cpu_count() or 4,
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "onnxruntime_providers": [],
            "openvino_devices": [],
            "intel_gpu_available": False,
        }
        try:
            import onnxruntime as ort
            caps["onnxruntime_providers"] = list(ort.get_available_providers())
        except Exception:
            pass
        try:
            import openvino as ov
            core = self._get_ov_core()
            devs = list(core.available_devices)
            caps["openvino_devices"] = devs
            caps["intel_gpu_available"] = any(d.upper().startswith("GPU") for d in devs)
        except Exception:
            pass
        self._device_caps = caps
        return dict(caps)

    def _get_ov_core(self) -> Any:
        if self._ov_core is None:
            import openvino as ov
            self._ov_core = ov.Core()
        return self._ov_core

    def resolve_runtime_and_device(self, spec: ModelSpec, runtime: str = "auto", device: str = "auto") -> Tuple[str, str]:
        rt = (runtime or "auto").lower()
        dev = (device or "auto").lower()
        if rt == "auto":
            rt = spec.recommended_runtime
            # Prefer onnxruntime on CPU if PyTorch-exported ONNX doesn't exist yet unless explicitly requested
            if rt in ("onnxruntime", "openvino") and not spec.onnx_path.is_file() and "pytorch" in spec.supported_runtimes:
                rt = "pytorch"
        if rt not in spec.supported_runtimes:
            raise ValueError(f"Runtime '{rt}' is not supported for '{spec.model_id}'. Supported: {spec.supported_runtimes}")

        if dev == "auto":
            if rt == "pytorch" and torch.cuda.is_available():
                dev = "cuda"
            else:
                dev = "cpu"  # Safe CPU default avoiding Intel iGPU cold JIT stalls on transformers
        if rt == "onnxruntime" and dev not in ("cpu", "dml"):
            if dev == "gpu":
                caps = self.get_device_capabilities()
                dev = "dml" if "DmlExecutionProvider" in caps.get("onnxruntime_providers", []) else "cpu"
            else:
                dev = "cpu"
        if rt == "pytorch" and dev not in ("cpu", "cuda"):
            dev = "cpu"
        if rt == "pytorch" and dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested PyTorch CUDA device, but torch.cuda.is_available() is False.")
        if rt == "openvino" and dev not in ("cpu", "gpu", "auto"):
            raise ValueError(f"Unsupported OpenVINO device '{dev}'")
        if rt == "openvino" and dev == "gpu":
            caps = self.get_device_capabilities()
            if not caps.get("intel_gpu_available"):
                raise RuntimeError(f"Requested OpenVINO GPU, but available devices are {caps.get('openvino_devices')}")
        return rt, dev

    def _evict_if_needed(self) -> None:
        while len(self._cache) >= self._max_loaded:
            _, evicted = self._cache.popitem(last=False)
            del evicted.handle
            gc.collect()

    def load_model(self, model_id: str, runtime: str = "auto", device: str = "auto") -> LoadedM6Handle:
        spec = get_model_spec(model_id)
        rt, dev = self.resolve_runtime_and_device(spec, runtime, device)
        key = (model_id, rt, dev)
        with self._lock:
            if key in self._cache:
                h = self._cache[key]
                self._cache.move_to_end(key)
                h.last_used_at = time.time()
                return h

            self._evict_if_needed()
            v = verify_model_weights(model_id)
            if not v["path"] or not os.path.isfile(v["path"]) or v["status"] in ("MISSING", "EMPTY"):
                raise FileNotFoundError(v["error"] or f"Missing artifact for {model_id}")
            if v["status"] in ("HASH_MISMATCH", "SIZE_MISMATCH"):
                raise RuntimeError(v["error"] or f"Checksum mismatch for {model_id}")

            if rt == "pytorch":
                model, meta = build_verified_torch_model(model_id, verify_sha256=True)
                if dev == "cuda":
                    model = model.cuda()
                handle_obj: Any = model
                sha_used = str(meta["sha256"])
                sz_used = int(meta["size_bytes"])
            elif rt == "onnxruntime":
                import onnxruntime as ort
                if not spec.onnx_path.is_file():
                    export_onnx_for_model(model_id)
                so = ort.SessionOptions()
                so.log_severity_level = 3
                so.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 4)))
                so.inter_op_num_threads = 1
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if dev == "dml" else ["CPUExecutionProvider"]
                handle_obj = ort.InferenceSession(str(spec.onnx_path), sess_options=so, providers=providers)
                sha_used = str(v["actual_sha256"])
                sz_used = int(v["actual_size_bytes"])
            elif rt == "openvino":
                if not spec.onnx_path.is_file():
                    export_onnx_for_model(model_id)
                core = self._get_ov_core()
                ov_dev = "GPU" if dev == "gpu" else ("AUTO" if dev == "auto" else "CPU")
                ov_model = core.read_model(str(spec.onnx_path))
                cfg = {"PERFORMANCE_HINT": "LATENCY"}
                if ov_dev == "CPU":
                    cfg["INFERENCE_NUM_THREADS"] = str(max(1, min(8, (os.cpu_count() or 4))))
                compiled = core.compile_model(ov_model, ov_dev, cfg)
                handle_obj = compiled
                sha_used = str(v["actual_sha256"])
                sz_used = int(v["actual_size_bytes"])
            else:
                raise RuntimeError(f"Unsupported runtime '{rt}'")

            entry = LoadedM6Handle(
                model_id=model_id,
                runtime=rt,
                device=dev,
                handle=handle_obj,
                loaded_at=time.time(),
                weights_sha256=sha_used,
                weights_size_bytes=sz_used,
                last_used_at=time.time(),
                call_count=0,
            )
            self._cache[key] = entry
            return entry

    def unload_model(self, model_id: Optional[str] = None) -> int:
        with self._lock:
            if model_id is None:
                n = len(self._cache)
                self._cache.clear()
                gc.collect()
                return n
            keys = [k for k in self._cache if k[0] == model_id]
            for k in keys:
                h = self._cache.pop(k)
                del h.handle
            gc.collect()
            return len(keys)

    def get_loaded_summary(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": h.model_id,
                    "runtime": h.runtime,
                    "device": h.device,
                    "call_count": h.call_count,
                    "weights_sha256": h.weights_sha256[:16],
                }
                for h in self._cache.values()
            ]

    def _run_rgb01_tile(self, entry: LoadedM6Handle, spec: ModelSpec, tile_rgb01: np.ndarray) -> np.ndarray:
        """Execute single RGB float32 `[0, 1]` `(H, W, 3)` tile cleanly -> `(H*scale, W*scale, 3)`."""
        th, tw = tile_rgb01.shape[:2]
        padded, (orig_h, orig_w) = _pad_to_divisor(tile_rgb01.astype(np.float32), spec.spatial_divisor)
        min_dim = int(spec.architecture_params.get("min_dim", 64 if spec.spatial_divisor >= 16 else 32))
        if padded.shape[0] < min_dim or padded.shape[1] < min_dim:
            eh = max(0, min_dim - padded.shape[0])
            ew = max(0, min_dim - padded.shape[1])
            # Replicate/reflect safely even if border is larger than tile size
            border = cv2.BORDER_REFLECT_101 if min(padded.shape[0], padded.shape[1]) > max(eh, ew) + 1 else cv2.BORDER_REPLICATE
            padded = cv2.copyMakeBorder(padded, 0, eh, 0, ew, border)
            padded, _ = _pad_to_divisor(padded, spec.spatial_divisor)
        nchw = np.ascontiguousarray(np.transpose(padded, (2, 0, 1))[None, ...], dtype=np.float32)

        if entry.runtime == "pytorch":
            t_in = torch.from_numpy(nchw)
            if entry.device == "cuda":
                t_in = t_in.cuda()
            with torch.inference_mode():
                t_out = entry.handle(t_in)
            out_nchw = t_out.detach().cpu().numpy()
        elif entry.runtime == "onnxruntime":
            in_name = entry.handle.get_inputs()[0].name
            out_name = entry.handle.get_outputs()[0].name
            out_nchw = entry.handle.run([out_name], {in_name: nchw})[0]
        elif entry.runtime == "openvino":
            req = entry.handle.create_infer_request()
            in_port = entry.handle.input(0)
            req.infer({in_port: nchw})
            out_nchw = req.get_output_tensor(0).data
        else:
            raise RuntimeError(f"Unsupported runtime '{entry.runtime}'")

        sc = max(1, int(spec.native_scale))
        hwc = np.transpose(out_nchw[0], (1, 2, 0)).astype(np.float32)
        return np.clip(hwc[: orig_h * sc, : orig_w * sc, :], 0.0, 1.0)

    def infer_image(
        self,
        model_id: str,
        bgr_norm01: np.ndarray,
        *,
        runtime: str = "auto",
        device: str = "auto",
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run single-frame scale-aware AI inference on BGR `[0, 1]` float32 image."""
        t0 = time.perf_counter()
        spec = get_model_spec(model_id)
        if spec.temporal_window > 1:
            raise ValueError(f"Model '{model_id}' is temporal (window={spec.temporal_window}); call infer_video_sequence.")
        entry = self.load_model(model_id, runtime=runtime, device=device)

        h, w = bgr_norm01.shape[:2]
        is_gray = bgr_norm01.ndim == 2 or (bgr_norm01.ndim == 3 and bgr_norm01.shape[2] == 1)
        bgr3 = np.stack([bgr_norm01.squeeze()] * 3, axis=-1) if is_gray else bgr_norm01[:, :, :3]
        rgb01 = np.ascontiguousarray(bgr3[:, :, ::-1], dtype=np.float32)

        tsize = spec.default_tile_size if tile_size is None else int(tile_size)
        toverlap = spec.default_tile_overlap if tile_overlap is None else int(tile_overlap)
        boxes = _generate_tile_boxes(h, w, tsize, toverlap)

        sc = max(1, int(spec.native_scale))
        if len(boxes) == 1:
            out_rgb = self._run_rgb01_tile(entry, spec, rgb01)
        else:
            acc = np.zeros((h * sc, w * sc, 3), dtype=np.float32)
            w_acc = np.zeros((h * sc, w * sc, 1), dtype=np.float32)
            for y0, y1, x0, x1 in boxes:
                tile_out = self._run_rgb01_tile(entry, spec, rgb01[y0:y1, x0:x1])
                mask = _tile_blend_mask(tile_out.shape[0], tile_out.shape[1])
                acc[y0 * sc : y1 * sc, x0 * sc : x1 * sc] += tile_out * mask
                w_acc[y0 * sc : y1 * sc, x0 * sc : x1 * sc] += mask
            out_rgb = np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)

        out_bgr = np.ascontiguousarray(out_rgb[:, :, ::-1], dtype=np.float32)
        if is_gray:
            out_bgr = out_bgr.mean(axis=2, keepdims=True) if bgr_norm01.ndim == 3 else out_bgr.mean(axis=2)

        entry.call_count += 1
        entry.last_used_at = time.time()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tel = {
            "model_id": model_id,
            "runtime_used": entry.runtime,
            "device_used": entry.device,
            "native_scale": sc,
            "tiles": len(boxes),
            "tile_size": tsize,
            "elapsed_ms": round(elapsed_ms, 2),
            "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
            "weights_sha256": entry.weights_sha256[:16],
        }
        return out_bgr, tel

    def infer_video_sequence(
        self,
        model_id: str,
        frames_bgr_norm01: List[np.ndarray],
        *,
        runtime: str = "pytorch",
        device: str = "cpu",
        tile_size: Optional[int] = None,
        tile_overlap: Optional[int] = None,
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """Run temporal multi-frame VSR (BasicVSR++) cleanly on a scene-continuous BGR `[0, 1]` sequence."""
        t0 = time.perf_counter()
        spec = get_model_spec(model_id)
        if len(frames_bgr_norm01) < 2:
            raise ValueError(f"Temporal model '{model_id}' requires >= 2 same-scene frames.")
        entry = self.load_model(model_id, runtime=runtime, device=device)

        t_cnt = len(frames_bgr_norm01)
        h, w = frames_bgr_norm01[0].shape[:2]
        is_gray = frames_bgr_norm01[0].ndim == 2
        seq_rgb = np.stack(
            [
                np.stack([f] * 3, axis=-1)[:, :, ::-1] if f.ndim == 2 else f[:, :, :3][:, :, ::-1]
                for f in frames_bgr_norm01
            ],
            axis=0,
        ).astype(np.float32)

        tsize = spec.default_tile_size if tile_size is None else int(tile_size)
        toverlap = spec.default_tile_overlap if tile_overlap is None else int(tile_overlap)
        boxes = _generate_tile_boxes(h, w, tsize, toverlap)
        sc = max(1, int(spec.native_scale))

        def _run_seq_tile(sub_seq: np.ndarray) -> np.ndarray:
            padded, (oh, ow) = _pad_sequence_to_divisor(sub_seq, spec.spatial_divisor)
            # (1, T, 3, H, W)
            ntchw = np.ascontiguousarray(np.transpose(padded, (0, 3, 1, 2))[None, ...], dtype=np.float32)
            t_in = torch.from_numpy(ntchw)
            if entry.device == "cuda":
                t_in = t_in.cuda()
            with torch.inference_mode():
                t_out = entry.handle(t_in)
            out_np = t_out.detach().cpu().numpy()[0]  # (T, 3, H*s, W*s)
            out_thwc = np.transpose(out_np, (0, 2, 3, 1)).astype(np.float32)
            return np.clip(out_thwc[:, : oh * sc, : ow * sc, :], 0.0, 1.0)

        if len(boxes) == 1:
            out_seq_rgb = _run_seq_tile(seq_rgb)
        else:
            acc = np.zeros((t_cnt, h * sc, w * sc, 3), dtype=np.float32)
            w_acc = np.zeros((1, h * sc, w * sc, 1), dtype=np.float32)
            for y0, y1, x0, x1 in boxes:
                tile_out = _run_seq_tile(seq_rgb[:, y0:y1, x0:x1, :])
                mask = _tile_blend_mask(tile_out.shape[1], tile_out.shape[2])
                acc[:, y0 * sc : y1 * sc, x0 * sc : x1 * sc, :] += tile_out * mask[None, ...]
                w_acc[:, y0 * sc : y1 * sc, x0 * sc : x1 * sc, :] += mask[None, ...]
            out_seq_rgb = np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)

        out_list: List[np.ndarray] = []
        for i in range(t_cnt):
            bgr = np.ascontiguousarray(out_seq_rgb[i, :, :, ::-1], dtype=np.float32)
            if is_gray:
                bgr = bgr.mean(axis=2)
            out_list.append(bgr)

        entry.call_count += 1
        entry.last_used_at = time.time()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tel = {
            "model_id": model_id,
            "runtime_used": entry.runtime,
            "device_used": entry.device,
            "native_scale": sc,
            "sequence_frames": t_cnt,
            "tiles": len(boxes),
            "tile_size": tsize,
            "elapsed_ms": round(elapsed_ms, 2),
            "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
            "weights_sha256": entry.weights_sha256[:16],
        }
        return out_list, tel


_GLOBAL_MANAGER: Optional[M6InferenceManager] = None


def get_inference_manager() -> M6InferenceManager:
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is None:
        _GLOBAL_MANAGER = M6InferenceManager(max_loaded_models=2)
    return _GLOBAL_MANAGER
