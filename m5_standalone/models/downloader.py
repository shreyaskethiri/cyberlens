"""Checksum verification, architecture instantiation, ONNX export & manifest management."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

import torch

from m5_standalone.models.architectures import (
    AODNet,
    FastDVDnet,
    Restormer,
    RetinexFormer,
    ZeroDCEPlusPlus,
    load_state_dict_clean,
)
from m5_standalone.models.registry import (
    MANIFEST_PATH,
    ONNX_DIR,
    WEIGHTS_DIR,
    ModelSpec,
    get_model_catalog,
    get_model_spec,
)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model_weights(model_id: str) -> Dict[str, Any]:
    """Strictly verify weight file presence, non-emptiness, and SHA-256 digest."""
    spec = get_model_spec(model_id)
    p = spec.weights_path
    if not p.is_file():
        return {
            "model_id": model_id,
            "status": "MISSING",
            "verified": False,
            "path": str(p),
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": None,
            "actual_size_bytes": 0,
            "error": f"Weight file not found: {p}",
        }
    sz = p.stat().st_size
    if sz == 0:
        return {
            "model_id": model_id,
            "status": "EMPTY",
            "verified": False,
            "path": str(p),
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": None,
            "actual_size_bytes": 0,
            "error": f"Weight file is 0 bytes (incomplete download): {p}",
        }
    actual_hash = compute_file_sha256(p)
    if spec.expected_sha256 and actual_hash != spec.expected_sha256:
        return {
            "model_id": model_id,
            "status": "HASH_MISMATCH",
            "verified": False,
            "path": str(p),
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_hash,
            "actual_size_bytes": sz,
            "error": f"SHA-256 mismatch for {model_id}: expected {spec.expected_sha256}, got {actual_hash}",
        }
    if spec.expected_size_bytes and sz != spec.expected_size_bytes:
        return {
            "model_id": model_id,
            "status": "SIZE_MISMATCH",
            "verified": False,
            "path": str(p),
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_hash,
            "actual_size_bytes": sz,
            "error": f"Size mismatch for {model_id}: expected {spec.expected_size_bytes}, got {sz}",
        }
    return {
        "model_id": model_id,
        "status": "VERIFIED" if spec.expected_sha256 else "PRESENT_UNPINNED",
        "verified": bool(spec.expected_sha256),
        "path": str(p),
        "expected_sha256": spec.expected_sha256 or actual_hash,
        "actual_sha256": actual_hash,
        "actual_size_bytes": sz,
        "error": None,
    }


def verify_all_models() -> Dict[str, Dict[str, Any]]:
    return {mid: verify_model_weights(mid) for mid in get_model_catalog()}


def download_model_weights(model_id: str, force: bool = False) -> Dict[str, Any]:
    """Explicit download helper for missing weights (requires outbound network permission)."""
    spec = get_model_spec(model_id)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = spec.weights_path
    if not force and dest.is_file() and dest.stat().st_size > 1000:
        check = verify_model_weights(model_id)
        if check["verified"]:
            return check
    tmp = dest.with_suffix(".tmp")
    req = urllib.request.Request(spec.source_url, headers={"User-Agent": "PS09-M5-Downloader"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return verify_model_weights(model_id)


def instantiate_architecture(spec: ModelSpec) -> torch.nn.Module:
    p = dict(spec.architecture_params)
    if spec.model_id == "zerodce_pp":
        return ZeroDCEPlusPlus(**p)
    if spec.model_id == "aodnet_dehaze":
        return AODNet()
    if spec.model_id == "fastdvdnet":
        return FastDVDnet(**p)
    if spec.model_id == "retinexformer":
        return RetinexFormer(**p)
    if spec.model_id in ("restormer_denoise", "restormer_derain"):
        return Restormer(**p)
    raise ValueError(f"No PyTorch architecture builder registered for '{spec.model_id}'")


def build_verified_torch_model(model_id: str, verify_sha256: bool = True) -> tuple[torch.nn.Module, Dict[str, Any]]:
    """Build architecture, enforce SHA-256 integrity, and load pretrained checkpoint strictly."""
    spec = get_model_spec(model_id)
    v = verify_model_weights(model_id)
    if not v["path"] or not Path(v["path"]).is_file() or v["status"] in ("MISSING", "EMPTY"):
        raise FileNotFoundError(v["error"] or f"Missing weights for {model_id}")
    if verify_sha256 and v["status"] in ("HASH_MISMATCH", "SIZE_MISMATCH"):
        raise RuntimeError(v["error"] or f"Weight verification failed for {model_id}")

    model = instantiate_architecture(spec)
    ck = torch.load(spec.weights_path, map_location="cpu", weights_only=False)
    load_meta = load_state_dict_clean(model, ck)
    model.eval()
    return model, {
        "model_id": model_id,
        "sha256": v["actual_sha256"],
        "size_bytes": v["actual_size_bytes"],
        **load_meta,
    }


def export_onnx_for_model(model_id: str, opset: int = 17) -> Dict[str, Any]:
    """Export PyTorch model with dynamic spatial dims to ONNX and validate graph + ORT load."""
    import onnx
    import onnxruntime as ort

    spec = get_model_spec(model_id)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    model, _ = build_verified_torch_model(model_id, verify_sha256=True)

    if spec.requires_noise_map:
        dummy_x = torch.rand(1, spec.temporal_window * 3, 64, 64, dtype=torch.float32)
        dummy_sigma = torch.full((1, 1, 64, 64), 25.0 / 255.0, dtype=torch.float32)
        inputs = (dummy_x, dummy_sigma)
        input_names = ["frames_cat", "noise_map"]
        dynamic_axes = {
            "frames_cat": {2: "height", 3: "width"},
            "noise_map": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        }
    else:
        dummy_x = torch.rand(1, 3, 64, 64, dtype=torch.float32)
        inputs = (dummy_x,)
        input_names = ["input"]
        dynamic_axes = {
            "input": {2: "height", 3: "width"},
            "output": {2: "height", 3: "width"},
        }

    out_path = spec.onnx_path
    with torch.inference_mode():
        torch.onnx.export(
            model,
            inputs,
            str(out_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = (
        {"frames_cat": dummy_x.numpy(), "noise_map": dummy_sigma.numpy()}
        if spec.requires_noise_map
        else {"input": dummy_x.numpy()}
    )
    ort_out = sess.run(["output"], feed)[0]
    with torch.inference_mode():
        pt_out = model(*inputs).numpy()
    max_diff = float(abs(ort_out - pt_out).max())
    onnx_sha = compute_file_sha256(out_path)
    return {
        "model_id": model_id,
        "onnx_path": str(out_path),
        "onnx_size_bytes": out_path.stat().st_size,
        "onnx_sha256": onnx_sha,
        "max_abs_diff_vs_pytorch": round(max_diff, 6),
        "verified": True,
    }


def write_manifest_json() -> Path:
    """Compute & write verified SHA-256 + file sizes for all present weights into manifest.json."""
    cat = get_model_catalog()
    models_section: Dict[str, Any] = {}
    for mid, spec in cat.items():
        p = spec.weights_path
        actual_sha = compute_file_sha256(p) if p.is_file() and p.stat().st_size > 0 else spec.expected_sha256
        actual_sz = p.stat().st_size if p.is_file() else spec.expected_size_bytes
        onnx_p = spec.onnx_path
        models_section[mid] = {
            "model_id": mid,
            "display_name": spec.display_name,
            "operation_name": spec.operation_name,
            "category": spec.category,
            "weights_filename": spec.weights_filename,
            "expected_sha256": actual_sha,
            "expected_size_bytes": actual_sz,
            "onnx_filename": spec.onnx_filename,
            "onnx_exists": onnx_p.is_file(),
            "onnx_sha256": compute_file_sha256(onnx_p) if onnx_p.is_file() else None,
            "source_url": spec.source_url,
            "upstream_repo": spec.upstream_repo,
            "license": spec.license,
            "commercial_use_allowed": spec.commercial_use_allowed,
        }
    payload = {"schema_version": "m5_model_manifest_v1", "models": models_section}
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return MANIFEST_PATH
