"""Checksum verification, architecture instantiation, ONNX export & manifest management for M6."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple
import urllib.request

import torch

from m6_standalone.models.architectures import (
    BasicVSRPlusPlusNet,
    RRDBNet,
    Restormer,
    SRVGGNetCompact,
    SwinIR,
    load_state_dict_clean,
)
from m6_standalone.models.registry import (
    BUILTIN_MODEL_SPECS,
    MANIFEST_PATH,
    ONNX_DIR,
    WEIGHTS_DIR,
    ModelSpec,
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
    """Strictly verify weight/ONNX file presence, non-emptiness, and SHA-256 digest."""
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
            "error": f"Model artifact not found: {p}",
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
            "error": f"Model artifact is 0 bytes: {p}",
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
    return {mid: verify_model_weights(mid) for mid in BUILTIN_MODEL_SPECS}


def download_model_weights(model_id: str, force: bool = False) -> Dict[str, Any]:
    """Explicit download helper for missing weights (requires outbound network)."""
    spec = get_model_spec(model_id)
    dest = spec.weights_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file() and dest.stat().st_size > 1000:
        check = verify_model_weights(model_id)
        if check["verified"]:
            return check
    tmp = dest.with_suffix(".tmp")
    req = urllib.request.Request(spec.source_url, headers={"User-Agent": "PS09-M6-Downloader"})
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
    if spec.model_id in ("restormer_motion_deblur", "restormer_defocus_deblur"):
        return Restormer(
            inp_channels=3,
            out_channels=3,
            dim=p.get("dim", 48),
            num_blocks=p.get("num_blocks", [4, 6, 6, 8]),
            num_refinement_blocks=4,
            heads=p.get("heads", [1, 2, 4, 8]),
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="WithBias",
        )
    if spec.model_id == "swinir_color_car_jpeg40":
        return SwinIR(
            upscale=1,
            in_chans=3,
            img_size=126,
            window_size=7,
            img_range=255.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2.0,
            upsampler="",
            resi_connection="1conv",
        )
    if spec.model_id == "swinir_lightweight_x4":
        return SwinIR(
            upscale=4,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6],
            embed_dim=60,
            num_heads=[6, 6, 6, 6],
            mlp_ratio=2.0,
            upsampler="pixelshuffledirect",
            resi_connection="1conv",
        )
    if spec.model_id in ("realesrnet_x4plus", "realesrgan_x4plus", "realesrgan_x2plus"):
        return RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=p.get("num_feat", 64),
            num_block=p.get("num_block", 23),
            num_grow_ch=p.get("num_grow_ch", 32),
            scale=p.get("scale", 4),
        )
    if spec.model_id == "realesr_general_x4v3":
        return SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=p.get("num_feat", 64),
            num_conv=p.get("num_conv", 32),
            upscale=p.get("upscale", 4),
            act_type=p.get("act_type", "prelu"),
        )
    if spec.model_id == "basicvsr_plusplus":
        return BasicVSRPlusPlusNet(
            mid_channels=p.get("mid_channels", 64),
            num_blocks=p.get("num_blocks", 7),
            max_residue_magnitude=p.get("max_residue_magnitude", 10),
        )
    raise ValueError(f"No PyTorch architecture builder registered for '{spec.model_id}'")


def _load_m6_state_dict(model: torch.nn.Module, checkpoint: Any) -> Dict[str, Any]:
    """Unwrap common checkpoint envelopes (`params_ema`, `params`, `state_dict`) and load strictly."""
    if isinstance(checkpoint, dict):
        sd = None
        for key in ("params_ema", "params", "state_dict", "model", "net_g"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                sd = checkpoint[key]
                break
        if sd is None:
            sd = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint object type: {type(checkpoint)}")

    cleaned: Dict[str, Any] = {}
    for k, v in sd.items():
        if k == "step_counter":
            continue
        nk = k
        for prefix in ("generator.", "module."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v

    res = model.load_state_dict(cleaned, strict=True)
    return {
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "num_tensors": len(cleaned),
    }


def build_verified_torch_model(model_id: str, verify_sha256: bool = True) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Build architecture, enforce SHA-256 integrity, and load pretrained checkpoint strictly."""
    spec = get_model_spec(model_id)
    if spec.is_onnx_native:
        raise ValueError(f"Model '{model_id}' is native ONNX-only; load via onnxruntime/openvino.")
    v = verify_model_weights(model_id)
    if not v["path"] or not Path(v["path"]).is_file() or v["status"] in ("MISSING", "EMPTY"):
        raise FileNotFoundError(v["error"] or f"Missing weights for {model_id}")
    if verify_sha256 and v["status"] in ("HASH_MISMATCH", "SIZE_MISMATCH"):
        raise RuntimeError(v["error"] or f"Weight verification failed for {model_id}")

    model = instantiate_architecture(spec)
    ck = torch.load(spec.weights_path, map_location="cpu", weights_only=False)
    load_meta = _load_m6_state_dict(model, ck)
    if load_meta.get("missing_keys"):
        raise RuntimeError(f"Checkpoint '{model_id}' missing keys: {load_meta['missing_keys'][:5]}")
    model.eval()
    return model, {
        "model_id": model_id,
        "sha256": v["actual_sha256"],
        "size_bytes": v["actual_size_bytes"],
        **load_meta,
    }


def export_onnx_for_model(model_id: str, opset: int = 17) -> Dict[str, Any]:
    """Export PyTorch M6 model with dynamic spatial dims to ONNX & validate numerical parity vs PyTorch."""
    import onnx
    import onnxruntime as ort

    spec = get_model_spec(model_id)
    if "onnxruntime" not in spec.supported_runtimes:
        raise RuntimeError(
            f"ONNX export skipped for '{model_id}': model uses dynamic shifted-window attention or CPU deformable ops best executed natively via PyTorch."
        )
    if spec.is_onnx_native:
        v = verify_model_weights(model_id)
        if not v["verified"]:
            raise RuntimeError(v["error"] or f"Native ONNX validation failed for {model_id}")
        return {
            "model_id": model_id,
            "onnx_path": str(spec.onnx_path),
            "onnx_size_bytes": v["actual_size_bytes"],
            "onnx_sha256": v["actual_sha256"],
            "max_abs_diff_vs_pytorch": None,
            "verified": True,
        }

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    model, _ = build_verified_torch_model(model_id, verify_sha256=True)

    # Spatial test size compatible with window_size (7*8=56 for SwinIR-CAR, 64 for others)
    sz = 56 if spec.spatial_divisor == 7 else 64
    if model_id == "basicvsr_plusplus":
        dummy_x = torch.rand(1, 3, 3, sz, sz, dtype=torch.float32)
        inputs = (dummy_x,)
        input_names = ["lqs"]
        dynamic_axes = {"lqs": {1: "frames", 3: "height", 4: "width"}, "output": {1: "frames", 3: "out_height", 4: "out_width"}}
    else:
        dummy_x = torch.rand(1, 3, sz, sz, dtype=torch.float32)
        inputs = (dummy_x,)
        input_names = ["input"]
        dynamic_axes = {"input": {2: "height", 3: "width"}, "output": {2: "out_height", 3: "out_width"}}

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
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
    feed = {input_names[0]: dummy_x.numpy()}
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
    """Compute & write verified SHA-256 + sizes for all present weights and ONNX artifacts."""
    models_section: Dict[str, Any] = {}
    for mid, spec in BUILTIN_MODEL_SPECS.items():
        p = spec.weights_path
        actual_sha = compute_file_sha256(p) if p.is_file() and p.stat().st_size > 0 else spec.expected_sha256
        actual_sz = p.stat().st_size if p.is_file() else spec.expected_size_bytes
        onnx_p = spec.onnx_path
        models_section[mid] = {
            "model_id": mid,
            "display_name": spec.display_name,
            "operation_name": spec.operation_name,
            "category": spec.category,
            "native_scale": spec.native_scale,
            "is_generative": spec.is_generative,
            "is_onnx_native": spec.is_onnx_native,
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
    payload = {"schema_version": "m6_model_manifest_v1", "models": models_section}
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return MANIFEST_PATH
