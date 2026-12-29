"""Real AI inference engine, model integrity SHA-256, LRU cache, tiling & multi-runtime tests."""

from __future__ import annotations

import numpy as np
import pytest

from m5_standalone.core.types import FrameFormatInfo, OperationalTier
from m5_standalone.inference.manager import InferenceEngineManager, get_inference_manager
from m5_standalone.models.downloader import verify_all_models, verify_model_weights
from m5_standalone.operations.registry import OPERATION_REGISTRY


def test_all_six_pretrained_checkpoints_verify_sha256():
    ver = verify_all_models()
    expected_ids = {"zerodce_pp", "retinexformer", "fastdvdnet", "restormer_denoise", "restormer_derain", "aodnet_dehaze"}
    assert set(ver.keys()) == expected_ids
    for mid, v in ver.items():
        assert v["verified"] is True, f"{mid} verification failed: {v}"
        assert v["status"] == "VERIFIED"


def test_tampered_checksum_raises_explicit_error(monkeypatch):
    from m5_standalone.models import registry as reg
    orig_fn = reg.get_model_spec

    def _tampered_spec(mid: str):
        spec = orig_fn(mid)
        if mid == "zerodce_pp":
            spec.expected_sha256 = "0" * 64
        return spec

    monkeypatch.setattr("m5_standalone.models.downloader.get_model_spec", _tampered_spec)
    res = verify_model_weights("zerodce_pp")
    assert res["verified"] is False
    assert res["status"] == "HASH_MISMATCH"

    mgr = InferenceEngineManager()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        mgr.load_model("zerodce_pp", runtime="pytorch", device="cpu")


def test_unsupported_cuda_device_raises_explicitly():
    mgr = InferenceEngineManager()
    with pytest.raises(RuntimeError, match="is_available"):
        mgr.load_model("zerodce_pp", runtime="pytorch", device="cuda")


def test_lru_cache_eviction_and_explicit_unload():
    mgr = InferenceEngineManager(max_loaded_models=2)
    img = np.full((32, 32, 3), 0.25, dtype=np.float32)

    mgr.infer_image("zerodce_pp", img, runtime="onnxruntime", device="cpu", tile_size=0)
    mgr.infer_image("aodnet_dehaze", img, runtime="onnxruntime", device="cpu", tile_size=0)
    assert len(mgr.list_loaded()) == 2

    mgr.infer_image("fastdvdnet", img, window_rgb_float01=[img] * 5, runtime="onnxruntime", device="cpu", tile_size=0)
    loaded_ids = [e["model_id"] for e in mgr.list_loaded()]
    assert len(loaded_ids) == 2
    assert "zerodce_pp" not in loaded_ids  # LRU evicted!

    removed = mgr.unload_all()
    assert removed == 2
    assert mgr.list_loaded() == []


def test_tiled_inference_and_odd_dimensions_produce_seamless_output():
    mgr = get_inference_manager()
    # Irregular non-multiple-of-8 size exceeding tile_size to verify Hanning blending + reflect padding
    rng = np.random.default_rng(5)
    img = rng.uniform(0.02, 0.2, (95, 113, 3)).astype(np.float32)

    out, tel = mgr.infer_image("zerodce_pp", img, runtime="openvino", device="cpu", tile_size=64, tile_overlap=16)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert tel["tiled"] is True
    assert tel["tile_count"] >= 4
    assert tel["runtime"] == "openvino"
    # Zero-DCE++ lifts dark low-light image brightness significantly
    assert float(out.mean()) > float(img.mean()) + 0.1


@pytest.mark.parametrize("runtime", ["pytorch", "onnxruntime", "openvino"])
def test_zerodce_fastdvdnet_aodnet_across_all_three_cpu_runtimes(runtime: str):
    mgr = get_inference_manager()
    img = np.full((64, 64, 3), 0.12, dtype=np.float32)
    out_z, tel_z = mgr.infer_image("zerodce_pp", img, runtime=runtime, device="cpu", tile_size=0)
    assert out_z.shape == img.shape and tel_z["runtime"] == runtime and float(out_z.mean()) > 0.25

    out_a, tel_a = mgr.infer_image("aodnet_dehaze", img, runtime=runtime, device="cpu", tile_size=0)
    assert out_a.shape == img.shape and tel_a["runtime"] == runtime

    noisy_win = [np.clip(img + np.random.default_rng(i).normal(0, 0.08, img.shape), 0, 1).astype(np.float32) for i in range(5)]
    out_f, tel_f = mgr.infer_image("fastdvdnet", noisy_win[2], window_rgb_float01=noisy_win, runtime=runtime, device="cpu", tile_size=0)
    assert out_f.shape == img.shape and out_f.std() < noisy_win[2].std()
    mgr.unload_all()


def test_retinexformer_and_restormer_real_denoise_and_derain_inference():
    fmt = FrameFormatInfo(bit_depth=8, color_space="BGR")
    dark_bgr = np.full((64, 64, 3), 18, dtype=np.uint8)
    op_rf = OPERATION_REGISTRY.get("ai_lowlight_retinexformer")
    assert op_rf.default_tier == OperationalTier.LEAD
    out_rf, _, _, tel_rf = op_rf.apply(dark_bgr, {"runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, fmt=fmt)
    assert float(out_rf.mean()) > float(dark_bgr.mean()) + 15.0

    # Noisy input for Restormer Real Denoise (ORT CPU)
    rng = np.random.default_rng(88)
    noisy_bgr = np.clip(100 + rng.normal(0, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
    op_rn = OPERATION_REGISTRY.get("ai_denoise_restormer")
    out_rn, _, _, _ = op_rn.apply(noisy_bgr, {"runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, fmt=fmt)
    assert out_rn.std() < noisy_bgr.std()

    # Rain streak synthetic overlay for Restormer Deraining
    rain_bgr = np.full((64, 64, 3), 90, dtype=np.uint8)
    for x in range(4, 60, 12):
        rain_bgr[10:35, x : x + 2, :] = 235
    op_rd = OPERATION_REGISTRY.get("ai_derain_restormer")
    out_rd, _, _, _ = op_rd.apply(rain_bgr, {"runtime": "onnxruntime", "device": "cpu", "tile_size": 0}, fmt=fmt)
    assert out_rd.shape == rain_bgr.shape
    get_inference_manager().unload_all()
