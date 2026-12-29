"""Authoritative pretrained AI model catalog for standalone M5 (no fabricated models)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


MODELS_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = MODELS_DIR / "weights"
ONNX_DIR = MODELS_DIR / "onnx"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


@dataclass
class ModelSpec:
    model_id: str
    operation_name: str
    display_name: str
    category: str
    task_summary: str
    weights_filename: str
    onnx_filename: str
    source_url: str
    upstream_repo: str
    paper_or_reference: str
    license: str
    commercial_use_allowed: bool
    expected_sha256: str
    expected_size_bytes: int
    spatial_divisor: int
    temporal_window: int
    requires_noise_map: bool
    default_tile_size: int
    default_tile_overlap: int
    recommended_runtime: str
    supported_runtimes: List[str]
    limitations: str
    architecture_params: Dict[str, Any] = field(default_factory=dict)

    @property
    def weights_path(self) -> Path:
        return WEIGHTS_DIR / self.weights_filename

    @property
    def onnx_path(self) -> Path:
        return ONNX_DIR / self.onnx_filename

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["weights_path"] = str(self.weights_path)
        d["onnx_path"] = str(self.onnx_path)
        d["weights_exists"] = self.weights_path.is_file()
        d["onnx_exists"] = self.onnx_path.is_file()
        return d


BUILTIN_MODEL_SPECS: Dict[str, ModelSpec] = {
    "zerodce_pp": ModelSpec(
        model_id="zerodce_pp",
        operation_name="ai_lowlight_zerodce",
        display_name="Zero-DCE++ (Low-Light Curve Net)",
        category="ai_lowlight",
        task_summary="Fast zero-reference deep curve estimation for dark CCTV frames.",
        weights_filename="zerodce_pp_epoch99.pth",
        onnx_filename="zerodce_pp.onnx",
        source_url="https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth",
        upstream_repo="https://github.com/Li-Chongyi/Zero-DCE_extension",
        paper_or_reference="Li et al., IEEE TPAMI 2021 (arXiv:2103.00860)",
        license="CC BY-NC 4.0 (Research Only)",
        commercial_use_allowed=False,
        expected_sha256="ca8855b90df9a80fa4195a831f33d3476b1964f787eb70602797c773067f3b84",
        expected_size_bytes=52395,
        spatial_divisor=1,
        temporal_window=1,
        requires_noise_map=False,
        default_tile_size=0,  # Lightweight enough for full-frame unless explicit tile requested
        default_tile_overlap=32,
        recommended_runtime="openvino",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Non-commercial research license; amplifies preexisting sensor noise in deep shadow unless paired with denoising; LEAD tier only.",
        architecture_params={"scale_factor": 1},
    ),
    "retinexformer": ModelSpec(
        model_id="retinexformer",
        operation_name="ai_lowlight_retinexformer",
        display_name="Retinexformer (LOL-v2 Real Low-Light)",
        category="ai_lowlight",
        task_summary="Illumination-guided Transformer for severe low-light visibility recovery.",
        weights_filename="retinexformer_lol_v2_real.pth",
        onnx_filename="retinexformer_lol_v2_real.onnx",
        source_url="https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/LOL_v2_real.pth",
        upstream_repo="https://github.com/caiyuanhao1998/Retinexformer",
        paper_or_reference="Cai et al., ICCV 2023 (arXiv:2303.06705)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="539bd16c4da6179e45616329f249c4672951b1045193428e1d042c50d4b65a0b",
        expected_size_bytes=6478393,
        spatial_divisor=4,
        temporal_window=1,
        requires_noise_map=False,
        default_tile_size=384,
        default_tile_overlap=48,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Trained on LOL-v2 real low-light photography; heavy CPU compute (tiling strongly recommended above 720p); may hallucinate subtle shadow textures (LEAD tier).",
        architecture_params={"in_channels": 3, "out_channels": 3, "n_feat": 40, "stage": 1, "num_blocks": [1, 2, 2]},
    ),
    "fastdvdnet": ModelSpec(
        model_id="fastdvdnet",
        operation_name="ai_denoise_fastdvdnet",
        display_name="FastDVDnet (5-Frame Video Denoiser)",
        category="ai_denoise",
        task_summary="Two-stage multi-frame temporal video denoiser conditioned on estimated noise sigma.",
        weights_filename="fastdvdnet_model.pth",
        onnx_filename="fastdvdnet.onnx",
        source_url="https://raw.githubusercontent.com/m-tassano/fastdvdnet/master/model.pth",
        upstream_repo="https://github.com/m-tassano/fastdvdnet",
        paper_or_reference="Tassano et al., CVPR 2020 (arXiv:1907.01361)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17",
        expected_size_bytes=9971551,
        spatial_divisor=4,
        temporal_window=5,
        requires_noise_map=True,
        default_tile_size=512,
        default_tile_overlap=48,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Requires 5-frame temporal support; trained for AWGN sigma [5..55]/255; H.264/H.265 macroblock compression noise differs slightly (LEAD tier).",
        architecture_params={"num_input_frames": 5},
    ),
    "restormer_denoise": ModelSpec(
        model_id="restormer_denoise",
        operation_name="ai_denoise_restormer",
        display_name="Restormer (SIDD Real Noise Transformer)",
        category="ai_denoise",
        task_summary="High-resolution Transformer denoiser trained on real camera sensor noise.",
        weights_filename="restormer_real_denoising.pth",
        onnx_filename="restormer_real_denoising.onnx",
        source_url="https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth",
        upstream_repo="https://github.com/swz30/Restormer",
        paper_or_reference="Zamir et al., CVPR 2022 (arXiv:2111.09881)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387",
        expected_size_bytes=104611957,
        spatial_divisor=8,
        temporal_window=1,
        requires_noise_map=False,
        default_tile_size=256,
        default_tile_overlap=32,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Very high CPU memory/compute footprint (26M params); requires tiled inference for full frames and temporal smoothing if applied across frames (LEAD tier).",
        architecture_params={
            "inp_channels": 3,
            "out_channels": 3,
            "dim": 48,
            "num_blocks": [4, 6, 6, 8],
            "num_refinement_blocks": 4,
            "heads": [1, 2, 4, 8],
            "ffn_expansion_factor": 2.66,
            "bias": False,
            "LayerNorm_type": "BiasFree",
            "dual_pixel_task": False,
        },
    ),
    "restormer_derain": ModelSpec(
        model_id="restormer_derain",
        operation_name="ai_derain_restormer",
        display_name="Restormer (Rain-Streak Removal)",
        category="ai_weather",
        task_summary="Transformer weather/rain-streak removal trained on Rain13K.",
        weights_filename="restormer_deraining.pth",
        onnx_filename="restormer_deraining.onnx",
        source_url="https://github.com/swz30/Restormer/releases/download/v1.0/deraining.pth",
        upstream_repo="https://github.com/swz30/Restormer",
        paper_or_reference="Zamir et al., CVPR 2022 (arXiv:2111.09881)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="225ed9acf80b3527d7080e5182918f642a23a78ef8593ad700b7e924bd660681",
        expected_size_bytes=104700429,
        spatial_divisor=8,
        temporal_window=1,
        requires_noise_map=False,
        default_tile_size=256,
        default_tile_overlap=32,
        recommended_runtime="pytorch",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="High CPU compute footprint; may alter repeating diagonal textures resembling rain streaks — inspect against original frame (LEAD tier).",
        architecture_params={
            "inp_channels": 3,
            "out_channels": 3,
            "dim": 48,
            "num_blocks": [4, 6, 6, 8],
            "num_refinement_blocks": 4,
            "heads": [1, 2, 4, 8],
            "ffn_expansion_factor": 2.66,
            "bias": False,
            "LayerNorm_type": "WithBias",
            "dual_pixel_task": False,
        },
    ),
    "aodnet_dehaze": ModelSpec(
        model_id="aodnet_dehaze",
        operation_name="ai_dehaze_aodnet",
        display_name="AOD-Net (All-in-One Dehazing Net)",
        category="ai_dehaze",
        task_summary="Ultra-fast atmospheric scattering dehazing network (<10 KB weights).",
        weights_filename="aodnet_dehazer.pth",
        onnx_filename="aodnet_dehazer.onnx",
        source_url="https://raw.githubusercontent.com/MayankSingal/PyTorch-Image-Dehazing/master/snapshots/dehazer.pth",
        upstream_repo="https://github.com/MayankSingal/PyTorch-Image-Dehazing",
        paper_or_reference="Li et al., ICCV 2017 (AOD-Net)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="79409b63bf019d6c7ca6903883a8635d5723c25406f74903751bd7459462a53b",
        expected_size_bytes=8613,
        spatial_divisor=1,
        temporal_window=1,
        requires_noise_map=False,
        default_tile_size=0,
        default_tile_overlap=32,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Trained on synthetic indoor/outdoor atmospheric haze; can slightly darken hazy sky regions or compress shadows (LEAD tier).",
        architecture_params={},
    ),
}


def get_model_catalog() -> Dict[str, ModelSpec]:
    """Return catalog overlayed with manifest.json verified hashes when available."""
    specs: Dict[str, ModelSpec] = {
        k: ModelSpec(**{**asdict(v), "architecture_params": dict(v.architecture_params)})
        for k, v in BUILTIN_MODEL_SPECS.items()
    }
    if MANIFEST_PATH.is_file():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            for mid, rec in manifest.get("models", {}).items():
                if mid in specs:
                    if rec.get("expected_sha256"):
                        specs[mid].expected_sha256 = str(rec["expected_sha256"])
                    if rec.get("expected_size_bytes"):
                        specs[mid].expected_size_bytes = int(rec["expected_size_bytes"])
        except Exception:
            pass
    return specs


def get_model_spec(model_id: str) -> ModelSpec:
    cat = get_model_catalog()
    if model_id not in cat:
        raise KeyError(f"Unknown M5 AI model '{model_id}'. Available: {sorted(cat)}")
    return cat[model_id]


def list_model_specs() -> List[Dict[str, Any]]:
    return [spec.to_dict() for spec in get_model_catalog().values()]
