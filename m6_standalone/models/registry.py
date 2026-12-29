"""Authoritative pretrained AI model catalog for standalone M6 (no fabricated models)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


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
    native_scale: int
    spatial_divisor: int
    temporal_window: int
    is_generative: bool
    is_onnx_native: bool
    default_tile_size: int
    default_tile_overlap: int
    recommended_runtime: str
    supported_runtimes: List[str]
    limitations: str
    architecture_params: Dict[str, Any] = field(default_factory=dict)

    @property
    def weights_path(self) -> Path:
        return WEIGHTS_DIR / self.weights_filename if self.weights_filename else ONNX_DIR / self.onnx_filename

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
    "restormer_motion_deblur": ModelSpec(
        model_id="restormer_motion_deblur",
        operation_name="ai_deblur_restormer_motion",
        display_name="Restormer Motion Deblur",
        category="ai_deblurring",
        task_summary="Transformer-based single-frame motion deblurring trained on GoPro/HIDeBlur datasets.",
        weights_filename="restormer_motion_deblurring.pth",
        onnx_filename="restormer_motion_deblurring.onnx",
        source_url="https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
        upstream_repo="https://github.com/swz30/Restormer",
        paper_or_reference="Zamir et al., CVPR 2022 (Restormer)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",
        expected_size_bytes=104700429,
        native_scale=1,
        spatial_divisor=8,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=192,
        default_tile_overlap=24,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Trained primarily on synthetic/camera shake blur (GoPro); can synthesize sharp textures not guaranteed in raw CCTV; LEAD tier only; heavy on CPU HD unless tiled.",
        architecture_params={"dim": 48, "num_blocks": [4, 6, 6, 8], "heads": [1, 2, 4, 8]},
    ),
    "restormer_defocus_deblur": ModelSpec(
        model_id="restormer_defocus_deblur",
        operation_name="ai_deblur_restormer_defocus",
        display_name="Restormer Single-Image Defocus Deblur",
        category="ai_deblurring",
        task_summary="Transformer single-image out-of-focus bokeh / optical defocus deblurring.",
        weights_filename="restormer_defocus_deblurring.pth",
        onnx_filename="restormer_defocus_deblurring.onnx",
        source_url="https://github.com/swz30/Restormer/releases/download/v1.0/single_image_defocus_deblurring.pth",
        upstream_repo="https://github.com/swz30/Restormer",
        paper_or_reference="Zamir et al., CVPR 2022 (Restormer DPDD)",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e",
        expected_size_bytes=104700429,
        native_scale=1,
        spatial_divisor=8,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=192,
        default_tile_overlap=24,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Trained on DSLR dual-pixel defocus scenes (DPDD), not CCTV H.26x compressed bokeh; can introduce edge sharpening artifacts; LEAD tier only.",
        architecture_params={"dim": 48, "num_blocks": [4, 6, 6, 8], "heads": [1, 2, 4, 8]},
    ),
    "opencv_nafnet_motion_deblur": ModelSpec(
        model_id="opencv_nafnet_motion_deblur",
        operation_name="ai_deblur_opencv_nafnet",
        display_name="OpenCV NAFNet Motion Deblur (ONNX)",
        category="ai_deblurring",
        task_summary="Fast pure-ONNX Nonlinear Activation Free Network (GoPro motion deblurring) optimized for CPU.",
        weights_filename="",
        onnx_filename="opencv_nafnet_motion_deblur.onnx",
        source_url="https://huggingface.co/opencv/deblurring_nafnet/resolve/main/deblurring_nafnet_2025may.onnx",
        upstream_repo="https://huggingface.co/opencv/deblurring_nafnet",
        paper_or_reference="Chen et al., ECCV 2022 (NAFNet) / OpenCV Zoo 2025",
        license="MIT",
        commercial_use_allowed=True,
        expected_sha256="07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587",
        expected_size_bytes=91736251,
        native_scale=1,
        spatial_divisor=32,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=True,
        default_tile_size=384,
        default_tile_overlap=32,
        recommended_runtime="onnxruntime",
        supported_runtimes=["onnxruntime", "openvino"],
        limitations="Native ONNX graph (RGB [0,1]); TLC pooling kernel requires min 384x384 spatial extent (auto-padded on smaller ROIs); LEAD tier.",
        architecture_params={"color_order": "RGB", "scale_factor": 1, "min_dim": 384},
    ),
    "swinir_color_car_jpeg40": ModelSpec(
        model_id="swinir_color_car_jpeg40",
        operation_name="ai_car_swinir_jpeg40",
        display_name="SwinIR Color Compression Artifact Reduction (JPEG40)",
        category="ai_compression",
        task_summary="Windowed Transformer compression block/ringing suppression trained on color JPEG Q40.",
        weights_filename="swinir_color_car_jpeg40.pth",
        onnx_filename="swinir_color_car_jpeg40.onnx",
        source_url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg40.pth",
        upstream_repo="https://github.com/JingyunLiang/SwinIR",
        paper_or_reference="Liang et al., ICCVW 2021 (SwinIR)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        expected_sha256="265c18d8809aaca0cd97a6283bee0ed1883ab88395e456381264cac2bb7b5867",
        expected_size_bytes=102873665,
        native_scale=1,
        spatial_divisor=7,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=140,
        default_tile_overlap=21,
        recommended_runtime="pytorch",
        supported_runtimes=["pytorch"],
        limitations="DOMAIN MISMATCH WARNING: Trained on 8x8 DCT JPEG Q40 rather than variable-block H.264/H.265 video inter-prediction artifacts; can erase fine texture; PyTorch-only due to dynamic window-shift mask shapes; LEAD tier.",
        architecture_params={"upscale": 1, "img_size": 126, "window_size": 7, "img_range": 255.0, "depths": [6, 6, 6, 6, 6, 6], "embed_dim": 180, "upsampler": ""},
    ),
    "swinir_lightweight_x4": ModelSpec(
        model_id="swinir_lightweight_x4",
        operation_name="ai_sr_swinir_lightweight_x4",
        display_name="SwinIR-S Lightweight x4 (Fidelity SR)",
        category="ai_super_resolution",
        task_summary="Non-adversarial compact Swin Transformer SR trained with pixel loss (less hallucination than GANs).",
        weights_filename="swinir_lightweight_x4.pth",
        onnx_filename="swinir_lightweight_x4.onnx",
        source_url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth",
        upstream_repo="https://github.com/JingyunLiang/SwinIR",
        paper_or_reference="Liang et al., ICCVW 2021 (SwinIR-S)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        expected_sha256="09fad24e32ae62722e1a055efde9921328f4137981bab0a42a4a3a806306c58e",
        expected_size_bytes=17225941,
        native_scale=4,
        spatial_divisor=8,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=128,
        default_tile_overlap=16,
        recommended_runtime="pytorch",
        supported_runtimes=["pytorch"],
        limitations="Fidelity-trained on clean bicubic DIV2K x4 pairs; amplify compression blocks unless deblocked first; single-image SR cannot resolve subpixel information below Nyquist; PyTorch-only due to dynamic window-shift mask shapes; LEAD tier.",
        architecture_params={"upscale": 4, "img_size": 64, "window_size": 8, "img_range": 1.0, "depths": [6, 6, 6, 6], "embed_dim": 60, "upsampler": "pixelshuffledirect"},
    ),
    "realesrnet_x4plus": ModelSpec(
        model_id="realesrnet_x4plus",
        operation_name="ai_sr_realesrnet_x4plus",
        display_name="RealESRNet x4plus (Non-Adversarial RRDBNet)",
        category="ai_super_resolution",
        task_summary="Degradation-aware non-adversarial RRDBNet x4 SR baseline without GAN hallucination loss.",
        weights_filename="realesrnet_x4plus.pth",
        onnx_filename="realesrnet_x4plus.onnx",
        source_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        upstream_repo="https://github.com/xinntao/Real-ESRGAN",
        paper_or_reference="Wang et al., ICCVW 2021 (Real-ESRGAN)",
        license="BSD-3-Clause",
        commercial_use_allowed=True,
        expected_sha256="a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
        expected_size_bytes=67040989,
        native_scale=4,
        spatial_divisor=4,
        temporal_window=1,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=192,
        default_tile_overlap=16,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="Non-adversarial RRDBNet suppresses GAN hallucinations vs Real-ESRGAN, at cost of softer textures; single-image LEAD tier only.",
        architecture_params={"num_feat": 64, "num_block": 23, "num_grow_ch": 32, "scale": 4},
    ),
    "realesrgan_x4plus": ModelSpec(
        model_id="realesrgan_x4plus",
        operation_name="ai_sr_realesrgan_x4plus",
        display_name="Real-ESRGAN x4plus (Generative GAN SR)",
        category="ai_super_resolution",
        task_summary="Generative adversarial RRDBNet x4 SR producing perceptual crispness (high hallucination risk).",
        weights_filename="realesrgan_x4plus.pth",
        onnx_filename="realesrgan_x4plus.onnx",
        source_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        upstream_repo="https://github.com/xinntao/Real-ESRGAN",
        paper_or_reference="Wang et al., ICCVW 2021 (Real-ESRGAN)",
        license="BSD-3-Clause",
        commercial_use_allowed=True,
        expected_sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        expected_size_bytes=67040989,
        native_scale=4,
        spatial_divisor=4,
        temporal_window=1,
        is_generative=True,
        is_onnx_native=False,
        default_tile_size=192,
        default_tile_overlap=16,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="GENERATIVE ADVERSARIAL WARNING: Invents high-frequency textures, glyph strokes, and facial/plate contours that look sharp but may be fabricated! Strictly LEAD tier; never admissible as evidence.",
        architecture_params={"num_feat": 64, "num_block": 23, "num_grow_ch": 32, "scale": 4},
    ),
    "realesrgan_x2plus": ModelSpec(
        model_id="realesrgan_x2plus",
        operation_name="ai_sr_realesrgan_x2plus",
        display_name="Real-ESRGAN x2plus (Generative 2x SR)",
        category="ai_super_resolution",
        task_summary="Native 2x generative RRDBNet using pixel-unshuffle spatial packing (perceptual sharpening, LEAD).",
        weights_filename="realesrgan_x2plus.pth",
        onnx_filename="realesrgan_x2plus.onnx",
        source_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        upstream_repo="https://github.com/xinntao/Real-ESRGAN",
        paper_or_reference="Wang et al., ICCVW 2021 (Real-ESRGAN x2plus)",
        license="BSD-3-Clause",
        commercial_use_allowed=True,
        expected_sha256="49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        expected_size_bytes=67061725,
        native_scale=2,
        spatial_divisor=4,
        temporal_window=1,
        is_generative=True,
        is_onnx_native=False,
        default_tile_size=256,
        default_tile_overlap=16,
        recommended_runtime="onnxruntime",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="GENERATIVE ADVERSARIAL WARNING: Native 2x GAN synthesis can fabricate glyphs or smooth noise into fake texture; strictly LEAD tier.",
        architecture_params={"num_feat": 64, "num_block": 23, "num_grow_ch": 32, "scale": 2},
    ),
    "realesr_general_x4v3": ModelSpec(
        model_id="realesr_general_x4v3",
        operation_name="ai_sr_realesr_general_x4v3",
        display_name="Real-ESRGAN General x4 v3 (Compact Fast SR)",
        category="ai_super_resolution",
        task_summary="Compact 32-layer SRVGGNet x4 architecture optimized for fast CPU / ONNX / OpenVINO execution.",
        weights_filename="realesr_general_x4v3.pth",
        onnx_filename="realesr_general_x4v3.onnx",
        source_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        upstream_repo="https://github.com/xinntao/Real-ESRGAN",
        paper_or_reference="Real-ESRGAN General v3 (SRVGGNetCompact)",
        license="BSD-3-Clause",
        commercial_use_allowed=True,
        expected_sha256="8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        expected_size_bytes=4885111,
        native_scale=4,
        spatial_divisor=4,
        temporal_window=1,
        is_generative=True,
        is_onnx_native=False,
        default_tile_size=256,
        default_tile_overlap=16,
        recommended_runtime="openvino",
        supported_runtimes=["pytorch", "onnxruntime", "openvino"],
        limitations="GENERATIVE WARNING: Fast compact VGG-style GAN sharpener; hallucination risk on blurred tiny characters; strictly LEAD tier.",
        architecture_params={"num_feat": 64, "num_conv": 32, "upscale": 4, "act_type": "prelu"},
    ),
    "basicvsr_plusplus": ModelSpec(
        model_id="basicvsr_plusplus",
        operation_name="ai_vsr_basicvsr_plusplus",
        display_name="BasicVSR++ (Temporal Bidirectional Video SR)",
        category="ai_video_sr",
        task_summary="Second-order grid propagation & deformable multi-frame video SR running natively on PyTorch CPU.",
        weights_filename="basicvsr_plusplus_vimeo90k_bi.pth",
        onnx_filename="basicvsr_plusplus_vimeo90k_bi.onnx",
        source_url="https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bi_20210305-4ef437e2.pth",
        upstream_repo="https://github.com/open-mmlab/mmagic",
        paper_or_reference="Chan et al., CVPR 2022 (BasicVSR++)",
        license="Apache-2.0",
        commercial_use_allowed=True,
        expected_sha256="4ef437e27e7ed468853d9bad2e7a02e50fd4582c986a5cb4231054b0021b2e81",
        expected_size_bytes=29349274,
        native_scale=4,
        spatial_divisor=4,
        temporal_window=5,
        is_generative=False,
        is_onnx_native=False,
        default_tile_size=160,
        default_tile_overlap=16,
        recommended_runtime="pytorch",
        supported_runtimes=["pytorch"],
        limitations="CPU COMPATIBILITY NOTE: Pure-PyTorch grid_sample ModulatedDeformConv2d runs without CUDA/mmcv but is compute-heavy on full HD frames; recommended for ROI / preview clips / short windows (split strictly at scene cuts); LEAD tier.",
        architecture_params={"mid_channels": 64, "num_blocks": 7, "max_residue_magnitude": 10},
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    if model_id not in BUILTIN_MODEL_SPECS:
        raise KeyError(f"Unknown M6 model '{model_id}'")
    return BUILTIN_MODEL_SPECS[model_id]


def list_model_specs() -> List[ModelSpec]:
    return list(BUILTIN_MODEL_SPECS.values())


def get_model_catalog() -> List[Dict[str, Any]]:
    return [spec.to_dict() for spec in BUILTIN_MODEL_SPECS.values()]
