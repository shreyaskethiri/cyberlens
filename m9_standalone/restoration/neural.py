"""Genuine Neural & Generative Face-Prior Restoration (M6 Task-Matched + GFPGANv1.4 + CodeFormer)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from m9_standalone.consistency.analyzer import evaluate_forward_degradation_consistency
from m9_standalone.core.types import (
    FaceOutputClass,
    LEAD_WARNING_BANNER,
    RestorationAlternativeRecord,
)
from m9_standalone.inference.manager import get_inference_manager
from m9_standalone.metrics.evaluator import compute_artifact_flags, compute_face_comparison_metrics
from m9_standalone.models.registry import M9_MODEL_REGISTRY


@dataclass(frozen=True)
class GeneralNeuralTaskSpec:
    op_id: str
    display_name: str
    trained_degradation: str
    native_scale: float
    notes: str


GENERAL_NEURAL_TASK_SPECS: Dict[str, GeneralNeuralTaskSpec] = {
    "ai_deblur_restormer_motion": GeneralNeuralTaskSpec(
        op_id="ai_deblur_restormer_motion",
        display_name="Restormer Motion Deblur (M6 General Neural)",
        trained_degradation="motion_blur",
        native_scale=1.0,
        notes="Trained strictly on GoPro motion blur; refuses unrelated defocus/SR swaps.",
    ),
    "ai_deblur_opencv_nafnet": GeneralNeuralTaskSpec(
        op_id="ai_deblur_opencv_nafnet",
        display_name="NAFNet Motion Deblur (ONNX M6 General Neural)",
        trained_degradation="motion_blur",
        native_scale=1.0,
        notes="Fast ONNX motion-deblurring model; refuses unrelated defocus/SR swaps.",
    ),
    "ai_deblur_restormer_defocus": GeneralNeuralTaskSpec(
        op_id="ai_deblur_restormer_defocus",
        display_name="Restormer Defocus Deblur (M6 General Neural)",
        trained_degradation="defocus",
        native_scale=1.0,
        notes="Trained strictly on optical defocus blur; refuses motion/compression swaps.",
    ),
    "ai_car_swinir_jpeg40": GeneralNeuralTaskSpec(
        op_id="ai_car_swinir_jpeg40",
        display_name="SwinIR Compression Deblock (M6 General Neural)",
        trained_degradation="compression",
        native_scale=1.0,
        notes="Trained strictly on JPEG/codec compression artifacts.",
    ),
    "ai_sr_realesrgan_x2plus": GeneralNeuralTaskSpec(
        op_id="ai_sr_realesrgan_x2plus",
        display_name="RealESRGAN x2+ General SR (M6 Neural SR)",
        trained_degradation="low_resolution",
        native_scale=2.0,
        notes="General 2x image super-resolution prior (generative SR lead tier).",
    ),
    "ai_sr_realesrnet_x4plus": GeneralNeuralTaskSpec(
        op_id="ai_sr_realesrnet_x4plus",
        display_name="RealESRNet x4+ PSNR SR (M6 Neural SR)",
        trained_degradation="low_resolution",
        native_scale=4.0,
        notes="PSNR-oriented general 4x SR model without adversarial GAN hallucination.",
    ),
}


def enforce_monochrome_if_ir(img_bgr: np.ndarray, *, is_ir_monochrome: bool) -> np.ndarray:
    """Prevent false chroma invention on IR / monochrome CCTV sources."""
    if not is_ir_monochrome:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def apply_lead_watermark(img_bgr: np.ndarray, banner_text: str = "LEAD — AI-INFERRED FACE") -> np.ndarray:
    """Apply clear non-removable LEAD watermark banner onto viewing/export derivatives."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(22, int(round(h * 0.08)))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (17, 19, 21), -1)
    cv2.rectangle(overlay, (0, h - bar_h), (w, h - bar_h + 2), (106, 163, 197), -1)
    out = cv2.addWeighted(overlay, 0.82, out, 0.18, 0.0)
    font_scale = max(0.32, min(0.55, w / 680.0))
    thickness = 1 if w < 380 else 2
    cv2.putText(
        out,
        banner_text,
        (8, h - max(6, bar_h // 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (140, 200, 232),
        thickness,
        cv2.LINE_AA,
    )
    return out


def _bgr_to_norm_tensor(img_bgr: np.ndarray):
    import torch

    h, w = img_bgr.shape[:2]
    work = img_bgr if (h == 512 and w == 512) else cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor, work


def _norm_tensor_to_bgr(tensor) -> np.ndarray:
    arr = tensor.squeeze(0).detach().cpu().float().clamp(-1.0, 1.0).numpy()
    arr = ((arr + 1.0) * 0.5 * 255.0).round().clip(0, 255).astype(np.uint8)
    rgb = arr.transpose(1, 2, 0)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def run_general_neural_restoration(
    crop_bgr: np.ndarray,
    op_id: str,
    *,
    raw_crop_for_residual: Optional[np.ndarray] = None,
    geometry: Optional[Any] = None,
    validity_mask: Optional[np.ndarray] = None,
    expected_task: Optional[str] = None,
    is_ir_monochrome: bool = False,
    watermark: bool = True,
) -> Tuple[np.ndarray, RestorationAlternativeRecord]:
    """Run task-matched M6 general neural restoration without mislabeling unrelated models."""
    if op_id not in GENERAL_NEURAL_TASK_SPECS:
        raise ValueError(f"Unsupported M9 general neural op '{op_id}'. Supported: {sorted(GENERAL_NEURAL_TASK_SPECS)}")
    spec = GENERAL_NEURAL_TASK_SPECS[op_id]
    if expected_task and expected_task not in ("auto", "all", spec.trained_degradation):
        raise ValueError(
            f"General neural task mismatch: model '{op_id}' is trained for '{spec.trained_degradation}', "
            f"refusing misuse for '{expected_task}'."
        )

    from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
    from m6_standalone.integration.adapter import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

    t0 = time.perf_counter()
    adapter = M6StandaloneAdapter()
    recipe = M6PipelineRecipe(
        recipe_id=f"m9-general-{op_id}",
        name=spec.display_name,
        scale_factor=spec.native_scale,
        allow_lead_operations=True,
        watermark_lead_outputs=False,
        enforce_consistency_gate=False,
        steps=[M6OperationStepSpec(step_id="step-general-1", operation=op_id, enabled=True, params={})],
    )
    res = adapter.restore_frame(
        M6FrameInput(frame=crop_bgr),
        M6ExecutionConfig(recipe=recipe, apply_consistency_gate=False),
    )
    if res.output_frame is None:
        raise RuntimeError(f"M6 adapter returned no frame for {op_id}: {res.warnings}")

    raw_out = res.output_frame
    if raw_out.shape[:2] != crop_bgr.shape[:2]:
        raw_out = cv2.resize(raw_out, (crop_bgr.shape[1], crop_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    raw_out = enforce_monochrome_if_ir(raw_out, is_ir_monochrome=is_ir_monochrome)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    m_sha = None
    if res.step_provenance and isinstance(res.step_provenance[0], dict):
        m_sha = res.step_provenance[0].get("model_weights_sha256")
    src_ref = raw_crop_for_residual if raw_crop_for_residual is not None else crop_bgr
    fwd = evaluate_forward_degradation_consistency(
        raw_out,
        src_ref,
        geometry=geometry,
        validity_mask=validity_mask,
    )
    warnings = ["GENERAL_NEURAL_DERIVATIVE: Task-matched M6 neural restoration; inspect against raw crop."]
    if is_ir_monochrome:
        warnings.append("MONOCHROME_IR_LOCK_ACTIVE")

    rec = RestorationAlternativeRecord(
        variant_id=op_id,
        display_name=spec.display_name,
        operation_or_model=op_id,
        model_sha256=m_sha,
        parameters={"trained_degradation": spec.trained_degradation, "native_scale": spec.native_scale},
        output_wh=(int(raw_out.shape[1]), int(raw_out.shape[0])),
        output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
        effective_tier="lead",
        watermarked=watermark,
        artifact_metrics=compute_artifact_flags(raw_out, crop_bgr),
        comparison_vs_original=compute_face_comparison_metrics(raw_out, crop_bgr),
        forward_degradation_residual=fwd,
        warnings=warnings,
        elapsed_ms=round(elapsed_ms, 2),
    )
    return raw_out, rec


def run_gfpgan_restoration(
    aligned_bgr: np.ndarray,
    *,
    raw_crop_for_residual: Optional[np.ndarray] = None,
    geometry: Optional[Any] = None,
    validity_mask: Optional[np.ndarray] = None,
    blend: float = 0.80,
    watermark: bool = True,
    is_ir_monochrome: bool = False,
) -> Tuple[np.ndarray, RestorationAlternativeRecord]:
    """Run genuine GFPGANv1.4 aligned face prior on CPU with blend control & strict LEAD separation."""
    import torch

    blend = max(0.0, min(1.0, float(blend)))
    t0 = time.perf_counter()
    net, used_rt = get_inference_manager().load_model("gfpgan_v1_4", runtime="pytorch_cpu")
    tensor_in, work_512 = _bgr_to_norm_tensor(aligned_bgr)

    with torch.no_grad():
        pred_t, _ = net(tensor_in, return_rgb=False, randomize_noise=False)

    raw_pred = _norm_tensor_to_bgr(pred_t)
    blended = cv2.addWeighted(raw_pred, blend, work_512, 1.0 - blend, 0.0)
    if aligned_bgr.shape[:2] != (512, 512):
        blended = cv2.resize(blended, (aligned_bgr.shape[1], aligned_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    blended = enforce_monochrome_if_ir(blended, is_ir_monochrome=is_ir_monochrome)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    src_ref = raw_crop_for_residual if raw_crop_for_residual is not None else aligned_bgr
    fwd = evaluate_forward_degradation_consistency(
        blended,
        src_ref,
        geometry=geometry,
        validity_mask=validity_mask,
    )
    warnings = [LEAD_WARNING_BANNER]
    if is_ir_monochrome:
        warnings.append("MONOCHROME_IR_LOCK_ACTIVE")

    rec = RestorationAlternativeRecord(
        variant_id="gfpgan_v1_4",
        display_name=f"GFPGAN v1.4 (Blend {blend:.2f})",
        operation_or_model="gfpgan_v1_4",
        model_sha256=M9_MODEL_REGISTRY["gfpgan_v1_4"].expected_sha256,
        parameters={"blend": round(blend, 3), "runtime": used_rt, "enhance_background": False},
        output_wh=(int(blended.shape[1]), int(blended.shape[0])),
        output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
        effective_tier="lead",
        watermarked=watermark,
        artifact_metrics=compute_artifact_flags(blended, aligned_bgr),
        comparison_vs_original=compute_face_comparison_metrics(blended, aligned_bgr),
        forward_degradation_residual=fwd,
        warnings=warnings,
        elapsed_ms=round(elapsed_ms, 2),
    )
    return blended, rec


def run_codeformer_restoration(
    aligned_bgr: np.ndarray,
    *,
    raw_crop_for_residual: Optional[np.ndarray] = None,
    geometry: Optional[Any] = None,
    validity_mask: Optional[np.ndarray] = None,
    fidelity_weights: Iterable[float] = (0.5, 0.75, 1.0),
    watermark: bool = True,
    is_ir_monochrome: bool = False,
    adain: bool = True,
) -> Dict[float, Tuple[np.ndarray, RestorationAlternativeRecord]]:
    """Run genuine CodeFormer across multiple fidelity weights w in [0.0..1.0], sharing encoder work."""
    import torch
    from m9_standalone.models._upstream_ref.codeformer.codeformer_arch import adaptive_instance_normalization

    weights = sorted({round(max(0.0, min(1.0, float(w))), 2) for w in fidelity_weights})
    if not weights:
        weights = [0.75]

    t_start = time.perf_counter()
    net, used_rt = get_inference_manager().load_model("codeformer_v0_1", runtime="pytorch_cpu")
    tensor_in, _ = _bgr_to_norm_tensor(aligned_bgr)
    src_ref = raw_crop_for_residual if raw_crop_for_residual is not None else aligned_bgr
    sha = M9_MODEL_REGISTRY["codeformer_v0_1"].expected_sha256

    with torch.no_grad():
        enc_feat_dict: Dict[str, torch.Tensor] = {}
        out_list = [net.fuse_encoder_block[f_size] for f_size in net.connect_list]
        x = tensor_in
        for idx, block in enumerate(net.encoder.blocks):
            x = block(x)
            if idx in out_list:
                enc_feat_dict[str(x.shape[-1])] = x.clone()
        lq_feat = x

        pos_emb = net.position_emb.unsqueeze(1).repeat(1, lq_feat.shape[0], 1)
        query_emb = net.feat_emb(lq_feat.flatten(2).permute(2, 0, 1))
        for layer in net.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb)
        logits = net.idx_pred_layer(query_emb).permute(1, 0, 2)
        soft_one_hot = torch.nn.functional.softmax(logits, dim=2)
        _, top_idx = torch.topk(soft_one_hot, 1, dim=2)
        quant_feat = net.quantize.get_codebook_feat(top_idx, shape=[lq_feat.shape[0], 16, 16, 256]).detach()
        if adain:
            quant_feat = adaptive_instance_normalization(quant_feat, lq_feat)

        shared_ms = (time.perf_counter() - t_start) * 1000.0
        fuse_list = [net.fuse_generator_block[f_size] for f_size in net.connect_list]

        outputs: Dict[float, Tuple[np.ndarray, RestorationAlternativeRecord]] = {}
        for idx_w, w in enumerate(weights):
            t_dec0 = time.perf_counter()
            dec = quant_feat
            for idx_b, block in enumerate(net.generator.blocks):
                dec = block(dec)
                if idx_b in fuse_list and w > 0.0:
                    f_size = str(dec.shape[-1])
                    dec = net.fuse_convs_dict[f_size](enc_feat_dict[f_size].detach(), dec, float(w))
            out_bgr = _norm_tensor_to_bgr(dec)
            if aligned_bgr.shape[:2] != (512, 512):
                out_bgr = cv2.resize(out_bgr, (aligned_bgr.shape[1], aligned_bgr.shape[0]), interpolation=cv2.INTER_AREA)
            out_bgr = enforce_monochrome_if_ir(out_bgr, is_ir_monochrome=is_ir_monochrome)
            dec_ms = (time.perf_counter() - t_dec0) * 1000.0 + (shared_ms if idx_w == 0 else 0.0)

            fwd = evaluate_forward_degradation_consistency(
                out_bgr,
                src_ref,
                geometry=geometry,
                validity_mask=validity_mask,
            )
            warnings = [LEAD_WARNING_BANNER]
            if w <= 0.50:
                warnings.append("LOW_FIDELITY_WEIGHT_WARNING: w<=0.5 relies heavily on CodeFormer generative codebook prior.")
            if is_ir_monochrome:
                warnings.append("MONOCHROME_IR_LOCK_ACTIVE")

            variant_key = f"codeformer_w{int(round(w * 100)):03d}"
            outputs[w] = (
                out_bgr,
                RestorationAlternativeRecord(
                    variant_id=variant_key,
                    display_name=f"CodeFormer (w={w:.2f})",
                    operation_or_model="codeformer_v0_1",
                    model_sha256=sha,
                    parameters={"fidelity_w": w, "adain": adain, "runtime": used_rt},
                    output_wh=(int(out_bgr.shape[1]), int(out_bgr.shape[0])),
                    output_class=FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE,
                    effective_tier="lead",
                    watermarked=watermark,
                    artifact_metrics=compute_artifact_flags(out_bgr, aligned_bgr),
                    comparison_vs_original=compute_face_comparison_metrics(out_bgr, aligned_bgr),
                    forward_degradation_residual=fwd,
                    warnings=warnings,
                    elapsed_ms=round(dec_ms, 2),
                ),
            )
    return outputs
