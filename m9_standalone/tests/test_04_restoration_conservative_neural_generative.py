"""M9 Conservative, IR Monochrome Lock, General Neural Task Matching, GFPGANv1.4 & CodeFormer Tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.core.types import FaceOutputClass, M9AnalysisConfig
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.inference.manager import get_inference_manager
from m9_standalone.metrics.evaluator import compute_artifact_flags
from m9_standalone.restoration.classical import run_conservative_face_restoration
from m9_standalone.restoration.neural import (
    _bgr_to_norm_tensor,
    _norm_tensor_to_bgr,
    run_codeformer_restoration,
    run_general_neural_restoration,
    run_gfpgan_restoration,
)
from m9_standalone.video.io import decode_single_frame
from m9_standalone.video.samples import ensure_sample_videos


def test_conservative_and_ir_non_colourization(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    fr_ir, _, _ = decode_single_frame(samples["cctv_ir_monochrome"], 0)
    dets = detect_faces_in_frame(fr_ir, detector_id="yunet_2023mar", runtime="onnxruntime")
    raw_c, al_c, _, _ = align_face_crop_5pt(fr_ir, dets[0].bbox_xyxy, dets[0].landmarks, aligned_size=512)

    cfg = M9AnalysisConfig(photometric_ops=["auto_gamma", "clahe", "nlm_denoise"], detail_ops=["wiener_deblur", "edge_aware_sharpen"])
    res = run_conservative_face_restoration(al_c, cfg)
    out = res["restored_bgr"]
    assert res["is_monochrome_ir"] is True
    assert np.array_equal(out[:, :, 0], out[:, :, 1])
    assert np.array_equal(out[:, :, 1], out[:, :, 2])

    # Even generative GFPGAN with IR monochrome lock must never hallucinate artificial color channels
    gfp_ir, gfp_rec = run_gfpgan_restoration(al_c, raw_crop_for_residual=raw_c, blend=0.8, is_ir_monochrome=True)
    assert np.array_equal(gfp_ir[:, :, 0], gfp_ir[:, :, 2])
    assert gfp_rec.output_class == FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE


def test_overshoot_ringing_flag_detection():
    base = np.zeros((128, 128, 3), dtype=np.uint8)
    base[:, 64:] = 180
    # Inject synthetic severe halo overshoot
    halo = base.copy()
    halo[:, 60:64] = 0
    halo[:, 64:74] = 255
    halo[10:40, 10:50] = 240
    flags = compute_artifact_flags(halo, base)
    assert flags["overshoot_fraction"] > 0.08
    assert any("RINGING" in f for f in flags["artifact_flags"])


def test_general_neural_task_matching_and_generative_fidelity(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    fr_dark, _, _ = decode_single_frame(samples["cctv_dark_motion"], 0)
    dets = detect_faces_in_frame(fr_dark, detector_id="yunet_2023mar", runtime="onnxruntime")
    raw_c, al_c, _, _ = align_face_crop_5pt(fr_dark, dets[0].bbox_xyxy, dets[0].landmarks, aligned_size=512)

    # Task mismatch MUST be rejected
    with pytest.raises(ValueError, match="task mismatch"):
        run_general_neural_restoration(al_c, "ai_deblur_restormer_motion", expected_task="defocus")

    # Genuine matched M6 neural op works
    gen_out, gen_rec = run_general_neural_restoration(al_c, "ai_deblur_opencv_nafnet", expected_task="motion_blur")
    assert gen_out.shape == al_c.shape
    assert gen_rec.output_class == FaceOutputClass.AI_ASSISTED_LEAD_DERIVATIVE

    # GFPGANv1.4 blend responsiveness
    g04, _ = run_gfpgan_restoration(al_c, raw_crop_for_residual=raw_c, blend=0.4)
    g10, rec10 = run_gfpgan_restoration(al_c, raw_crop_for_residual=raw_c, blend=1.0)
    assert np.mean(np.abs(g04.astype(np.float32) - g10.astype(np.float32))) > 0.5
    assert rec10.effective_tier == "lead"

    # CodeFormer shared encoder across weights matches single-pass forward numerically
    cf_map = run_codeformer_restoration(al_c, raw_crop_for_residual=raw_c, fidelity_weights=[0.5, 1.0])
    net, _ = get_inference_manager().load_model("codeformer_v0_1", runtime="pytorch_cpu")
    tin, _ = _bgr_to_norm_tensor(al_c)
    with torch.no_grad():
        ref_05, _, _ = net(tin, w=0.5, adain=True)
    ref_bgr_05 = _norm_tensor_to_bgr(ref_05)
    assert np.max(np.abs(cf_map[0.5][0].astype(int) - ref_bgr_05.astype(int))) == 0
    assert np.mean(np.abs(cf_map[0.5][0].astype(np.float32) - cf_map[1.0][0].astype(np.float32))) > 0.5
