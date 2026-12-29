"""ROI-Only Conventional & AI-Assisted (LEAD) Plate Crop Restoration via Optional M5/M6 Adapters."""

from __future__ import annotations

from typing import Any, Dict, Optional
import cv2
import numpy as np


def _standalone_conventional_plate(crop_bgr: np.ndarray) -> np.ndarray:
    """Deterministic CLAHE luminance stretch + edge-preserving mild unsharp contrast (evidentiary)."""
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), 0.9)
    return cv2.addWeighted(merged, 1.30, blur, -0.30, 0)


def _standalone_lead_detail(crop_bgr: np.ndarray) -> np.ndarray:
    """Standalone upscaled detail boost fallback when M5/M6 adapters are omitted (tagged LEAD)."""
    h, w = crop_bgr.shape[:2]
    up = cv2.resize(crop_bgr, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    den = cv2.fastNlMeansDenoisingColored(up, None, 4, 4, 5, 13)
    blur = cv2.GaussianBlur(den, (0, 0), 1.0)
    return cv2.addWeighted(den, 1.45, blur, -0.45, 0)


def restore_plate_crop_branches(
    rectified_bgr: np.ndarray,
    *,
    restoration_mode: str = "compare_all",  # none | conventional | ai_lead | compare_all
    is_dark: bool = False,
    is_blurry: bool = False,
    runtime: str = "onnxruntime",
    device: str = "cpu",
    frame_index: int = 0,
    pts_us: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate ROI-restricted Conventional (Evidentiary) and AI-Assisted (LEAD) versions cleanly."""
    out: Dict[str, Any] = {
        "conventional_crop": None,
        "ai_lead_crop": None,
        "conventional_source": None,
        "ai_lead_source": None,
        "m6_consistency_verdict": None,
        "warnings": [],
    }
    mode = (restoration_mode or "none").lower()
    if mode == "conservative":
        mode = "conventional"  # Compatibility with the existing Workbench choice.
    if mode not in {"none", "conventional", "ai_lead", "compare_all"}:
        raise ValueError(f"Unsupported M8 plate restoration mode: {restoration_mode}")
    if mode == "none" or rectified_bgr.size == 0:
        return out

    if mode in ("conventional", "compare_all"):
        conv_crop = None
        conv_src = "standalone_clahe_unsharp"
        try:
            from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
            from m5_standalone.integration import M5ExecutionConfig, M5FrameInput, M5StandaloneAdapter

            m5 = M5StandaloneAdapter()
            steps = [OperationStepSpec(step_id="m8_clahe", operation="clahe", params={"clip_limit": 2.2})]
            r5 = m5.enhance_frame(
                M5FrameInput(frame=rectified_bgr, frame_index=frame_index, pts_us=pts_us),
                M5ExecutionConfig(
                    recipe=PipelineRecipe(recipe_id="m8_plate_conv", name="M8 Plate Conventional M5", steps=steps, allow_lead_operations=False),
                    runtime=runtime,
                    device=device,
                ),
            )
            conv_crop = r5.output_frame
            conv_src = f"m5_adapter:clahe ({r5.effective_tier})"
        except Exception:
            conv_crop = None

        if conv_crop is not None:
            try:
                from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
                from m6_standalone.integration import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

                m6 = M6StandaloneAdapter()
                r6 = m6.restore_frame(
                    M6FrameInput(frame=conv_crop, frame_index=frame_index, pts_us=pts_us),
                    M6ExecutionConfig(
                        recipe=M6PipelineRecipe(
                            recipe_id="m8-plate-conv",
                            name="M8 Plate Conventional M6",
                            steps=[M6OperationStepSpec(step_id="s1", operation="edge_aware_sharpen", params={"amount": 0.45})],
                            allow_lead_operations=False,
                        )
                    ),
                )
                conv_crop = r6.output_frame
                conv_src += "+m6_adapter:edge_aware_sharpen"
            except Exception:
                pass
        if conv_crop is None:
            conv_crop = _standalone_conventional_plate(rectified_bgr)
        out["conventional_crop"] = conv_crop
        out["conventional_source"] = conv_src

    if mode in ("ai_lead", "compare_all"):
        lead_crop = rectified_bgr
        lead_src_parts = []
        # Step A (if dark): M5 Zero-DCE++ LEAD brightness boost strictly on cropped ROI
        if is_dark or True:
            try:
                from m5_standalone.core.types import OperationStepSpec, PipelineRecipe
                from m5_standalone.integration import M5ExecutionConfig, M5FrameInput, M5StandaloneAdapter

                gray_m = float(cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2GRAY).mean()) / 255.0
                if gray_m < 0.36 or is_dark:
                    m5 = M5StandaloneAdapter()
                    r5 = m5.enhance_frame(
                        M5FrameInput(frame=rectified_bgr, frame_index=frame_index, pts_us=pts_us),
                        M5ExecutionConfig(
                            recipe=PipelineRecipe(
                                recipe_id="m8_plate_lead_m5",
                                name="M8 Plate Zero-DCE LEAD",
                                steps=[OperationStepSpec(step_id="z1", operation="ai_lowlight_zerodce", params={})],
                                allow_lead_operations=True,
                            ),
                            runtime="onnxruntime",
                            device=device,
                        ),
                    )
                    lead_crop = r5.output_frame
                    lead_src_parts.append(f"m5_adapter:ai_lowlight_zerodce({r5.effective_tier})")
            except Exception:
                pass

        # Step B: M6 RealESRGAN-x2plus ROI Super-Resolution + consistency gate
        m6_ok = False
        try:
            from m6_standalone.core.types import M6OperationStepSpec, M6PipelineRecipe
            from m6_standalone.integration import M6ExecutionConfig, M6FrameInput, M6StandaloneAdapter

            m6 = M6StandaloneAdapter()
            r6 = m6.restore_frame(
                M6FrameInput(frame=lead_crop, frame_index=frame_index, pts_us=pts_us),
                M6ExecutionConfig(
                    recipe=M6PipelineRecipe(
                        recipe_id="m8-plate-lead-sr",
                        name="M8 Plate RealESRGAN x2plus LEAD",
                        steps=[M6OperationStepSpec(step_id="sr1", operation="ai_sr_realesrgan_x2plus", params={})],
                        allow_lead_operations=True,
                        enforce_consistency_gate=True,
                    ),
                    apply_consistency_gate=True,
                ),
            )
            lead_crop = r6.output_frame
            lead_src_parts.append(f"m6_adapter:ai_sr_realesrgan_x2plus({r6.effective_tier})")
            out["m6_consistency_verdict"] = r6.consistency
            m6_ok = True
        except Exception as exc:
            out["warnings"].append(f"M6 LEAD SR adapter unavailable, using standalone fallback: {exc}")

        if not m6_ok:
            lead_crop = _standalone_lead_detail(lead_crop)
            lead_src_parts.append("standalone_nlm_lanczos_lead")

        out["ai_lead_crop"] = lead_crop
        out["ai_lead_source"] = "+".join(lead_src_parts)
        out["warnings"].append(
            "LEAD_CLASSIFICATION_PROPAGATED: AI-assisted restoration/SR applied strictly to plate ROI; candidates derived here remain LEAD leads requiring original-frame verification."
        )

    return out
