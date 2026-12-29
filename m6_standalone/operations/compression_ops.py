"""Section 10: Classical Compression Artifact Restoration Operations."""

from __future__ import annotations

from typing import Any, Dict
from m6_standalone.compression.restoration import (
    deblock_h26x,
    deringing_suppress,
    detect_compression_artifacts,
    mosquito_noise_reduce,
)
from m6_standalone.core.validation import validate_finite_float, validate_int_range
from m6_standalone.operations.base import M6Operation


class H26xDeblockOperation(M6Operation):
    name = "h26x_deblock"
    category = "compression"
    display_name = "H.264/H.265 Adaptive Deblocking"

    param_schema = {
        "strength": {"type": "float", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.65, "label": "Deblock Strength"},
        "block_size": {"type": "select", "options": ["8", "4"], "default": "8", "label": "Transform Grid (px)"},
        "qp_hint": {"type": "float", "min": 0.0, "max": 51.0, "step": 1.0, "default": 0.0, "label": "QP Hint (0 = Auto)"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "Grid-Boundary Conditional Loop Deblocking (D0)",
            "formula": "Smooths discontinuities strictly on 4x4/8x8 transform grid lines gated by interior flatness",
            "assumptions": "Preserves genuine textures inside macroblocks; QP hint (from M1 or manual) scales threshold.",
        }

    def validate_params(self, params):
        bs = int(params.get("block_size", 8))
        if bs not in (4, 8):
            raise ValueError("block_size must be 4 or 8")
        return {
            "strength": validate_finite_float("strength", params.get("strength", 0.65), 0.05, 1.0),
            "block_size": bs,
            "qp_hint": validate_finite_float("qp_hint", params.get("qp_hint", 0.0), 0.0, 51.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        before = detect_compression_artifacts(frame, fmt)
        qp = params["qp_hint"] if params["qp_hint"] > 0 else (ctx.qp_estimate if ctx else None)
        out = deblock_h26x(frame, fmt, strength=params["strength"], block_size=params["block_size"], qp_hint=qp)
        after = detect_compression_artifacts(out, fmt)
        return out, [], {**params, "qp_used": qp, "blocking_before": before["blocking_index"], "blocking_after": after["blocking_index"]}


class DeringingSuppressOperation(M6Operation):
    name = "deringing_suppress"
    category = "compression"
    display_name = "Compression Ringing Suppressor"

    param_schema = {
        "strength": {"type": "float", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.6, "label": "Suppression Strength"},
        "edge_threshold": {"type": "float", "min": 0.04, "max": 0.4, "step": 0.02, "default": 0.14, "label": "Edge Gradient Gate"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "Edge-Collar Bilateral Deringing Filter (D0)",
            "formula": "Detects step edges; bilaterally suppresses oscillating sidelobes strictly in the 2-6px edge collar",
            "assumptions": "Targets DCT/integer transform Gibbs ringing while keeping sharp character peaks intact.",
        }

    def validate_params(self, params):
        return {
            "strength": validate_finite_float("strength", params.get("strength", 0.6), 0.05, 1.0),
            "edge_threshold": validate_finite_float("edge_threshold", params.get("edge_threshold", 0.14), 0.04, 0.4),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        before = detect_compression_artifacts(frame, fmt)
        out = deringing_suppress(frame, fmt, strength=params["strength"], edge_threshold=params["edge_threshold"])
        after = detect_compression_artifacts(out, fmt)
        return out, [], {**params, "ringing_before": before["ringing_index"], "ringing_after": after["ringing_index"]}


class MosquitoNoiseReduceOperation(M6Operation):
    name = "mosquito_noise_reduce"
    category = "compression"
    display_name = "Mosquito Noise & Quantization Cleaner"

    param_schema = {
        "strength": {"type": "float", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.55, "label": "Filter Strength"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "Edge-Adjacent Bilateral-Median Mosquito Suppressor (D0)",
            "formula": "Blends edge-halo chatter via spatial bilateral + median near high-contrast regions",
            "assumptions": "Targets quantization HF sparkle around text/edges without over-blurring interiors.",
        }

    def validate_params(self, params):
        return {"strength": validate_finite_float("strength", params.get("strength", 0.55), 0.05, 1.0)}

    def _apply_core(self, frame, fmt, params, ctx=None):
        before = detect_compression_artifacts(frame, fmt)
        out = mosquito_noise_reduce(frame, fmt, strength=params["strength"])
        after = detect_compression_artifacts(out, fmt)
        return out, [], {**params, "mosquito_before": before["mosquito_index"], "mosquito_after": after["mosquito_index"]}


class QPAdaptiveCompressionCleanOperation(M6Operation):
    name = "qp_adaptive_compression_clean"
    category = "compression"
    display_name = "QP/GOP-Adaptive H.26x Artifact Cleanup"

    param_schema = {
        "strength": {"type": "float", "min": 0.1, "max": 1.0, "step": 0.05, "default": 0.65, "label": "Base Strength"},
        "qp_hint": {"type": "float", "min": 0.0, "max": 51.0, "step": 1.0, "default": 0.0, "label": "QP Hint (0 = Auto)"},
    }

    @property
    def math_card(self):
        return {
            "algorithm": "GOP/QP-Weighted Combined Deblock + Deringing + Mosquito Pipeline (D0)",
            "formula": "Applies gentle cleanup on I-frames and stronger deblocking/dering on high-QP P/B frames",
            "assumptions": "Does not invent missing texture; logs exact artifact score before & after.",
        }

    def validate_params(self, params):
        return {
            "strength": validate_finite_float("strength", params.get("strength", 0.65), 0.05, 1.0),
            "qp_hint": validate_finite_float("qp_hint", params.get("qp_hint", 0.0), 0.0, 51.0),
        }

    def _apply_core(self, frame, fmt, params, ctx=None):
        before = detect_compression_artifacts(frame, fmt)
        qp = params["qp_hint"] if params["qp_hint"] > 0 else (ctx.qp_estimate if ctx else None)
        gop = ctx.gop_frame_type if ctx else None
        mult = 0.75 if gop == "I" else (1.15 if gop == "B" else 1.0)
        eff = min(1.0, params["strength"] * mult)
        s1 = deblock_h26x(frame, fmt, strength=eff, block_size=8, qp_hint=qp)
        s2 = deringing_suppress(s1, fmt, strength=eff * 0.85)
        out = mosquito_noise_reduce(s2, fmt, strength=eff * 0.7)
        after = detect_compression_artifacts(out, fmt)
        warns = [f"GOP={gop or 'unknown'}, QP={qp or 'auto'}; compressed damage cleaned without hallucinated structure."]
        return out, warns, {"before": before, "after": after, "qp_used": qp, "gop_type": gop}
