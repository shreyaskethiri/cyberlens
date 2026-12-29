"""Honest ALPR Status Determination & Forensic Tier Classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from m8_standalone.core.types import EngineReadRecord, PlateHypothesis, PlateQualityMetrics


def determine_plate_status_and_classification(
    *,
    quality: PlateQualityMetrics,
    hypotheses: List[PlateHypothesis],
    engine_reads: Dict[str, EngineReadRecord],
    winning_route: str,
    used_neural_ocr: bool,
    used_ai_restoration: bool,
    m6_consistency: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify ALPR observation status cleanly without concealing UNREADABLE/partial/ambiguous evidence."""
    if quality.usability_verdict == "UNREADABLE" and not hypotheses:
        status = "UNREADABLE"
    elif not hypotheses or not hypotheses[0].text:
        status = "UNREADABLE"
    else:
        top = hypotheses[0]
        if quality.usability_verdict == "UNREADABLE":
            status = "UNREADABLE"
        elif "?" in top.pattern_text_with_unknowns or len(top.unknown_positions) > 0:
            status = "READ_PARTIAL"
        elif not top.grammar_matched and top.format_type in ("non_standard_alphanumeric", "unmatched"):
            status = "NON_STANDARD"
        elif len(hypotheses) > 1 and (hypotheses[0].calibrated_confidence - hypotheses[1].calibrated_confidence) < 0.06:
            status = "READ_AMBIGUOUS"
        elif top.calibrated_confidence < 0.72:
            status = "READ_AMBIGUOUS"
        else:
            status = "READ_CONFIDENT_CANDIDATE"

    # Compute engine disagreement diagnostics
    available_texts = {
        eid: rec.unconstrained_text
        for eid, rec in engine_reads.items()
        if rec.available and rec.unconstrained_text
    }
    unique_reads = set(available_texts.values())
    engines_disagree = len(unique_reads) > 1

    if engines_disagree and status == "READ_CONFIDENT_CANDIDATE":
        # Downgrade silently confident state when engines disagree!
        status = "READ_AMBIGUOUS"

    effective_tier = "lead" if used_ai_restoration else ("analysis" if used_neural_ocr else "evidentiary")
    provenance_cls = "ai_lead_assisted_alpr" if used_ai_restoration else "neural_ocr_candidate"

    return {
        "status": status,
        "engines_disagree": engines_disagree,
        "available_engine_reads": available_texts,
        "classification": {
            "effective_tier": effective_tier,
            "determinism_class": "D1",
            "provenance_class": provenance_cls,
            "winning_route": winning_route,
            "m6_consistency_verdict": m6_consistency,
            "human_confirmation_required": True,
            "lead_notice": (
                "Candidate derived using LEAD AI restoration/SR; human confirmation against original plate evidence required."
                if used_ai_restoration
                else "Automated ALPR candidate (requires human verification; no owner/PII lookup performed)."
            ),
        },
        "uncertainty_summary": {
            "has_unknown_positions": bool(hypotheses and hypotheses[0].unknown_positions),
            "unknown_count": len(hypotheses[0].unknown_positions) if hypotheses else 0,
            "engines_disagree": engines_disagree,
            "quality_verdict": quality.usability_verdict,
            "quality_rejection_reasons": quality.rejection_reasons,
        },
    }
