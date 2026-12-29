"""Indian & BH-Series License Plate Grammar Validator and Unconstrained vs Constrained Ranker."""

from __future__ import annotations

from functools import lru_cache
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from m8_standalone.core.types import CharProbabilityInfo, GrammarInfluenceReport, PlateHypothesis

PATTERNS_PATH = Path(__file__).resolve().parent.parent / "configs" / "plate_patterns.json"


@lru_cache(maxsize=1)
def load_plate_patterns() -> Dict[str, Any]:
    return json.loads(PATTERNS_PATH.read_text(encoding="utf-8"))


def match_plate_format(
    text: str,
    allowed_formats: Optional[Sequence[str]] = None,
) -> Tuple[bool, str, bool]:
    """Check whether cleaned uppercase alphanumeric `text` matches Indian RTO / BH / Generic rules.

    Returns `(grammar_matched, format_id, known_state_code)`.
    """
    clean = re.sub(r"[^A-Z0-9]", "", text.upper())
    cfg = load_plate_patterns()
    states = set(cfg["indian_state_codes"])
    allowed = set(allowed_formats or [f["id"] for f in cfg["formats"]])

    for fmt in sorted(cfg["formats"], key=lambda x: x["priority"]):
        fid = fmt["id"]
        if fid not in allowed or fid == "generic_alphanumeric":
            continue
        m = re.match(fmt["regex"], clean)
        if m:
            if fid == "indian_standard":
                st = m.group(1)
                return (st in states), fid, (st in states)
            if fid == "bharat_bh":
                return True, fid, True
            if fid == "indian_temp_commercial":
                return True, fid, (m.group(1) in states)

    if "generic_alphanumeric" in allowed and re.match(r"^[A-Z0-9]{4,12}$", clean):
        return False, "non_standard_alphanumeric", False
    return False, "unmatched", False


# Position-wise valid character class lookup for Indian Standard & Bharat BH templates
_LETTER_SET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DIGIT_SET = set("0123456789")


def _indian_template_mask(length: int) -> Optional[List[set]]:
    """Return allowed sets per index `[0..length-1]` for Indian Standard (8..11 chars) or BH (10 chars)."""
    # Note: both standard RTO & BH share templates we enumerate carefully
    return None


def _templates_for_length(length: int) -> List[Tuple[str, List[set]]]:
    cands: List[Tuple[str, List[set]]] = []
    # Standard RTO: LL DD [L{0..3}] DDDD -> length in 8..11 (e.g. KA011234=8, KA01A1234=9, KA01AB1234=10, KA01ABC1234=11)
    if 8 <= length <= 11:
        mid_letters = length - 8
        tmpl = [_LETTER_SET, _LETTER_SET, _DIGIT_SET, _DIGIT_SET] + [_LETTER_SET] * mid_letters + [_DIGIT_SET] * 4
        cands.append(("indian_standard", tmpl))
    # Bharat Series: DD BH DDDD LL -> length == 10 (or 9 if 1 trailing letter)
    if length in (9, 10):
        tail_letters = length - 8
        tmpl_bh = [_DIGIT_SET, _DIGIT_SET, {"B"}, {"H"}] + [_DIGIT_SET] * 4 + [_LETTER_SET] * tail_letters
        cands.append(("bharat_bh", tmpl_bh))
    return cands


def solve_plate_hypotheses(
    per_char: List[CharProbabilityInfo],
    *,
    enable_grammar: bool = True,
    allowed_formats: Optional[Sequence[str]] = None,
    top_n: int = 5,
    unknown_char_threshold: float = 0.45,
    unknown_margin_threshold: float = 0.15,
) -> Dict[str, Any]:
    """Rank visual & grammar-constrained hypotheses separately while preserving exact unconstrained read & '?' patterns."""
    unconstrained = "".join(c.char for c in per_char)
    if not per_char:
        return {
            "unconstrained_text": "",
            "partial_pattern": "",
            "hypotheses": [],
            "grammar_influence": GrammarInfluenceReport(
                enabled=enable_grammar,
                differs_from_unconstrained=False,
                unconstrained_text="",
                constrained_top_text="",
                changed_positions=[],
                edits=[],
            ),
        }

    cfg = load_plate_patterns()
    conf_pairs: Dict[str, List[str]] = cfg.get("confusion_pairs", {})
    allowed_set = set(allowed_formats or ["indian_standard", "bharat_bh", "indian_temp_commercial", "generic_alphanumeric"])

    partial_chars = []
    unknown_pos = []
    for idx, ch_info in enumerate(per_char):
        if ch_info.is_uncertain or ch_info.calibrated_prob < unknown_char_threshold or ch_info.margin < unknown_margin_threshold:
            partial_chars.append("?")
            unknown_pos.append(idx)
        else:
            partial_chars.append(ch_info.char)
    partial_pattern = "".join(partial_chars)

    # Separate ranking pools (allows confusion exploration on single-output engines like Tesseract) from true OCR calibrated pools
    pos_options: List[List[Tuple[str, float]]] = []
    pos_cal_options: List[Dict[str, float]] = []
    pos_raw_options: List[Dict[str, float]] = []
    for c in per_char:
        rank_opts: Dict[str, float] = {}
        cal_opts: Dict[str, float] = {}
        raw_opts: Dict[str, float] = {}
        for alt_ch, alt_p in c.alternatives:
            ac = re.sub(r"[^A-Z0-9]", "", alt_ch.upper())
            if len(ac) == 1:
                ap = float(alt_p)
                rank_opts[ac] = max(rank_opts.get(ac, 0.0), ap)
                cal_opts[ac] = max(cal_opts.get(ac, 0.0), ap)
                raw_opts[ac] = max(raw_opts.get(ac, 0.0), float(c.raw_prob) if ac == c.char else ap)
        if c.char not in rank_opts:
            rank_opts[c.char] = float(c.calibrated_prob)
        if c.char not in cal_opts:
            cal_opts[c.char] = float(c.calibrated_prob)
        raw_opts[c.char] = max(raw_opts.get(c.char, 0.0), float(c.raw_prob))

        no_logit_dist = (len(c.alternatives) <= 1 and c.top2_char == "?" and float(c.top2_prob) == 0.0)
        for cp in conf_pairs.get(c.char, []):
            cal_prior = max(0.005, min(0.02, float(c.calibrated_prob) * 0.03))
            if cp not in cal_opts:
                cal_opts[cp] = cal_prior
            if cp not in raw_opts:
                raw_opts[cp] = cal_prior
            if cp not in rank_opts:
                rank_opts[cp] = max(0.015, float(c.calibrated_prob) * 0.25) if no_logit_dist else cal_prior
        pos_options.append(sorted(rank_opts.items(), key=lambda kv: -kv[1])[:5])
        pos_cal_options.append(cal_opts)
        pos_raw_options.append(raw_opts)

    has_any_no_logit = any(len(c.alternatives) <= 1 and c.top2_char == "?" and float(c.top2_prob) == 0.0 for c in per_char)

    # Enumerate candidate strings via bounded beam search (max 64 beams)
    beams: List[Tuple[float, str]] = [(0.0, "")]
    for opts in pos_options:
        nxt: List[Tuple[float, str]] = []
        for logp, pref in beams:
            for ch, p in opts:
                nxt.append((logp + math.log(max(1e-4, p)), pref + ch))
        nxt.sort(key=lambda x: -x[0])
        beams = nxt[:48]

    # Store `(ranking_score, ocr_cal_geom, g_ok, fmt_id, extra_notes)` separately so grammar ranking never inflates calibrated_confidence!
    candidates_map: Dict[str, Tuple[float, float, bool, str, List[str]]] = {}

    def _register(cand_txt: str, rank_mean_p: float, extra_notes: List[str]) -> None:
        g_ok, fmt_id, state_ok = match_plate_format(cand_txt, allowed_formats=list(allowed_set))
        state_bonus = 0.14 if has_any_no_logit else 0.08
        gen_bonus = 0.06 if has_any_no_logit else 0.04
        rank_bonus = state_bonus if (enable_grammar and g_ok and state_ok) else (gen_bonus if (enable_grammar and g_ok) else 0.0)
        rank_score = rank_mean_p + rank_bonus
        cal_evidence = min(
            0.995,
            max(
                0.0,
                float(
                    math.exp(
                        sum(math.log(max(1e-4, pos_cal_options[i].get(cand_txt[i], 0.005))) for i in range(len(cand_txt)))
                        / max(1, len(cand_txt))
                    )
                ),
            ),
        )
        notes_eff = list(extra_notes)
        if rank_bonus > 0.0:
            notes_eff.append(f"Grammar rank prior +{rank_bonus:.2f} (OCR evidence preserved at {cal_evidence:.4f})")
        if cand_txt not in candidates_map or rank_score > candidates_map[cand_txt][0]:
            candidates_map[cand_txt] = (rank_score, cal_evidence, g_ok, fmt_id, notes_eff)

    for logp, txt in beams:
        geom_p = math.exp(logp / max(1, len(per_char)))
        _register(txt, geom_p, [])

    # Also test strict Indian/BH template-masked candidates when grammar enabled (and preserve visual probs!)
    if enable_grammar:
        for tmpl_name, tmpl_sets in _templates_for_length(len(per_char)):
            if tmpl_name not in allowed_set:
                continue
            masked_chars: List[str] = []
            sum_logp = 0.0
            feasible = True
            for i, allowed_c in enumerate(tmpl_sets):
                c_opts = [(ch, p) for ch, p in pos_options[i] if ch in allowed_c]
                if not c_opts:
                    feasible = False
                    break
                best_ch, best_p = c_opts[0]
                masked_chars.append(best_ch)
                sum_logp += math.log(max(1e-4, best_p))
            if feasible:
                cand_s = "".join(masked_chars)
                geom_p = math.exp(sum_logp / max(1, len(per_char)))
                _register(cand_s, geom_p, [f"Template projection ({tmpl_name})"])

    sorted_cands = sorted(candidates_map.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[: max(1, int(top_n))]
    hypotheses: List[PlateHypothesis] = []
    for rank_i, (txt, (rank_sc, cal_geom, g_ok, fmt_id, notes)) in enumerate(sorted_cands, start=1):
        # Compute candidate-specific pattern with '?' retained wherever position stayed ambiguous
        c_pattern = "".join("?" if i in unknown_pos else txt[i] for i in range(len(txt)))
        raw_geom = float(
            math.exp(
                sum(math.log(max(1e-4, pos_raw_options[i].get(txt[i], 0.005))) for i in range(len(txt)))
                / max(1, len(txt))
            )
        )
        hypotheses.append(
            PlateHypothesis(
                rank=rank_i,
                text=txt,
                pattern_text_with_unknowns=c_pattern,
                raw_score=round(raw_geom, 4),
                calibrated_confidence=round(min(0.995, cal_geom), 4),
                grammar_matched=g_ok,
                format_type=fmt_id,
                per_char=per_char,
                unknown_positions=unknown_pos,
                notes=notes,
            )
        )

    top_txt = hypotheses[0].text if hypotheses else unconstrained
    changed_pos = [i for i in range(min(len(unconstrained), len(top_txt))) if unconstrained[i] != top_txt[i]]
    edits = [
        {"pos": i, "unconstrained": unconstrained[i], "constrained": top_txt[i]}
        for i in changed_pos
    ]
    influence = GrammarInfluenceReport(
        enabled=enable_grammar,
        differs_from_unconstrained=(top_txt != unconstrained),
        unconstrained_text=unconstrained,
        constrained_top_text=top_txt,
        changed_positions=changed_pos,
        edits=edits,
    )
    return {
        "unconstrained_text": unconstrained,
        "partial_pattern": partial_pattern,
        "hypotheses": hypotheses,
        "grammar_influence": influence,
    }
