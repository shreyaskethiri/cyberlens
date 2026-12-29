"""M8 ALPR plate attachment and conservative cross-camera plate comparison.

Strict forensic rules:
- M10 NEVER overwrites or replaces a partial/unreadable plate read on Camera A with text read
  from Camera B. Each camera preserves its own independent plate evidence (`PlateEvidenceRef`).
- Unreadable / missing plates yield INSUFFICIENT_PLATE_EVIDENCE (neutral score) rather than a
  false match or false mismatch.
- Conflicting confident plate reads across cameras apply a visible negative penalty and warning.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from m10_standalone.core.types import LocalVehicleTrackRecord, PlateEvidenceRef

_INDIAN_STD_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
_INDIAN_BH_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")
_OCR_CONFUSION_PAIRS = {("0", "O"), ("O", "0"), ("1", "I"), ("I", "1"), ("8", "B"), ("B", "8"), ("5", "S"), ("S", "5"), ("2", "Z"), ("Z", "2")}


def classify_indian_plate_pattern(text: Optional[str]) -> str:
    norm = _norm_plate(text).replace("?", "")
    if _INDIAN_BH_RE.match(norm):
        return "indian_bh"
    if _INDIAN_STD_RE.match(norm):
        return "indian_standard"
    if len(norm) >= 4:
        return "indian_partial_or_nonstandard"
    return "unverified"


def _norm_plate(text: Optional[str]) -> str:
    if not text:
        return ""
    return "".join(ch for ch in text.upper() if ch.isalnum() or ch == "?")


def attach_m8_plates_to_tracks(
    tracks: List[LocalVehicleTrackRecord],
    m8_result: Optional[Dict[str, Any]],
) -> List[LocalVehicleTrackRecord]:
    """Attach M8 plate observations to matching recording-local M10 vehicle tracks."""
    if not tracks or not m8_result:
        return tracks

    observations = m8_result.get("observations") or []
    by_local_tid: Dict[str, Dict[str, Any]] = {}
    for obs in observations:
        assoc = obs.get("associated_m7_vehicle_track_id")
        if assoc is not None:
            key = str(assoc)
            # Pick highest calibrated candidate per local vehicle track
            prev = by_local_tid.get(key)
            cands = obs.get("candidates") or []
            top_conf = float(cands[0].get("calibrated_confidence", 0.0)) if cands else 0.0
            prev_cands = (prev or {}).get("candidates") or []
            prev_conf = float(prev_cands[0].get("calibrated_confidence", 0.0)) if prev_cands else -1.0
            if top_conf > prev_conf:
                by_local_tid[key] = obs

    updated: List[LocalVehicleTrackRecord] = []
    for tr in tracks:
        obs = (
            by_local_tid.get(str(tr.local_track_id))
            or by_local_tid.get(f"track_{tr.local_track_id}")
            or by_local_tid.get(f"trk_{tr.local_track_id}")
        )
        if obs is None:
            # Multi-frame overlap check against any matching track observation at shared frame indices
            obs_by_frame = {int(o.frame_index): o for o in tr.observations}
            for cand_obs in observations:
                f_used = [int(fi) for fi in (cand_obs.get("frame_indices_used") or [])]
                pboxes = cand_obs.get("bounding_boxes") or []
                for idx_f, fi in enumerate(f_used):
                    vo = obs_by_frame.get(fi)
                    if vo is None or not pboxes:
                        continue
                    pbox = pboxes[idx_f] if idx_f < len(pboxes) else pboxes[0]
                    px1, py1, px2, py2 = pbox[:4]
                    cx, cy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                    vx1, vy1, vx2, vy2 = vo.bbox_xyxy
                    if vx1 <= cx <= vx2 and vy1 <= cy <= vy2:
                        obs = cand_obs
                        break
                if obs is not None:
                    break

        if obs is None:
            updated.append(tr)
            continue

        cands = obs.get("candidates") or []
        top_text = str(cands[0].get("text")) if cands else None
        top_conf = float(cands[0].get("calibrated_confidence", 0.0)) if cands else None
        pattern = str(obs.get("partial_pattern") or (cands[0].get("pattern_text_with_unknowns") if cands else "") or "")
        plate_ref = PlateEvidenceRef(
            plate_observation_id=obs.get("plate_observation_id"),
            status=str(obs.get("status") or "UNREADABLE"),
            top_text=top_text,
            partial_pattern=pattern or None,
            calibrated_confidence=round(top_conf, 4) if top_conf is not None else None,
            source_artifact_sha256=obs.get("source_artifact_sha256"),
        )
        updated.append(tr.model_copy(update={"plate": plate_ref}))
    return updated


def compare_plate_evidence(
    query_plate: Optional[PlateEvidenceRef],
    target_plate: Optional[PlateEvidenceRef],
) -> Tuple[Optional[float], str, List[str]]:
    """Compare local plate evidence conservatively without copying text across cameras.

    Returns (score_adjustment in [-0.35, +0.25] or None when non-informative, status, notes).
    """
    if query_plate is None or target_plate is None:
        return None, "INSUFFICIENT_PLATE_EVIDENCE", ["At least one camera track has no plate observation."]

    unusable = {"UNREADABLE", "NO_PLATE_DETECTED"}
    if query_plate.status in unusable or target_plate.status in unusable:
        return None, "INSUFFICIENT_PLATE_EVIDENCE", [
            f"Plate unreadable on one side ({query_plate.status} vs {target_plate.status}); relying on appearance & timing."
        ]

    q_pat = _norm_plate(query_plate.partial_pattern or query_plate.top_text)
    t_pat = _norm_plate(target_plate.partial_pattern or target_plate.top_text)
    q_top = _norm_plate(query_plate.top_text)
    t_top = _norm_plate(target_plate.top_text)

    if not q_pat or not t_pat:
        return None, "INSUFFICIENT_PLATE_EVIDENCE", ["Empty normalized plate strings."]

    # Strong confident exact match
    if (
        q_top
        and q_top == t_top
        and "?" not in q_top
        and query_plate.status == "READ_CONFIDENT_CANDIDATE"
        and target_plate.status == "READ_CONFIDENT_CANDIDATE"
    ):
        min_conf = min(query_plate.calibrated_confidence or 0.7, target_plate.calibrated_confidence or 0.7)
        bonus = round(0.15 + 0.10 * float(min_conf), 4)
        return bonus, "STRONG_PLATE_AGREEMENT", [
            f"Both cameras independently read matching plate candidate '{q_top}' (conf >= {min_conf:.2f})."
        ]

    # Partial pattern positional compatibility (allowing '?' wildcards and conservative OCR confusions)
    if len(q_pat) == len(t_pat) and len(q_pat) >= 4:
        matches = 0
        near_matches = 0
        conflicts = 0
        compared = 0
        for qc, tc in zip(q_pat, t_pat):
            if qc == "?" or tc == "?":
                continue
            compared += 1
            if qc == tc:
                matches += 1
            elif (qc, tc) in _OCR_CONFUSION_PAIRS:
                near_matches += 1
            else:
                conflicts += 1
        fmt_note = f" [{classify_indian_plate_pattern(q_top or q_pat)} vs {classify_indian_plate_pattern(t_top or t_pat)}]"
        if compared >= 3 and conflicts == 0:
            adj = 0.08 if near_matches == 0 else max(0.03, 0.08 - 0.02 * near_matches)
            return round(adj, 4), "PARTIAL_PLATE_COMPATIBLE", [
                f"Partial patterns compatible ({q_pat} vs {t_pat}; {matches}/{compared} exact, {near_matches} OCR look-alike, no cross-camera copy).{fmt_note}"
            ]
        if conflicts >= 2 and (query_plate.calibrated_confidence or 0.0) >= 0.55 and (target_plate.calibrated_confidence or 0.0) >= 0.55:
            return -0.30, "PLATE_CONFLICT", [
                f"Plate discrepancy: '{q_pat}' vs '{t_pat}' ({conflicts} conflicting known positions).{fmt_note}"
            ]

    # Conflicting confident different lengths/strings
    if (
        q_top
        and t_top
        and q_top != t_top
        and query_plate.status == "READ_CONFIDENT_CANDIDATE"
        and target_plate.status == "READ_CONFIDENT_CANDIDATE"
        and (query_plate.calibrated_confidence or 0.0) >= 0.65
        and (target_plate.calibrated_confidence or 0.0) >= 0.65
    ):
        return -0.32, "PLATE_CONFLICT", [
            f"Conflicting high-confidence plates: Cam A='{q_top}' vs Cam B='{t_top}'."
        ]

    return 0.0, "PLATE_AMBIGUOUS", [f"Uncertain plate comparison ({q_pat} vs {t_pat}); not penalized nor boosted."]
