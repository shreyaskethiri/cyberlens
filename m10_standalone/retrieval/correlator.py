"""Cross-camera spatio-temporal correlation, explainable scoring, and ranking engine."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from m10_standalone.core.types import (
    CameraRecord,
    CameraTopologyEdge,
    CandidateAssociation,
    LocalVehicleTrackRecord,
    M10Profile,
    ScoreBreakdown,
    TemporalCompatibilityResult,
    TemporalStatus,
)
from m10_standalone.ingestion.plate_adapter import compare_plate_evidence
from m10_standalone.models.registry import M10VehicleModelSpec, get_m10_model_spec
from m10_standalone.retrieval.faiss_index import CaseFaissIndexManager


def profile_parameters(profile: M10Profile) -> Dict[str, Any]:
    """Return concrete execution parameters for FAST / BALANCED / MAXIMUM_RECOVERY."""
    if profile == "fast":
        return {
            "profile": "fast",
            "default_model_id": "osnet_ain_x1_0_vehicle_reid",
            "max_observations_per_track": 1,
            "use_color_normalized": False,
            "use_plate_tiebreak": True,
            "top_k_per_query": 5,
            "min_final_score": 0.35,
            "temporal_penalty_incompatible": -0.45,
        }
    if profile == "maximum_recovery":
        return {
            "profile": "maximum_recovery",
            "default_model_id": "vehicle_reid_siglip2_naflex_512d",
            "max_observations_per_track": 6,
            "use_color_normalized": True,
            "use_plate_tiebreak": True,
            "top_k_per_query": 12,
            "min_final_score": 0.25,
            "temporal_penalty_incompatible": -0.40,
        }
    return {
        "profile": "balanced",
        "default_model_id": "osnet_ain_x1_0_vehicle_reid",
        "max_observations_per_track": 3,
        "use_color_normalized": True,
        "use_plate_tiebreak": True,
        "top_k_per_query": 8,
        "min_final_score": 0.30,
        "temporal_penalty_incompatible": -0.45,
    }


def compute_config_fingerprint(
    case_id: str,
    profile: M10Profile,
    model_id: str,
    recording_hashes: List[str],
    clock_signatures: List[str],
    topology_signatures: List[str],
) -> str:
    payload = {
        "case_id": case_id,
        "profile": profile,
        "model_id": model_id,
        "recordings": sorted(recording_hashes),
        "clocks": sorted(clock_signatures),
        "topology": sorted(topology_signatures),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _find_topology_edge(
    edges: List[CameraTopologyEdge],
    src_cam: str,
    dst_cam: str,
) -> Optional[CameraTopologyEdge]:
    for e in edges:
        if e.from_camera_id == src_cam and e.to_camera_id == dst_cam:
            return e
        if e.bidirectional and e.from_camera_id == dst_cam and e.to_camera_id == src_cam:
            return e
    return None


def check_temporal_compatibility(
    query_track: LocalVehicleTrackRecord,
    target_track: LocalVehicleTrackRecord,
    topology_edges: List[CameraTopologyEdge],
) -> TemporalCompatibilityResult:
    """Assess whether observation windows across cameras obey camera topology + timing uncertainty."""
    if not query_track.timing_known or not target_track.timing_known:
        return TemporalCompatibilityResult(
            status="TIMING_UNCERTAIN",
            explanation=(
                "One or both tracks lack verified synchronized global timestamps; "
                "temporal feasibility cannot be confirmed or ruled out."
            ),
        )
    if (
        query_track.global_start_s is None
        or query_track.global_end_s is None
        or target_track.global_start_s is None
        or target_track.global_end_s is None
    ):
        return TemporalCompatibilityResult(
            status="INSUFFICIENT_INFORMATION",
            explanation="Global timestamps incomplete.",
        )

    # Compute transition delay from earlier exit to later entry (or signed query -> target delta)
    if target_track.global_start_s >= query_track.global_end_s:
        src_track, dst_track = query_track, target_track
        delta_s = float(target_track.global_start_s - query_track.global_end_s)
    elif query_track.global_start_s >= target_track.global_end_s:
        src_track, dst_track = target_track, query_track
        delta_s = float(query_track.global_start_s - target_track.global_end_s)
    else:
        # Overlapping time windows across non-identical cameras (can only be valid if overlapping FOV or uncertainty margin)
        src_track, dst_track = query_track, target_track
        delta_s = float(target_track.global_start_s - query_track.global_end_s)

    unc_total = float((query_track.timing_uncertainty_seconds or 0.5) + (target_track.timing_uncertainty_seconds or 0.5))
    edge = _find_topology_edge(topology_edges, src_track.camera_id, dst_track.camera_id)

    if edge is None:
        return TemporalCompatibilityResult(
            status="CONNECTIVITY_UNKNOWN",
            delta_seconds=round(delta_s, 3),
            uncertainty_margin_seconds=round(unc_total, 3),
            explanation=(
                f"No topology edge defined between {src_track.camera_name or src_track.camera_id} and "
                f"{dst_track.camera_name or dst_track.camera_id} (observed delta {delta_s:.2f}s ± {unc_total:.2f}s)."
            ),
        )

    min_t = edge.min_travel_seconds - unc_total
    max_t = edge.max_travel_seconds + unc_total
    compatible = min_t <= delta_s <= max_t

    status: TemporalStatus = "TEMPORALLY_COMPATIBLE" if compatible else "TEMPORALLY_INCOMPATIBLE"
    if compatible:
        expl = (
            f"Delta {delta_s:.2f}s lies within topology bounds "
            f"[{edge.min_travel_seconds:.1f}s, {edge.max_travel_seconds:.1f}s] (±{unc_total:.2f}s sync tolerance)."
        )
    else:
        expl = (
            f"Delta {delta_s:.2f}s violates topology bounds "
            f"[{edge.min_travel_seconds:.1f}s, {edge.max_travel_seconds:.1f}s] even with ±{unc_total:.2f}s tolerance."
        )

    return TemporalCompatibilityResult(
        status=status,
        delta_seconds=round(delta_s, 3),
        expected_min_seconds=edge.min_travel_seconds,
        expected_max_seconds=edge.max_travel_seconds,
        uncertainty_margin_seconds=round(unc_total, 3),
        edge_id=edge.edge_id,
        explanation=expl,
    )


def correlate_case_vehicles(
    case_id: str,
    tracks: List[LocalVehicleTrackRecord],
    cameras_by_id: Dict[str, CameraRecord],
    topology_edges: List[CameraTopologyEdge],
    raw_vectors_by_track: Dict[str, Dict[str, Any]],
    norm_vectors_by_track: Dict[str, Dict[str, Any]],
    faiss_manager: CaseFaissIndexManager,
    model_spec: M10VehicleModelSpec,
    profile: M10Profile,
    config_fingerprint: str,
    existing_reviews: Optional[Dict[str, CandidateAssociation]] = None,
) -> Tuple[List[CandidateAssociation], Dict[str, Any]]:
    """Build persisted FAISS indices and rank cross-camera vehicle candidates cleanly."""
    params = profile_parameters(profile)
    tracks_by_uid = {t.global_track_uid: t for t in tracks}

    # Build/persist raw FAISS index
    raw_entries = list(raw_vectors_by_track.values())
    raw_idx_info = faiss_manager.build_and_persist(
        case_id=case_id,
        model_id=model_spec.model_id,
        model_version=model_spec.model_version,
        model_sha256=model_spec.sha256,
        variant="raw",
        embedding_dim=model_spec.embedding_dim,
        entries=raw_entries,
    )

    norm_idx_info: Optional[Dict[str, Any]] = None
    if params["use_color_normalized"] and norm_vectors_by_track:
        norm_idx_info = faiss_manager.build_and_persist(
            case_id=case_id,
            model_id=model_spec.model_id,
            model_version=model_spec.model_version,
            model_sha256=model_spec.sha256,
            variant="color_norm",
            embedding_dim=model_spec.embedding_dim,
            entries=list(norm_vectors_by_track.values()),
        )

    candidates: List[CandidateAssociation] = []
    search_k = max(len(tracks), params["top_k_per_query"] + 10)

    for q_trk in tracks:
        q_raw_entry = raw_vectors_by_track.get(q_trk.global_track_uid)
        if q_raw_entry is None:
            continue

        raw_hits = faiss_manager.query(
            case_id=case_id,
            model_id=model_spec.model_id,
            model_version=model_spec.model_version,
            model_sha256=model_spec.sha256,
            variant="raw",
            query_vector=q_raw_entry["vector"],
            top_k=search_k,
        )
        raw_sim_map = {h["global_track_uid"]: float(h["cosine_similarity"]) for h in raw_hits}

        norm_sim_map: Dict[str, float] = {}
        if norm_idx_info is not None and q_trk.global_track_uid in norm_vectors_by_track:
            q_norm_entry = norm_vectors_by_track[q_trk.global_track_uid]
            norm_hits = faiss_manager.query(
                case_id=case_id,
                model_id=model_spec.model_id,
                model_version=model_spec.model_version,
                model_sha256=model_spec.sha256,
                variant="color_norm",
                query_vector=q_norm_entry["vector"],
                top_k=search_k,
            )
            norm_sim_map = {h["global_track_uid"]: float(h["cosine_similarity"]) for h in norm_hits}

        per_query_cands: List[CandidateAssociation] = []
        for t_uid, raw_sim in raw_sim_map.items():
            if t_uid == q_trk.global_track_uid:
                continue
            t_trk = tracks_by_uid.get(t_uid)
            if t_trk is None or t_trk.camera_id == q_trk.camera_id:
                continue

            norm_sim = norm_sim_map.get(t_uid)
            raw_clamped = max(0.0, min(1.0, (raw_sim + 1.0) / 2.0 if raw_sim < 0 else raw_sim))
            q_col_rel = q_trk.observations[0].quality.color_reliability if q_trk.observations else 0.7
            t_col_rel = t_trk.observations[0].quality.color_reliability if t_trk.observations else 0.7
            min_col_rel = min(q_col_rel, t_col_rel)
            if norm_sim is not None:
                norm_clamped = max(0.0, min(1.0, (norm_sim + 1.0) / 2.0 if norm_sim < 0 else norm_sim))
                # Shift blend slightly toward color-normalized similarity only when illuminant/low-light shifts reduce color reliability
                w_norm = 0.55 if min_col_rel < 0.65 else 0.40
                effective_app = (1.0 - w_norm) * raw_clamped + w_norm * norm_clamped
            else:
                norm_clamped = None
                effective_app = raw_clamped

            # Quality factor gently dampens confidence if either track crop is low-res/degraded
            q_qual = q_trk.observations[0].quality.composite_quality_score if q_trk.observations else 0.5
            t_qual = t_trk.observations[0].quality.composite_quality_score if t_trk.observations else 0.5
            min_qual = min(q_qual, t_qual)
            qual_factor = round(0.75 + 0.25 * min_qual, 4)

            temp_res = check_temporal_compatibility(q_trk, t_trk, topology_edges)
            if temp_res.status == "TEMPORALLY_COMPATIBLE":
                temp_adj = 0.12
            elif temp_res.status == "TEMPORALLY_INCOMPATIBLE":
                temp_adj = float(params["temporal_penalty_incompatible"])
            else:
                temp_adj = 0.0

            plate_adj, plate_status, plate_notes = compare_plate_evidence(q_trk.plate, t_trk.plate)

            # Vehicle class consistency soft check (e.g., bus vs motorcycle mismatch)
            cls_bonus = 0.04 if q_trk.class_name == t_trk.class_name else (-0.12 if {q_trk.class_name, t_trk.class_name} in [{"motorcycle", "bus"}, {"motorcycle", "truck"}, {"car", "bus"}] else 0.0)

            final_score = float(
                max(
                    0.0,
                    min(
                        1.0,
                        effective_app * qual_factor + temp_adj + (plate_adj or 0.0) + cls_bonus,
                    ),
                )
            )

            reasons: List[str] = [
                f"Appearance cosine ({model_spec.display_name}): raw={raw_clamped:.3f}"
                + (f", color_norm={norm_clamped:.3f}, fused={effective_app:.3f}" if norm_clamped is not None else "")
            ]
            reasons.append(f"Timing ({temp_res.status}): {temp_res.explanation}")
            reasons.extend(plate_notes)

            warnings: List[str] = []
            if q_trk.source_artifact_tier == "lead" or t_trk.source_artifact_tier == "lead":
                warnings.append("Candidate includes lead AI-enhanced footage; verify against original crops.")
            if temp_res.status == "TEMPORALLY_INCOMPATIBLE":
                warnings.append("Hard temporal incompatibility under configured camera topology.")
            if temp_res.status in {"TIMING_UNCERTAIN", "CONNECTIVITY_UNKNOWN"}:
                warnings.append(f"Timing/topology caveat: {temp_res.status}")
            if plate_status == "PLATE_CONFLICT":
                warnings.append("Plate conflict detected across cameras — do not confirm without visual verification.")
            if min_qual < 0.45:
                warnings.append("Low source crop resolution/sharpness reduces visual confidence.")

            if final_score < float(params["min_final_score"]) and plate_status != "STRONG_PLATE_AGREEMENT":
                continue

            cand_id = f"cand_{hashlib.sha1(f'{case_id}|{q_trk.global_track_uid}|{t_trk.global_track_uid}|{model_spec.model_id}'.encode()).hexdigest()[:12]}"
            prev = (existing_reviews or {}).get(cand_id)

            per_query_cands.append(
                CandidateAssociation(
                    candidate_id=cand_id,
                    case_id=case_id,
                    query_global_track_uid=q_trk.global_track_uid,
                    target_global_track_uid=t_trk.global_track_uid,
                    query_camera_id=q_trk.camera_id,
                    query_camera_name=q_trk.camera_name or cameras_by_id.get(q_trk.camera_id, CameraRecord(camera_id=q_trk.camera_id, case_id=case_id, name=q_trk.camera_id)).name,
                    target_camera_id=t_trk.camera_id,
                    target_camera_name=t_trk.camera_name or cameras_by_id.get(t_trk.camera_id, CameraRecord(camera_id=t_trk.camera_id, case_id=case_id, name=t_trk.camera_id)).name,
                    query_local_track_id=q_trk.local_track_id,
                    target_local_track_id=t_trk.local_track_id,
                    rank=1,  # updated after sort
                    profile=profile,
                    model_id=model_spec.model_id,
                    model_version=model_spec.model_version,
                    config_fingerprint=config_fingerprint,
                    temporal=temp_res,
                    score=ScoreBreakdown(
                        raw_appearance_similarity=round(raw_clamped, 4),
                        normalized_appearance_similarity=round(norm_clamped, 4) if norm_clamped is not None else None,
                        effective_appearance_score=round(effective_app, 4),
                        temporal_adjustment=round(temp_adj, 4),
                        plate_adjustment=round(plate_adj, 4) if plate_adj is not None else None,
                        plate_match_status=plate_status,
                        quality_factor=qual_factor,
                        final_rank_score=round(final_score, 4),
                        reasons=reasons,
                    ),
                    source_classification=(
                        "ai_reconstructed_input_analysis"
                        if (q_trk.source_artifact_tier == "lead" or t_trk.source_artifact_tier == "lead")
                        else "neural_analysis"
                    ),
                    warnings=warnings,
                    review_status=prev.review_status if prev else "UNREVIEWED",
                    review_history=prev.review_history if prev else [],
                )
            )

        per_query_cands.sort(key=lambda c: -c.score.final_rank_score)
        for rank_idx, c in enumerate(per_query_cands[: params["top_k_per_query"]], start=1):
            candidates.append(c.model_copy(update={"rank": rank_idx}))

    stats = {
        "total_tracks": len(tracks),
        "raw_index": raw_idx_info,
        "norm_index": norm_idx_info,
        "candidate_count": len(candidates),
        "profile": profile,
        "model_id": model_spec.model_id,
        "config_fingerprint": config_fingerprint,
    }
    return candidates, stats
