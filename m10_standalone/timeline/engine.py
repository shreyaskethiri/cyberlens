"""Cross-camera chronological timeline & multi-hypothesis route reconstruction."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any, Dict, List, Optional

from m10_standalone.clock.synchronizer import epoch_to_iso, epoch_to_ist_iso
from m10_standalone.core.types import (
    CameraRecord,
    CameraTopologyEdge,
    CandidateAssociation,
    LocalVehicleTrackRecord,
    M10PersonBookmark,
    RouteHypothesis,
    RouteStepNode,
    SyncAnchorRecord,
    TimelineEventRecord,
)


def build_cross_camera_timeline(
    case_id: str,
    cameras: List[CameraRecord],
    tracks: List[LocalVehicleTrackRecord],
    candidates: List[CandidateAssociation],
    anchors: List[SyncAnchorRecord],
    person_bookmarks: List[M10PersonBookmark],
    camera_filter: Optional[str] = None,
    review_filter: Optional[str] = None,
    query_track_uid: Optional[str] = None,
) -> Dict[str, Any]:
    """Build synchronized cross-camera event timeline plus explicit unsynchronized tracks bucket."""
    cams_by_id = {c.camera_id: c for c in cameras}
    tracks_by_uid = {t.global_track_uid: t for t in tracks}

    # Build quick lookup of review status per track
    assoc_by_uid: Dict[str, List[CandidateAssociation]] = {}
    for c in candidates:
        assoc_by_uid.setdefault(c.query_global_track_uid, []).append(c)
        assoc_by_uid.setdefault(c.target_global_track_uid, []).append(c)

    focused_uids: Optional[set[str]] = None
    if query_track_uid:
        focused_uids = {query_track_uid}
        for c in assoc_by_uid.get(query_track_uid, []):
            focused_uids.add(c.query_global_track_uid)
            focused_uids.add(c.target_global_track_uid)

    events: List[TimelineEventRecord] = []
    unsynchronized_events: List[TimelineEventRecord] = []

    for tr in tracks:
        if camera_filter and tr.camera_id != camera_filter:
            continue
        if focused_uids is not None and tr.global_track_uid not in focused_uids:
            continue

        related = assoc_by_uid.get(tr.global_track_uid, [])
        accepted_count = sum(1 for c in related if c.review_status == "ASSOCIATION_ACCEPTED")
        status_summary = (
            "ASSOCIATION_ACCEPTED"
            if accepted_count > 0
            else (related[0].review_status if related else "LOCAL_TRACK_ONLY")
        )
        if review_filter and status_summary != review_filter:
            continue

        cam = cams_by_id.get(tr.camera_id)
        label = f"{tr.class_name.title()} #{tr.local_track_id} @ {tr.camera_name or (cam.name if cam else tr.camera_id)}"
        if tr.plate and tr.plate.top_text:
            label += f" [{tr.plate.top_text}]"

        evt = TimelineEventRecord(
            event_id=f"evt_{hashlib.sha1(tr.global_track_uid.encode()).hexdigest()[:10]}",
            case_id=case_id,
            event_type="vehicle_track",
            camera_id=tr.camera_id,
            camera_name=tr.camera_name or (cam.name if cam else tr.camera_id),
            recording_id=tr.recording_id,
            global_track_uid=tr.global_track_uid,
            global_start_s=tr.global_start_s,
            global_end_s=tr.global_end_s,
            global_start_iso=tr.global_start_iso,
            global_end_iso=tr.global_end_iso,
            global_start_ist=tr.global_start_ist or epoch_to_ist_iso(tr.global_start_s),
            global_end_ist=tr.global_end_ist or epoch_to_ist_iso(tr.global_end_s),
            timing_known=tr.timing_known,
            timing_uncertainty_seconds=tr.timing_uncertainty_seconds,
            label=label,
            review_status=status_summary if related else None,
            notes=[f"{len(related)} candidate links ({accepted_count} accepted)"],
        )
        if tr.timing_known and tr.global_start_s is not None:
            events.append(evt)
        else:
            unsynchronized_events.append(evt)

    for anc in anchors:
        if camera_filter and anc.camera_id != camera_filter:
            continue
        cam = cams_by_id.get(anc.camera_id)
        events.append(
            TimelineEventRecord(
                event_id=f"evt_{anc.anchor_id}",
                case_id=case_id,
                event_type="sync_anchor",
                camera_id=anc.camera_id,
                camera_name=cam.name if cam else anc.camera_id,
                recording_id=anc.recording_id,
                global_start_s=anc.reference_time_s,
                global_end_s=anc.reference_time_s,
                global_start_iso=epoch_to_iso(anc.reference_time_s),
                global_end_iso=epoch_to_iso(anc.reference_time_s),
                global_start_ist=epoch_to_ist_iso(anc.reference_time_s),
                global_end_ist=epoch_to_ist_iso(anc.reference_time_s),
                timing_known=True,
                timing_uncertainty_seconds=round((anc.residual_error_ms or 0.0) / 1000.0, 4),
                label=f"Sync Anchor ({cam.name if cam else anc.camera_id} frame {anc.frame_index})",
                notes=[anc.note] if anc.note else [],
            )
        )

    for pbm in person_bookmarks:
        if camera_filter and pbm.camera_id != camera_filter:
            continue
        cam = cams_by_id.get(pbm.camera_id)
        pevt = TimelineEventRecord(
            event_id=f"evt_{pbm.bookmark_id}",
            case_id=case_id,
            event_type="person_bookmark",
            camera_id=pbm.camera_id,
            camera_name=cam.name if cam else pbm.camera_id,
            recording_id=pbm.recording_id,
            global_start_s=pbm.global_time_s,
            global_end_s=pbm.global_time_s,
            global_start_iso=pbm.global_time_iso,
            global_end_iso=pbm.global_time_iso,
            timing_known=pbm.global_time_s is not None,
            label=f"Person Bookmark (Local Only) @ {cam.name if cam else pbm.camera_id} f{pbm.frame_index}",
            notes=[pbm.note],
        )
        if pbm.global_time_s is not None:
            events.append(pevt)
        else:
            unsynchronized_events.append(pevt)

    events.sort(key=lambda e: (e.global_start_s if e.global_start_s is not None else float("inf")))
    return {
        "case_id": case_id,
        "synchronized_events": [e.model_dump() for e in events],
        "unsynchronized_events": [e.model_dump() for e in unsynchronized_events],
        "counts": {
            "synchronized": len(events),
            "unsynchronized": len(unsynchronized_events),
        },
    }


def build_route_hypotheses(
    case_id: str,
    query_track_uid: str,
    tracks: List[LocalVehicleTrackRecord],
    candidates: List[CandidateAssociation],
    topology_edges: List[CameraTopologyEdge],
    mode: str = "all_candidates",  # accepted_only | top_hypothesis | all_candidates
) -> Dict[str, Any]:
    """Construct honest schematic route hypotheses across observed cameras.

    Explicitly separates camera observations from unobserved `UNKNOWN_INTERVAL` transit segments.
    """
    tracks_by_uid = {t.global_track_uid: t for t in tracks}
    q_trk = tracks_by_uid.get(query_track_uid)
    if q_trk is None:
        return {"case_id": case_id, "hypotheses": [], "warning": f"Query track {query_track_uid} not found."}

    related = [
        c
        for c in candidates
        if c.query_global_track_uid == query_track_uid or c.target_global_track_uid == query_track_uid
    ]
    if mode == "accepted_only":
        related = [c for c in related if c.review_status == "ASSOCIATION_ACCEPTED"]
    else:
        # Exclude rejected links unless explicitly requested
        related = [c for c in related if c.review_status != "ASSOCIATION_REJECTED"]

    related.sort(key=lambda c: (-1 if c.review_status == "ASSOCIATION_ACCEPTED" else 0, -c.score.final_rank_score))

    def _make_node(tr: LocalVehicleTrackRecord, score: Optional[float] = None, rev: Optional[str] = None, gap: Optional[float] = None) -> RouteStepNode:
        return RouteStepNode(
            camera_id=tr.camera_id,
            camera_name=tr.camera_name or tr.camera_id,
            global_track_uid=tr.global_track_uid,
            global_start_iso=tr.global_start_iso,
            global_end_iso=tr.global_end_iso,
            global_start_ist=tr.global_start_ist or epoch_to_ist_iso(tr.global_start_s),
            global_start_s=tr.global_start_s,
            candidate_score=score,
            review_status=rev,
            is_gap_unknown=False,
            transit_gap_seconds=gap,
        )

    hypotheses: List[RouteHypothesis] = []
    if not related:
        hypotheses.append(
            RouteHypothesis(
                hypothesis_id=f"hyp_{uuid.uuid4().hex[:8]}",
                case_id=case_id,
                title=f"Observed at {q_trk.camera_name or q_trk.camera_id} (no cross-camera hypothesis)",
                status="OBSERVED_ONLY",
                confidence_note="No compatible cross-camera associations under current filter mode.",
                steps=[_make_node(q_trk)],
            )
        )
    else:
        # Build top primary chain + alternative candidate branches (up to 4 hypotheses)
        max_h = 1 if mode == "top_hypothesis" else min(4, len(related))
        for idx, cand in enumerate(related[:max_h]):
            other_uid = cand.target_global_track_uid if cand.query_global_track_uid == query_track_uid else cand.query_global_track_uid
            other_trk = tracks_by_uid.get(other_uid)
            if other_trk is None:
                continue

            pair = [
                (q_trk, None, None),
                (other_trk, cand.score.final_rank_score, cand.review_status),
            ]
            # Order chronologically when timing known
            if (
                q_trk.timing_known
                and other_trk.timing_known
                and q_trk.global_start_s is not None
                and other_trk.global_start_s is not None
            ):
                pair.sort(key=lambda x: x[0].global_start_s or 0.0)

            steps: List[RouteStepNode] = []
            for p_idx, (tr, sc, rev) in enumerate(pair):
                if p_idx > 0:
                    prev_tr = pair[p_idx - 1][0]
                    gap_s = (
                        round(float(tr.global_start_s - (prev_tr.global_end_s or prev_tr.global_start_s or 0.0)), 2)
                        if (tr.timing_known and prev_tr.timing_known and tr.global_start_s is not None)
                        else None
                    )
                    steps.append(
                        RouteStepNode(
                            camera_id="UNKNOWN_INTERVAL",
                            camera_name="Unobserved Interval",
                            is_gap_unknown=True,
                            transit_gap_seconds=gap_s,
                            candidate_score=None,
                            review_status=cand.temporal.status,
                        )
                    )
                steps.append(_make_node(tr, score=sc, rev=rev))

            hyp_status = "CONFIRMED_SEQUENCE" if cand.review_status == "ASSOCIATION_ACCEPTED" else f"PROPOSED_HYPOTHESIS_{idx + 1}"
            hypotheses.append(
                RouteHypothesis(
                    hypothesis_id=f"hyp_{cand.candidate_id}",
                    case_id=case_id,
                    title=f"{pair[0][0].camera_name or pair[0][0].camera_id} -> {pair[1][0].camera_name or pair[1][0].camera_id}",
                    status=hyp_status,
                    confidence_note=(
                        f"Score {cand.score.final_rank_score:.3f} | {cand.temporal.status} | Review: {cand.review_status}"
                    ),
                    steps=steps,
                )
            )

    return {
        "case_id": case_id,
        "query_global_track_uid": query_track_uid,
        "mode": mode,
        "schematic_only_notice": "Schematic multi-camera topology representation; exact intermediate street trajectory is unobserved.",
        "topology_edges": [e.model_dump() for e in topology_edges],
        "hypotheses": [h.model_dump() for h in hypotheses],
    }
