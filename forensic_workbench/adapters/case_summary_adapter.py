"""Consolidated M1–M10 Technical Case Summary Exporter (JSON, Markdown, Self-Contained HTML).

IMPORTANT LEGAL DISTINCTION:
Generates a technical forensic workbench dossier summarizing verified hashes, tool outputs,
cross-camera vehicle Re-ID correlations, and analyst annotations stored locally.
This is NOT an official Bharatiya Sakshya Adhiniyam (BSA 2023) Section 63 or Indian Evidence Act
Section 65B court admissibility certificate (Module M12 remains an unimplemented stub).
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from forensic_workbench.adapters.m10_adapter import get_workbench_m10_store
from forensic_workbench.adapters.media_proxy import sha256_file
from forensic_workbench.backend.config import ARTIFACTS_DIR
from forensic_workbench.backend.results_store import list_results
from forensic_workbench.backend.state import list_annotations, load_state
from m10_standalone.timeline.engine import build_cross_camera_timeline


BSA_SEC_63_DISCLAIMER = (
    "TECHNICAL WORKBENCH CASE SUMMARY ONLY — NOT AN OFFICIAL BSA 2023 SECTION 63 OR "
    "INDIAN EVIDENCE ACT SECTION 65B COURT ADMISSIBILITY CERTIFICATE. "
    "Module M12 (BSASec63ReportPluginStub) is NOT IMPLEMENTED in this distribution. "
    "AI Lead outputs (M5/M6/M9 generative modes) and M10 candidate matches are investigative leads "
    "requiring independent human verification."
)


def _summarize_result_findings(row: Dict[str, Any]) -> Dict[str, Any]:
    """Extract compact, verified quantitative findings from a stored M1-M9 result record."""
    op = str(row.get("operation") or "")
    payload = row.get("payload") or {}
    summary: Dict[str, Any] = {}

    if op == "m1_format_check":
        summary = {
            "verdict": payload.get("verdict"),
            "accepted": payload.get("accepted"),
            "rejection_reason": payload.get("rejection_reason"),
            "classification": (payload.get("classification") or {}).get("classification"),
        }
    elif op == "m2_custody_verify":
        vr = payload.get("verifier_result") or {}
        summary = {
            "verdict": vr.get("verdict"),
            "chain_root": payload.get("chain_root"),
            "merkle_root": payload.get("merkle_root"),
            "independent_recompute_ok": payload.get("independent_recompute_ok"),
            "custody_disclaimer": payload.get("custody_disclaimer"),
        }
    elif op == "m7_analyze":
        summary = {
            "detection_count": payload.get("detection_count"),
            "track_count": payload.get("track_count"),
            "person_track_count": payload.get("person_track_count"),
            "sample_classes": sorted({
                str(t.get("class_name")) for t in (payload.get("tracks") or []) if t.get("class_name")
            }),
        }
    elif op in ("m8_alpr", "m8_find_plates"):
        src = payload.get("m8_result") or payload.get("plates_result") or payload
        obs = list(src.get("observations") or [])
        texts = [
            o.get("best_text") or o.get("top_text") or o.get("normalized_text")
            for o in obs
            if o.get("best_text") or o.get("top_text") or o.get("normalized_text")
        ]
        summary = {
            "observation_count": len(obs),
            "plate_texts": list(dict.fromkeys(str(t) for t in texts))[:20],
        }
    elif op in ("m9_restore", "m9_find_faces"):
        src = payload.get("m9_result") or payload.get("faces_result") or payload
        summary = {
            "observation_count": len(src.get("observations") or []),
            "biometric_identity_enabled": False,
        }
    elif op == "unified_goal":
        obj_res = payload.get("objects_people_result") or {}
        plt_res = payload.get("m8_result") or payload.get("plates_result") or {}
        fac_res = payload.get("m9_result") or payload.get("faces_result") or {}
        plt_obs = list(plt_res.get("observations") or [])
        plate_texts = [
            o.get("best_text") or o.get("top_text") or o.get("normalized_text")
            for o in plt_obs
            if o.get("best_text") or o.get("top_text") or o.get("normalized_text")
        ]
        summary = {
            "goal": payload.get("goal"),
            "mode": payload.get("mode"),
            "branch_statuses": payload.get("branch_statuses") or {},
            "object_tracks": len(obj_res.get("tracks") or []),
            "plate_observations": len(plt_obs),
            "plate_texts": list(dict.fromkeys(str(t) for t in plate_texts))[:20],
            "face_observations": len(fac_res.get("observations") or []),
            "biometric_identity_enabled": False,
        }
    elif op == "workflow_run":
        summary = {
            "workflow": payload.get("workflow"),
            "stages_executed": payload.get("stages_executed") or [],
            "effective_tier": payload.get("effective_tier"),
            "peak_rss_mb": payload.get("peak_rss_mb"),
        }
    elif op.startswith("m4_"):
        summary = {
            "frames_processed": payload.get("frames_processed") or payload.get("frames_total") or payload.get("frames_analyzed"),
            "accepted_count": payload.get("accepted_count"),
            "rejected_count": payload.get("rejected_count"),
            "comb_score": payload.get("comb_score"),
            "decision_status": payload.get("decision_status") or payload.get("status"),
        }
    else:
        summary = {
            "frames_processed": payload.get("frames_processed"),
            "effective_tier": payload.get("effective_tier"),
            "watermark_applied": payload.get("watermark_applied"),
        }

    return {k: v for k, v in summary.items() if v is not None}


def build_consolidated_case_summary(session_id: str) -> Dict[str, Any]:
    """Assemble a verified M1–M10 case summary directly from workbench stores."""
    state = load_state()
    sess = (state.get("sessions") or {}).get(session_id)
    if not sess:
        raise KeyError(f"Workbench session '{session_id}' not found")

    all_results = list_results(session_id=session_id, verify_disk=True)
    annotations = list_annotations(session_id=session_id)
    session_history = [h for h in (state.get("history") or []) if h.get("session_id") == session_id]

    results_by_ev: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_results:
        eid = str(r.get("evidence_id") or "")
        results_by_ev.setdefault(eid, []).append({
            "result_id": r["result_id"],
            "version_label": r["version_label"],
            "module": r["module"],
            "operation": r["operation"],
            "display_name": r["display_name"],
            "status": r["status"],
            "scope_summary": r["scope_summary"],
            "determinism_mode": r["determinism_mode"],
            "model_id": r["model_id"],
            "model_weight_hash": r["model_weight_hash"],
            "config_fingerprint": r["config_fingerprint"],
            "completed_utc": r["completed_utc"],
            "duration_ms": r["duration_ms"],
            "findings": _summarize_result_findings(r),
            "warnings": r.get("warnings") or [],
            "artifacts": [
                {
                    "role": a.get("role"),
                    "path": a.get("path"),
                    "sha256": a.get("sha256"),
                    "size_bytes": a.get("size_bytes"),
                }
                for a in (r.get("output_artifacts") or [])
            ],
        })

    evidence_entries: List[Dict[str, Any]] = []
    for ev in sess.get("evidence_items") or []:
        eid = ev["evidence_id"]
        ev_res = results_by_ev.get(eid, [])
        m1_latest = next((x for x in ev_res if x["operation"] == "m1_format_check"), None)
        m2_latest = next((x for x in ev_res if x["operation"] == "m2_custody_verify"), None)
        evidence_entries.append({
            "evidence_id": eid,
            "filename": ev.get("filename"),
            "source_path": ev.get("source_path"),
            "sha256": ev.get("sha256"),
            "size_bytes": ev.get("size_bytes"),
            "container": ev.get("container"),
            "video_codec": ev.get("video_codec"),
            "resolution": ev.get("resolution"),
            "fps": ev.get("fps"),
            "nb_frames": ev.get("nb_frames"),
            "provenance_classification": ev.get("provenance_classification"),
            "m1_latest": m1_latest,
            "m2_latest": m2_latest,
            "processing_results": ev_res,
            "annotation_count": sum(1 for a in annotations if a.get("evidence_id") == eid),
        })

    # Collect M10 multi-camera state if initialized for this session
    m10_summary: Dict[str, Any] = {"initialized": False, "cameras": [], "recordings": [], "candidates": [], "reviews": [], "person_bookmarks": []}
    try:
        m10_store = get_workbench_m10_store()
        m10_case = m10_store.get_case(session_id)
        if m10_case is not None:
            cams = m10_store.list_cameras(session_id)
            recs = m10_store.list_recordings(session_id)
            edges = m10_store.list_topology_edges(session_id)
            tracks = m10_store.list_vehicle_tracks(session_id)
            cands = m10_store.list_candidates(session_id)
            reviews = m10_store.list_review_history(session_id)
            anchors = m10_store.list_sync_anchors(session_id)
            bookmarks = m10_store.list_person_bookmarks(session_id)
            tl = build_cross_camera_timeline(session_id, cams, tracks, cands, anchors, bookmarks)
            m10_summary = {
                "initialized": True,
                "active_profile": m10_case.active_profile,
                "active_model_id": m10_case.active_model_id,
                "biometric_person_reid_enabled": False,
                "camera_count": len(cams),
                "recording_count": len(recs),
                "topology_edge_count": len(edges),
                "sync_anchor_count": len(anchors),
                "vehicle_track_count": len(tracks),
                "candidate_count": len(cands),
                "timeline_counts": tl.get("counts") or {},
                "cameras": [
                    {
                        "camera_id": c.camera_id,
                        "name": c.name,
                        "location_label": c.location_label,
                        "clock_mode": c.clock_config.mode,
                        "offset_seconds": c.clock_config.offset_seconds,
                        "drift_rate_ppm": c.clock_config.drift_rate_ppm,
                    }
                    for c in cams
                ],
                "candidates": [
                    {
                        "candidate_id": c.candidate_id,
                        "rank": c.rank,
                        "query": f"{c.query_camera_name} (#{c.query_local_track_id})",
                        "target": f"{c.target_camera_name} (#{c.target_local_track_id})",
                        "raw_similarity": c.score.raw_appearance_similarity,
                        "norm_similarity": c.score.normalized_appearance_similarity,
                        "temporal_status": c.temporal.status,
                        "plate_match_status": c.score.plate_match_status,
                        "final_rank_score": c.score.final_rank_score,
                        "review_status": c.review_status,
                    }
                    for c in cands
                ],
                "reviews": [rv.model_dump() for rv in reviews],
                "person_bookmarks": [b.model_dump() for b in bookmarks],
            }
    except Exception as exc:
        m10_summary["error"] = str(exc)

    return {
        "schema": "cyberlens.case_summary.v1",
        "report_type": "CYBERLENS_TECHNICAL_CASE_SUMMARY",
        "official_bsa_sec_63_certificate": False,
        "disclaimer": BSA_SEC_63_DISCLAIMER,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "session": {
            "session_id": sess["session_id"],
            "session_name": sess.get("session_name"),
            "case_label": sess.get("case_label"),
            "notes": sess.get("notes"),
            "created_utc": sess.get("created_utc"),
            "evidence_count": len(evidence_entries),
            "result_count": len(all_results),
            "annotation_count": len(annotations),
            "history_entry_count": len(session_history),
        },
        "evidence_items": evidence_entries,
        "m10_multi_camera": m10_summary,
        "annotations": annotations,
        "history": session_history[:100],
        "module_scope_disclosure": {
            "implemented_integrated": ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10"],
            "not_implemented_stubs_only": {
                "M11": "Trust / Uncertainty Validation Plugin Stub (NotImplementedError)",
                "M12": "Official BSA Sec 63 Court Report Plugin Stub (NotImplementedError)",
                "M13": "GPU / Cluster Scale Plugin Stub (NotImplementedError)",
            },
        },
    }


def render_case_summary_markdown(summary: Dict[str, Any]) -> str:
    sess = summary["session"]
    lines: List[str] = [
        f"# CYBERLENS Technical Forensic Case Summary — {sess.get('session_name') or sess['session_id']}",
        "",
        f"> **NOTICE (Not Court-Certified):** {summary['disclaimer']}",
        "",
        "## 1. Case Metadata",
        f"- **Session ID:** `{sess['session_id']}`",
        f"- **Case Label:** {sess.get('case_label') or 'N/A'}",
        f"- **Created (UTC):** {sess.get('created_utc')}",
        f"- **Generated (UTC):** {summary['generated_utc']}",
        f"- **Evidence Clips:** {sess['evidence_count']} | **Processing Results:** {sess['result_count']} | **Frame Annotations:** {sess['annotation_count']}",
        "",
        "## 2. Evidence Items & M1/M2 Custody Status",
    ]
    if not summary["evidence_items"]:
        lines.append("_No evidence clips imported in this session._")
    for ev in summary["evidence_items"]:
        lines.extend([
            f"### {ev['filename']} (`{ev['evidence_id']}`)",
            f"- **Source Path:** `{ev.get('source_path')}`",
            f"- **SHA-256:** `{ev.get('sha256')}`",
            f"- **Stream:** {ev.get('resolution') or '?'} @ {ev.get('fps') or '?'} fps ({ev.get('video_codec') or 'unknown'}, {ev.get('nb_frames') or '?'} frames)",
            f"- **Provenance:** {ev.get('provenance_classification')}",
        ])
        if ev.get("m1_latest"):
            f1 = ev["m1_latest"].get("findings") or {}
            lines.append(f"- **M1 Format Triage:** `{f1.get('verdict', 'UNKNOWN')}` (accepted={f1.get('accepted')})")
        else:
            lines.append("- **M1 Format Triage:** _Not run in this session_")
        if ev.get("m2_latest"):
            f2 = ev["m2_latest"].get("findings") or {}
            lines.append(
                f"- **M2 Custody Bundle Verify:** `{f2.get('verdict', 'UNKNOWN')}` | "
                f"recompute_ok={f2.get('independent_recompute_ok')} | chain_root=`{str(f2.get('chain_root') or '')[:16]}...`"
            )
        else:
            lines.append("- **M2 Custody Bundle Verify:** _Not run in this session_")
        lines.append("")
        if ev["processing_results"]:
            lines.append("| Result | Module / Operation | Status | Model / Determinism | Findings Summary |")
            lines.append("|---|---|---|---|---|")
            for pr in ev["processing_results"]:
                f_str = ", ".join(f"{k}={v}" for k, v in (pr.get("findings") or {}).items()) or "-"
                lines.append(
                    f"| `{pr['version_label']}` | {pr['module']} · {pr['display_name']} | {pr['status']} | "
                    f"`{pr.get('model_id') or '-'}` ({pr['determinism_mode']}) | {f_str} |"
                )
            lines.append("")

    m10 = summary.get("m10_multi_camera") or {}
    lines.append("## 3. M10 Multi-Camera Vehicle Re-ID Summary")
    if m10.get("initialized"):
        lines.append(
            f"- **Cameras:** {m10.get('camera_count', 0)} | **Recordings:** {m10.get('recording_count', 0)} | "
            f"**Vehicle Tracks:** {m10.get('vehicle_track_count', 0)} | **Candidates:** {m10.get('candidate_count', 0)} "
            f"(Person Biometric Re-ID: `DISABLED`)"
        )
        if m10.get("candidates"):
            lines.append("")
            lines.append("| Rank | Candidate ID | Query | Target | Score | Temporal | Plate Check | Review Status |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for c in m10["candidates"]:
                lines.append(
                    f"| #{c['rank']} | `{c['candidate_id']}` | {c['query']} | {c['target']} | "
                    f"{c['final_rank_score']:.3f} | {c['temporal_status']} | {c['plate_match_status']} | **{c['review_status']}** |"
                )
    else:
        lines.append("_M10 multi-camera correlation has not been initialized for this session._")

    lines.extend(["", "## 4. Investigator Frame Annotations"])
    anns = summary.get("annotations") or []
    if anns:
        lines.append("| Time (UTC) | Evidence ID | Frame | Author | Note |")
        lines.append("|---|---|---|---|---|")
        for a in anns:
            lines.append(f"| {a['created_utc']} | `{a['evidence_id']}` | #{a['frame_index']} | {a['author']} | {a['note']} |")
    else:
        lines.append("_No analyst annotations recorded._")

    lines.extend([
        "",
        "## 5. Unimplemented Future Modules Disclosure",
        "- **M11 (Trust / Uncertainty Validation):** Stub only (`NotImplementedError`).",
        "- **M12 (Formal BSA Sec 63 Court Report):** Stub only (`NotImplementedError`).",
        "- **M13 (GPU / Cluster Deployment):** Stub only (`NotImplementedError`).",
    ])
    return "\n".join(lines)


def render_case_summary_html(summary: Dict[str, Any]) -> str:
    esc = html.escape
    sess = summary["session"]
    ev_blocks: List[str] = []
    for ev in summary["evidence_items"]:
        rows_html = []
        for pr in ev["processing_results"]:
            findings_txt = ", ".join(f"{k}={v}" for k, v in (pr.get("findings") or {}).items()) or "-"
            rows_html.append(
                "<tr>"
                f"<td><code>{esc(str(pr['version_label']))}</code></td>"
                f"<td>{esc(str(pr['module']))} · {esc(str(pr['display_name']))}</td>"
                f"<td>{esc(str(pr['status']))}</td>"
                f"<td><code>{esc(str(pr.get('model_id') or '-'))}</code> ({esc(str(pr['determinism_mode']))})</td>"
                f"<td>{esc(findings_txt)}</td>"
                "</tr>"
            )
        m1_txt = esc(str((ev.get("m1_latest") or {}).get("findings", {}).get("verdict", "NOT RUN")))
        m2_f = (ev.get("m2_latest") or {}).get("findings") or {}
        m2_txt = esc(f"{m2_f.get('verdict', 'NOT RUN')} (recompute_ok={m2_f.get('independent_recompute_ok')})") if m2_f else "NOT RUN"
        ev_blocks.append(
            "<div class='card'>"
            f"<h3>{esc(str(ev.get('filename')))} <code>({esc(str(ev.get('evidence_id')))})</code></h3>"
            f"<p><strong>SHA-256:</strong> <code>{esc(str(ev.get('sha256')))}</code><br>"
            f"<strong>Stream:</strong> {esc(str(ev.get('resolution') or '?'))} @ {esc(str(ev.get('fps') or '?'))} fps · {esc(str(ev.get('video_codec') or 'unknown'))} · {esc(str(ev.get('nb_frames') or '?'))} frames<br>"
            f"<strong>M1 Format Check:</strong> {m1_txt} | <strong>M2 Custody Verify:</strong> {m2_txt}</p>"
            + (
                "<table><thead><tr><th>Version</th><th>Module / Operation</th><th>Status</th><th>Model / Mode</th><th>Findings</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table>"
                if rows_html
                else "<p class='muted'>No processing results stored for this evidence item.</p>"
            )
            + "</div>"
        )

    m10 = summary.get("m10_multi_camera") or {}
    m10_rows = "".join(
        "<tr>"
        f"<td>#{esc(str(c['rank']))}</td>"
        f"<td>{esc(str(c['query']))}</td>"
        f"<td>{esc(str(c['target']))}</td>"
        f"<td>{c['final_rank_score']:.3f}</td>"
        f"<td>{esc(str(c['temporal_status']))}</td>"
        f"<td>{esc(str(c['plate_match_status']))}</td>"
        f"<td><strong>{esc(str(c['review_status']))}</strong></td>"
        "</tr>"
        for c in (m10.get("candidates") or [])
    )
    ann_rows = "".join(
        "<tr>"
        f"<td><code>{esc(str(a['created_utc']))}</code></td>"
        f"<td><code>{esc(str(a['evidence_id']))}</code></td>"
        f"<td>#{esc(str(a['frame_index']))}</td>"
        f"<td>{esc(str(a['author']))}</td>"
        f"<td>{esc(str(a['note']))}</td>"
        "</tr>"
        for a in (summary.get("annotations") or [])
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CyberLens Case Summary — {esc(str(sess.get('session_name') or sess['session_id']))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #121212; color: #ececec; margin: 28px auto; max-width: 1120px; line-height: 1.45; }}
  .banner {{ background: #382414; border: 1px solid #d2aa65; color: #f6dfad; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; font-size: 13px; }}
  .card {{ background: #1c1c1c; border: 1px solid #333; border-radius: 6px; padding: 16px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12.5px; }}
  th, td {{ border: 1px solid #333; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #262626; color: #cfcfcf; }}
  code {{ background: #252525; padding: 1px 5px; border-radius: 3px; font-size: 12px; }}
  .muted {{ color: #9c9c9c; }}
</style>
</head>
<body>
  <h1>CYBERLENS PS-09 — Technical Forensic Case Summary</h1>
  <div class="banner"><strong>IMPORTANT NOTICE:</strong> {esc(summary['disclaimer'])}</div>
  <div class="card">
    <h2>1. Case Overview</h2>
    <p><strong>Session:</strong> {esc(str(sess.get('session_name')))} (<code>{esc(str(sess['session_id']))}</code>)<br>
    <strong>Case Label:</strong> {esc(str(sess.get('case_label') or 'N/A'))} | <strong>Generated (UTC):</strong> {esc(str(summary['generated_utc']))}<br>
    <strong>Evidence Items:</strong> {sess['evidence_count']} | <strong>Stored Results:</strong> {sess['result_count']} | <strong>Frame Annotations:</strong> {sess['annotation_count']}</p>
  </div>
  <h2>2. Evidence Integrity &amp; Single-Clip Processing (M1–M9)</h2>
  {''.join(ev_blocks) if ev_blocks else "<div class='card muted'>No evidence clips imported in this session.</div>"}
  <div class="card">
    <h2>3. M10 Multi-Camera Vehicle Re-Identification</h2>
    <p>Initialized: <strong>{esc(str(bool(m10.get('initialized'))))}</strong> · Cameras: {esc(str(m10.get('camera_count', 0)))} · Vehicle Tracks: {esc(str(m10.get('vehicle_track_count', 0)))} · Candidates: {esc(str(m10.get('candidate_count', 0)))} · Person Re-ID: <strong>DISABLED</strong></p>
    {(f"<table><thead><tr><th>Rank</th><th>Query</th><th>Target</th><th>Score</th><th>Temporal</th><th>Plate</th><th>Review</th></tr></thead><tbody>{m10_rows}</tbody></table>") if m10_rows else "<p class='muted'>No cross-camera vehicle candidates computed.</p>"}
  </div>
  <div class="card">
    <h2>4. Investigator Frame Annotations</h2>
    {(f"<table><thead><tr><th>Timestamp (UTC)</th><th>Evidence</th><th>Frame</th><th>Author</th><th>Note</th></tr></thead><tbody>{ann_rows}</tbody></table>") if ann_rows else "<p class='muted'>No frame annotations recorded.</p>"}
  </div>
  <div class="card">
    <h2>5. Module Scope &amp; M11–M13 Disclosure</h2>
    <p>Implemented &amp; Integrated: <code>M0–M10</code>. Unimplemented Architecture Stubs Only (<code>NotImplementedError</code>): <code>M11</code> (Trust/Uncertainty), <code>M12</code> (BSA Sec 63 Court Certificate), <code>M13</code> (Cluster/GPU Deployment).</p>
  </div>
</body>
</html>"""


def write_and_register_case_summary(session_id: str, fmt: str = "json") -> Dict[str, Any]:
    """Build consolidated case summary, write artifact to workspace/artifacts/case_reports/, and return file metadata."""
    fmt_l = fmt.lower().strip()
    if fmt_l not in ("json", "html", "md", "markdown"):
        raise ValueError(f"Unsupported case summary format '{fmt}'. Use json, md, or html.")

    summary = build_consolidated_case_summary(session_id)
    out_dir = ARTIFACTS_DIR / "case_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_sid = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)[:48] or "session"

    if fmt_l == "json":
        out_path = out_dir / f"{safe_sid}_case_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        media_type = "application/json"
    elif fmt_l in ("md", "markdown"):
        out_path = out_dir / f"{safe_sid}_case_summary.md"
        out_path.write_text(render_case_summary_markdown(summary), encoding="utf-8")
        media_type = "text/markdown"
    else:
        out_path = out_dir / f"{safe_sid}_case_summary.html"
        out_path.write_text(render_case_summary_html(summary), encoding="utf-8")
        media_type = "text/html"

    return {
        "path": out_path,
        "filename": out_path.name,
        "media_type": media_type,
        "sha256": sha256_file(out_path),
        "summary": summary,
    }
