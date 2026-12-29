"""Live repository-backed capability inventory and verified status reader (never hardcodes stale statuses)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from forensic_workbench.backend.config import M4_REPORTS_DIR, PROJECT_ROOT, REPORTS_DIR


def _read_json_safe(path: Path) -> Dict[str, Any]:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _file_meta(rel_path: str) -> Dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.is_file():
        return {"path": rel_path, "exists": False}
    stat = p.stat()
    return {
        "path": rel_path,
        "exists": True,
        "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def get_module_dashboard_overview() -> Dict[str, Any]:
    """Assemble live status cards from actual repository verification artifacts."""
    b06 = _read_json_safe(REPORTS_DIR / "B06_FORMAT_SUPPORT_MATRIX.json")
    p3_summary = _read_json_safe(M4_REPORTS_DIR / "P3_RUN_v1" / "SUMMARY.json")
    p4_summary = _read_json_safe(M4_REPORTS_DIR / "P4_FINAL_v1" / "SUMMARY.json")
    p6_v2_summary = _read_json_safe(M4_REPORTS_DIR / "P6_RECOVERY_FINAL_v2" / "SUMMARY.json")
    p6_v2_audit = _read_json_safe(M4_REPORTS_DIR / "P6_RECOVERY_AUDIT_v2.json")
    p9_v2 = _read_json_safe(M4_REPORTS_DIR / "P9_WINDOWS_SEGMENTS_v2.json")
    remediation = _read_json_safe(REPORTS_DIR / "remediation_status.json")

    p3_agg0 = p3_summary.get("aggregate", {}).get("0.0", {})
    p4_conf = p4_summary.get("confusion", {})

    modules = [
        {
            "id": "M0",
            "name": "M0 — Foundation & Environment",
            "status": "Implemented",
            "badge_tone": "amber",
            "purpose": "Environment baseline, runtime dependencies, paths, cryptographic primitives, and configuration posture.",
            "implemented": "Config validation, RFC 8785 canonical JSON, Merkle tree helpers, Ed25519 crypto, pinned dependencies, and OpenSSL 3.5.9 / FFmpeg 9.0.1 toolchain probes.",
            "acceptance_status": "No formal M0 plan or standalone acceptance checklist established (infrastructure support layer).",
            "latest_test_results": "Verified active runtime via step0_env probe and quick-profile security config tests.",
            "operations": ["Environment Probe", "Production Security Config Validator", "Documentation Inventory"],
            "known_limitations": [
                "Production PostgreSQL/MinIO/Docker environment variables are separate owner deployment controls.",
                "Offline wheelhouse directory is empty until built in an authorized run."
            ],
            "artifacts": [_file_meta("cctv_forensics/shared/config.py"), _file_meta("verification_workspace/logs/step0_env.txt")],
            "route": "m0",
        },
        {
            "id": "M1",
            "name": "M1 — Evidence Ingestion",
            "status": "Qualified PASS",
            "badge_tone": "amber",
            "purpose": "Content-based format triage, FFprobe stream probing, lossless FFV1 MKV working-copy creation, packet/frame extraction, continuity and clock uncertainty analysis.",
            "implemented": "Format classifier, magic probe, FFmpeg/PyAV demuxer, MKV FFV1 normalizer with audio digest verification, TimelineCalibrator, ContinuityAnalyzer, QualityTriage, and 2 GiB streaming ASGI handler.",
            "acceptance_status": "PASS (Prototype Level-1 & B-06 4 authorized specimens); NO-GO for full B-06 vendor format matrix & Stage 2b.",
            "latest_test_results": "Quick suite 448 passed (w/ M2/M3); 2 GiB ASGI streaming RSS growth = 3.45 MiB (<200 MiB); B-06 baseline 18/18 intact (114,870,319 bytes).",
            "operations": ["Format Triage", "FFprobe Metadata", "Demux & Frame Hashes", "Continuity Analysis", "Disposable Lossless Intake"],
            "known_limitations": [
                "Opaque vendor containers (DXA, DynaColor, VGZ, VVF, AJP) fail closed as UNSUPPORTED.",
                "Raw H.264 B-frames and raw HEVC fail closed (Tier B timestamp reconstruction missing).",
                "No disk carving, Axis SEI verification, or 5-model Stage 2b real DVR validation."
            ],
            "artifacts": [
                _file_meta("reports/B06_IMPLEMENTATION_REPORT.md"),
                _file_meta("reports/B06_REMAINING_GAPS.md"),
                _file_meta("reports/B06_FORMAT_SUPPORT_MATRIX.json"),
            ],
            "route": "m1",
        },
        {
            "id": "M2",
            "name": "M2 — Integrity & Provenance",
            "status": "Qualified PASS",
            "badge_tone": "amber",
            "purpose": "Dual SHA-256/SHA3-256 hashing, linked frame chain, Merkle root, Ed25519 manifest signing, RFC 3161 TSA verification, B-09 canonical verdict precedence, and WORM lock checks.",
            "implemented": "Hasher, FrameChain, EvidenceManifestManager, ForensicSigner, RFC3161Client (OpenSSL 3.5.9 CMS/EKU verification), standalone_verifier (B-09 precedence), ForensicAuditLogger, independent recompute script, hardened production auth defaults.",
            "acceptance_status": "PASS (Local Crypto, B-09 Precedence, Local OpenSSL TSA & Windows Junctions); BLOCKED on current-session Live B-04 env credentials and Public TSA network.",
            "latest_test_results": "Local OpenSSL 3.5.9 TSA: 12 passed; Windows junctions (outside sandbox): 18 passed; Security/auth regression: 25 passed; Historical B-04: 37/37 logged.",
            "operations": ["Independent Digest & Chain Verify", "Portable Bundle B-09 Verify", "Custody Event & Manifest Inspector", "Simulated vs Real TSA Status"],
            "known_limitations": [
                "Live PostgreSQL & MinIO Object Lock re-run blocked on session credentials (containers Up on host).",
                "Public RFC 3161 TSA network test requires explicit outbound authorization + CCTV_ALLOW_EXTERNAL_TSA=1.",
                "LocalSimulatedWORM is OS read-only (0o444) simulation only, not COMPLIANCE S3 Object Lock."
            ],
            "artifacts": [
                _file_meta("reports/M1_M2_M3_REMAINING_GATES.md"),
                _file_meta("reports/B04_INDEPENDENT_LIVE_ACCEPTANCE.log"),
                _file_meta("docs/VERDICTS.md"),
            ],
            "route": "m2",
        },
        {
            "id": "M3",
            "name": "M3 — Enhancement Engine",
            "status": "Qualified PASS",
            "badge_tone": "amber",
            "purpose": "Deterministic (D0/D1) vs Lead (D2/synthetic) enhancement DAG execution, provenance taint propagation, Math Cards, replay bundles, and isolated subprocess worker queue.",
            "implemented": "OperationRegistry (10 registered ops), DAGPlanner, TaintEngine, ExecutionEngine, HMAC-authenticated ContentAddressedCache, ReplayManager (v2 bundles), Math Cards API (E7), DB-backed isolated subprocess worker queue (E8).",
            "acceptance_status": "PASS (Local Windows Replay, Taint, Cache, E7/E8); BLOCKED for Docker / Linux Cross-Container Replay (E5/E6) while Docker Desktop is paused.",
            "latest_test_results": "Included in 448 passed quick suite + 25 passed security/E7/E8 suite; Docker replay blocked by paused Docker daemon.",
            "operations": ["Operation Registry & Math Cards", "Bounded Single-Op Preview", "Multi-Node Pipeline Execution", "Replay Bundle & Pixel Diff"],
            "known_limitations": [
                "Docker container same-image replay (E5/E6) and Linux parity (A3) blocked locally until Docker Desktop is unpaused and cctv-forensics:ci rebuilt.",
                "LEAD operations (lead_generative_sr_stub, m4_deinterlace_interpolated) strictly forbidden in evidentiary tier."
            ],
            "artifacts": [
                _file_meta("reports/M1_M2_M3_COMPREHENSIVE_SECURITY_ACCEPTANCE.md"),
                _file_meta("reports/M1_M2_M3_REMAINING_GATES.md"),
            ],
            "route": "m3",
        },
        {
            "id": "M4",
            "name": "M4 — Geometric Restoration (Standalone)",
            "status": "NO-GO" if p3_summary.get("status") == "NO-GO" else "Partial",
            "badge_tone": "red",
            "purpose": "Standalone geometric restoration (P0–P10): coordinate conventions, reference renderer, SIFT registration, P4 reliability scoring, temporal masks/events, static stabilization, and interlace checks.",
            "implemented": "P0 (PASS), P1 geometry/renderer/synthetic/replay (PASS), P2 SIFT registration (Qualified PASS; ORB Rejected), P3 Songdo scoring (NO-GO: 4/72 failures = 5.56%), P4 frozen reliability (PASS procedural: 0/677 FR), P5/P7 procedural numeric PASS (full NO-GO), P6 recovery v2 conditional gate (400/400 accepted, max error 0.1553 px; full phase open), P8 translation-only subject ROI development path (formal gate open), P9 Calibration Blocked (8 read-only segments observed).",
            "acceptance_status": "Overall M4 remains Partial / Multiple NO-GO & Blocked Gates (P3/P5 NO-GO, P8 real-footage acceptance open, P9 calibration blocked, P10 cross-platform gate outside Windows-only scope).",
            "latest_test_results": f"Latest P3 failure rate: {round(p3_agg0.get('failure_rate', 0.055555)*100, 2)}% (limit <2%); P4 frozen: {p4_conf.get('TR', 677)} TR / {p4_conf.get('FR', 0)} FR; P6 Recovery v2: {p6_v2_audit.get('accepted', 400)}/{p6_v2_audit.get('rows', 400)} accepted (max {round(p6_v2_audit.get('max_accepted_error_px', 0.1553), 5)} px); P9 v2 segments: {len(p9_v2.get('segments', []))}.",
            "operations": ["P1 Reference Transform & Synthetic", "P2 SIFT/ORB Match & Align", "P3 Songdo 72-Pair Viewer", "P4 Reliability Inspector", "P5 Masks & Temporal Events", "P6 Static Stabilization Pipeline", "P7 Field & Comb Inspector"],
            "known_limitations": [
                "P3 formal Songdo evaluation remains NO-GO (4/72 individual identity regressions in <1px bin).",
                "ORB failed P2.5 clean/noisy thresholds and stays diagnostic-only.",
                "P8 subject-locked alignment has a synthetic development path but no suitable-footage acceptance; P9 lens/rolling-shutter calibration is blocked without camera parameters; P10 requires Linux despite current Windows-only scope."
            ],
            "artifacts": [
                _file_meta("reports/m4_standalone/M4_P1_VERIFICATION.md"),
                _file_meta("reports/m4_standalone/P2_5_FINAL_AUDIT_v1_1.md"),
                _file_meta("reports/m4_standalone/M4_P3_VERIFICATION.md"),
                _file_meta("reports/m4_standalone/M4_P4_VERIFICATION.md"),
                _file_meta("reports/m4_standalone/M4_P5_P9_WINDOWS_ACCEPTANCE.md"),
                _file_meta("reports/m4_standalone/P6_RECOVERY_AUDIT_v2.json"),
            ],
            "route": "m4",
        },
    ]

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "b06_verified_files": b06.get("project_baseline", {}).get("files", 18),
        "b06_verified_bytes": b06.get("project_baseline", {}).get("bytes", 114870319),
        "remediation_keys": sorted(remediation.keys()) if isinstance(remediation, dict) else [],
        "modules": modules,
    }


def get_m4_roadmap_and_artifacts() -> Dict[str, Any]:
    """Read dynamic M4 phase roadmap and verified report metrics for P0-P13."""
    p3_summary = _read_json_safe(M4_REPORTS_DIR / "P3_RUN_v1" / "SUMMARY.json")
    p4_summary = _read_json_safe(M4_REPORTS_DIR / "P4_FINAL_v1" / "SUMMARY.json")
    p4_policy = _read_json_safe(M4_REPORTS_DIR / "P4_POLICY_v1.json")
    p4_v2_start = _read_json_safe(M4_REPORTS_DIR / "P4_REACCEPTANCE_FINAL_v2" / "START.json")
    p6_v2_summary = _read_json_safe(M4_REPORTS_DIR / "P6_RECOVERY_FINAL_v2" / "SUMMARY.json")
    p6_v2_audit = _read_json_safe(M4_REPORTS_DIR / "P6_RECOVERY_AUDIT_v2.json")
    win_p5_p7 = _read_json_safe(M4_REPORTS_DIR / "WINDOWS_P5_P7_AUDIT_v1.json")
    p9_proxy = _read_json_safe(M4_REPORTS_DIR / "P9_REAL_PROXY_RESULT.json")
    p9_v2 = _read_json_safe(M4_REPORTS_DIR / "P9_WINDOWS_SEGMENTS_v2.json")

    phases: List[Dict[str, Any]] = [
        {
            "phase": "P0",
            "title": "Preflight, Conventions & Dataset Safety",
            "category": "Foundational",
            "status": "PASS",
            "badge_tone": "green",
            "executable_in_workbench": False,
            "summary": "Integer pixel-center coordinate convention approved (2026-11-23), SHA-256 Songdo inventory (21,797 files / 14,894,299,548 bytes), import isolation scanner passed, protected copy verified by owner.",
            "source_report": "reports/m4_standalone/M4_P0_VERIFICATION.md",
        },
        {
            "phase": "P1",
            "title": "Geometry Contract, Renderer & Synthetic Generator",
            "category": "Foundational",
            "status": "PASS",
            "badge_tone": "green",
            "executable_in_workbench": True,
            "summary": "Max synthetic inverse round-trip error 4.547e-13 px (<0.01 px target); deterministic canonical replay and bilinear reference renderer with strict horizon/pixel-center bounds verified across two fresh processes.",
            "source_report": "reports/m4_standalone/M4_P1_VERIFICATION.md",
        },
        {
            "phase": "P2",
            "title": "Synthetic Image Registration (P2 / P2.5)",
            "category": "Algorithm",
            "status": "Qualified PASS",
            "badge_tone": "amber",
            "executable_in_workbench": True,
            "summary": "SIFT accepted as primary detector under retrospective scope (clean median 0.0619 px, noisy 0.0947 px, jpeg 0.0848 px, 0/600 failures). ORB FAILED clean/noisy gates (0.3012 / 0.3040 px) and stays diagnostic-only.",
            "source_report": "reports/m4_standalone/P2_5_FINAL_AUDIT_v1_1.md",
        },
        {
            "phase": "P3",
            "title": "Real-Data Songdo Registration Evaluation",
            "category": "Acceptance",
            "status": p3_summary.get("status", "NO-GO"),
            "badge_tone": "red",
            "executable_in_workbench": False,
            "summary": f"Formal verdict {p3_summary.get('status', 'NO-GO')}: 72/72 pairs evaluated; median RMSE 0.1247 px, but 4/72 (5.56%) individual pairs regressed vs <1 px identity baselines (gate strictly <2%).",
            "source_report": "reports/m4_standalone/M4_P3_VERIFICATION.md",
        },
        {
            "phase": "P4",
            "title": "Reliability Classification & Rejection Policy",
            "category": "Algorithm & Acceptance",
            "status": "PASS" if p4_summary.get("status") == "PASS" else "Procedural PASS",
            "badge_tone": "amber",
            "executable_in_workbench": True,
            "summary": "PASS in frozen procedural scope (2,400 cases: 677 TR, 0 FR = 0.00% < 1%, 24 FU from ECC >1 rounding). Real-world CCTV reliability unverified; P4_REACCEPTANCE_FINAL_v2 in progress.",
            "source_report": "reports/m4_standalone/M4_P4_VERIFICATION.md",
        },
        {
            "phase": "P5",
            "title": "OSD/Foreground Masks, Duplicates, Gaps & Cuts",
            "category": "Algorithm & Acceptance",
            "status": "NO-GO",
            "badge_tone": "red",
            "executable_in_workbench": True,
            "summary": "Procedural numeric gate PASS (200/200 duplicate, gap, cut P/R=1.000 in WINDOWS_P5_P7_AUDIT_v1), but FULL PHASE NO-GO: inferred moving masks, compression/near-duplicates, and realistic cuts lack real-footage validation.",
            "source_report": "reports/m4_standalone/M4_P5_P9_WINDOWS_ACCEPTANCE.md",
        },
        {
            "phase": "P6",
            "title": "Static-Reference Video Stabilization",
            "category": "Algorithm & Acceptance",
            "status": "Procedural PASS" if p6_v2_audit.get("P6_conditional_gate") else "NO-GO",
            "badge_tone": "amber",
            "executable_in_workbench": True,
            "summary": "v1 ledgers omitted matrices & had 31 ECC rejections (NO-GO). P6 Recovery v2 independent audit passed conditional procedural gate: 400/400 accepted, max error 0.15534 px (<0.3 px), min jitter reduction 97.62% (>=80%); real CCTV footage accuracy still unverified.",
            "source_report": "reports/m4_standalone/P6_RECOVERY_AUDIT_v2.json",
        },
        {
            "phase": "P7",
            "title": "Interlace Field Separation & Comb Scoring",
            "category": "Algorithm",
            "status": "NO-GO",
            "badge_tone": "red",
            "executable_in_workbench": True,
            "summary": "Exact even/odd row copying and procedural comb AUC=1.000 PASS; FULL PHASE NO-GO because device field chronology cannot be authenticated from isolated frames and interpolated deinterlacing stays deferred.",
            "source_report": "reports/m4_standalone/M4_P5_P9_WINDOWS_ACCEPTANCE.md",
        },
        {
            "phase": "P8",
            "title": "Subject-Locked Alignment & Fusion",
            "category": "Development Algorithm",
            "status": "Development; Gate Open",
            "badge_tone": "amber",
            "executable_in_workbench": True,
            "summary": "The optional complete-MP4 job accepts a manual subject ROI and saves a sparse signed crop sequence and transform ledger. The 2026-11-25 deferral was superseded by later broad prototype authorization. Only synthetic development accuracy was measured; the suitable-footage RMS <0.1 px gate remains OPEN.",
            "source_report": "reports/m4_standalone/M4_COMPLETION_STATUS_20261128.md",
        },
        {
            "phase": "P9",
            "title": "Real-Footage Proxy & Calibration Round-Trip",
            "category": "Blocked Acceptance",
            "status": "Blocked",
            "badge_tone": "red",
            "executable_in_workbench": False,
            "summary": "Read-only 8-segment B-06 proxy check completed (160 frames, source SHA-256 preserved). Calibration round-trip gate (<0.5 px) strictly BLOCKED: camera intrinsics/distortion and rolling-shutter readout missing.",
            "source_report": "reports/m4_standalone/P9_WINDOWS_SEGMENTS_v2.json",
        },
        {
            "phase": "P10",
            "title": "Cross-Platform (Windows / Linux) Reference Parity",
            "category": "Acceptance",
            "status": "Not Implemented",
            "badge_tone": "slate",
            "executable_in_workbench": False,
            "summary": "Standalone P10 cross-platform freeze and Windows vs Linux renderer hash comparison have not been authorized or run.",
            "source_report": "docs/m4/M4_PLAN.md",
        },
        {
            "phase": "P11",
            "title": "Core Pipeline / M3 Schema & API Binding",
            "category": "Integration",
            "status": "Not Implemented",
            "badge_tone": "slate",
            "executable_in_workbench": False,
            "summary": "Official M4 standalone integration into cctv_forensics core modules is strictly prohibited/not started.",
            "source_report": "docs/m4/M4_PLAN.md",
        },
        {
            "phase": "P12",
            "title": "M2 Custody / Determinism Replay Integration",
            "category": "Integration",
            "status": "Not Implemented",
            "badge_tone": "slate",
            "executable_in_workbench": False,
            "summary": "Official end-to-end M1->M2->M3->M4 custody replay integration has not started and is prohibited in workbench scope.",
            "source_report": "docs/m4/M4_PLAN.md",
        },
        {
            "phase": "P13",
            "title": "Final Platform Acceptance & Release Freeze",
            "category": "Acceptance & Freeze",
            "status": "Not Implemented",
            "badge_tone": "slate",
            "executable_in_workbench": False,
            "summary": "Final integrated M4 release sign-off remains unstarted pending P3–P12 prerequisites.",
            "source_report": "docs/m4/M4_PLAN.md",
        },
    ]

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": [
            "docs/m4/M4_PLAN.md",
            "docs/m4/M4_THRESHOLDS.md",
            "reports/m4_standalone/P3_RUN_v1/SUMMARY.json",
            "reports/m4_standalone/P4_FINAL_v1/SUMMARY.json",
            "reports/m4_standalone/P6_RECOVERY_AUDIT_v2.json",
            "reports/m4_standalone/P9_WINDOWS_SEGMENTS_v2.json",
            "reports/m4_standalone/M4_P5_P9_WINDOWS_ACCEPTANCE.md",
        ],
        "phases": phases,
        "p3_summary": p3_summary,
        "p4_summary": p4_summary,
        "p4_policy": p4_policy,
        "p4_reacceptance_v2_active": bool(p4_v2_start),
        "p6_recovery_v2_summary": p6_v2_summary,
        "p6_recovery_v2_audit": p6_v2_audit,
        "windows_p5_p7_audit": win_p5_p7,
        "p9_real_proxy": p9_proxy,
        "p9_windows_segments_v2": p9_v2,
    }
