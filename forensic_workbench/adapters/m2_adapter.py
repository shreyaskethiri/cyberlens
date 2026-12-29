"""Isolated M2 Integrity, Cryptographic Verification, and Independent Recompute Adapter."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from forensic_workbench.backend.config import PROJECT_ROOT, WORKSPACE_DIR


os.environ.setdefault("JWT_SECRET", "workbench-readonly-dev-secret-minimum-32-chars")
os.environ.setdefault("TSA_PROVIDER", "SIMULATED")


def generate_and_verify_disposable_bundle(
    video_path: Path,
    *,
    case_id: str = "WB-DEMO-CASE",
    evidence_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a clearly-labelled development custody bundle in workspace/m2_bundles and verify it."""
    from cctv_forensics.m1_ingest.format_probe import probe_video_stream
    from cctv_forensics.m1_ingest.demuxer import demux_and_decode_video
    from cctv_forensics.m2_integrity.chain import build_frame_chain
    from cctv_forensics.m2_integrity.hasher import compute_file_evidence_hashes
    from cctv_forensics.m2_integrity.manifest import EvidenceManifestManager
    from cctv_forensics.m2_integrity.signer import ForensicSigner
    from cctv_forensics.shared.canonical_json import canonical_json_dumps
    from cctv_forensics.shared.config import settings
    from cctv_forensics.verifier.standalone_verifier import verify_bundle

    p = Path(video_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    ev_id = evidence_id or f"WB-M2-{uuid.uuid4().hex[:8].upper()}"
    raw_hashes = compute_file_evidence_hashes(p)
    file_sha256 = raw_hashes["sha256_hash"]
    file_sha3_256 = raw_hashes["sha3_256_hash"]

    probe = probe_video_stream(p)
    demux = demux_and_decode_video(p, retain_frame_pixels=False)
    frames_data = [
        {
            "frame_index": f.frame_index,
            "pts": f.pts,
            "dts": f.dts,
            "packet_size": f.packet_size,
            "packet_offset": f.packet_offset,
            "packet_hash": f.packet_hash,
            "decoded_hash": f.decoded_hash,
        }
        for f in demux
    ]
    stream_params = {
        "codec": probe.get("codec_name"),
        "width": probe.get("width"),
        "height": probe.get("height"),
        "fps": probe.get("fps"),
        "total_frames": probe.get("total_frames"),
        "scan_type": probe.get("scan_type"),
    }
    stream_params_hash = hashlib.sha256(canonical_json_dumps(stream_params).encode("utf-8")).hexdigest()
    chain = build_frame_chain(case_id, file_sha256, stream_params_hash, frames_data)

    for idx, ch in enumerate(chain.chain_hashes):
        frames_data[idx]["chain_hash"] = ch.hex()

    packet_ranges = [
        {
            "frame_index": f["frame_index"],
            "packet_offset": f["packet_offset"],
            "packet_size": f["packet_size"],
            "pts": f["pts"],
            "packet_hash": f["packet_hash"],
        }
        for f in frames_data
    ]

    signer = ForensicSigner()
    unsigned = EvidenceManifestManager.create_manifest_dict(
        evidence_id=ev_id,
        case_id=case_id,
        file_sha256=file_sha256,
        file_sha3_256=file_sha3_256,
        stream_params_hash=stream_params_hash,
        chain_root=chain.chain_root,
        merkle_root=chain.merkle_root,
        total_frames=len(frames_data),
        pinned_decoder=settings.PINNED_DECODER_VERSION,
        retention_policy={"retention_days": 1, "mode": "WORKBENCH_DISPOSABLE_DEMO", "backend": "LOCAL_DEMO"},
        packet_ranges=packet_ranges,
    )
    manifest = EvidenceManifestManager.sign_manifest(unsigned, signer)

    bundle = {
        "manifest": manifest,
        "frames": frames_data,
        "video_path": str(p),
    }

    bundles_dir = WORKSPACE_DIR / "m2_bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    bundle_file = bundles_dir / f"{ev_id}_bundle.json"
    bundle_file.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    fp = manifest.get("signer_fingerprint_sha256")
    verify_res = verify_bundle(bundle, raw_video_path=str(p), trusted_fingerprint=fp)

    recompute_script = PROJECT_ROOT / "scripts" / "independent_packet_recompute.py"
    recompute_out = None
    recompute_cmd_ok = False
    if recompute_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(recompute_script), "--bundle", str(bundle_file), "--video", str(p)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        parsed_recompute: Optional[Dict[str, Any]] = None
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed_recompute = json.loads(proc.stdout.strip())
            except Exception:
                parsed_recompute = None
        recompute_cmd_ok = (
            proc.returncode == 0
            and isinstance(parsed_recompute, dict)
            and parsed_recompute.get("packet_mismatch_count") == 0
            and parsed_recompute.get("first_mismatch") is None
            and int(parsed_recompute.get("packet_ranges_checked", 0)) == len(frames_data)
        )
        recompute_out = {
            "raw_stdout": proc.stdout,
            "raw_stderr": proc.stderr,
            "exit_code": proc.returncode,
            "parsed": parsed_recompute,
        }

    return {
        "bundle_path": str(bundle_file),
        "evidence_id": ev_id,
        "file_hashes": {
            "sha256": file_sha256,
            "sha3_256": file_sha3_256,
            "size_bytes": raw_hashes["file_size_bytes"],
        },
        "chain_root": chain.chain_root,
        "merkle_root": chain.merkle_root,
        "total_frames": len(frames_data),
        "verifier_result": verify_res,
        "independent_recompute": recompute_out,
        "independent_recompute_ok": recompute_cmd_ok,
        "bundle": bundle,
        "custody_disclaimer": "DEVELOPMENT TEST ED25519 KEY & SIMULATED TIMESTAMP — NOT COURT-CERTIFIED OFFICER SIGNATURE",
    }


def verify_existing_bundle(
    bundle_path: str,
    raw_video_path: Optional[str] = None,
    tsa_ca_file: Optional[str] = None,
) -> Dict[str, Any]:
    from cctv_forensics.verifier.standalone_verifier import verify_bundle

    bp = Path(bundle_path)
    if not bp.is_file():
        raise FileNotFoundError(f"Bundle JSON not found: {bundle_path}")
    bundle = json.loads(bp.read_text(encoding="utf-8"))
    manifest = bundle.get("manifest", {})
    res = verify_bundle(
        bundle,
        raw_video_path=raw_video_path,
        trusted_fingerprint=manifest.get("signer_fingerprint_sha256"),
        tsa_ca_file=tsa_ca_file,
    )
    return {
        "bundle_path": str(bp),
        "verifier_result": res,
        "bundle": bundle,
        "custody_disclaimer": "Verification reflects local bundle & supplied trust anchors only.",
    }
