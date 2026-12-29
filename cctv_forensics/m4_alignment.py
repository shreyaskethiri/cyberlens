"""Verified M4 alignment and validity-mask handoff for downstream M6 work."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cctv_forensics.m4_video_pipeline import verify_derived_package
from m4_standalone.p4_data import image_sha


def get_alignment(
    package_path: str | Path, frame_ids: list[int], reference: int,
    roi: tuple[int, int, int, int], *, trusted_public_key_pem: str,
    source_path: str | Path, trusted_fingerprint: str,
    source_bundle: dict | None = None,
) -> dict:
    """Return source-bound transforms and ROI masks after full package verification.

    The ROI is x,y,width,height on the derived reference canvas. Rejected
    frames remain in the result with ``eligible_for_fusion=False`` and no
    transform. Each call independently verifies the source and complete
    derivative package; callers should request a batch of frames at once.
    """
    if (type(reference) is not int or type(frame_ids) is not list or not frame_ids
            or len(frame_ids) > 10_000 or any(type(index) is not int for index in frame_ids)
            or len(set(frame_ids)) != len(frame_ids)):
        raise ValueError("Alignment frame indices must be unique integers")
    if (not isinstance(roi, (tuple, list)) or len(roi) != 4
            or any(type(value) is not int for value in roi)):
        raise ValueError("Alignment ROI must contain integer x,y,width,height")
    root = Path(package_path)
    verified = verify_derived_package(
        root, trusted_public_key_pem=trusted_public_key_pem,
        source_bundle=source_bundle, source_path=source_path,
        trusted_fingerprint=trusted_fingerprint,
    )
    report = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "frames.jsonl").read_text(
        encoding="utf-8").splitlines()]
    width, height = report["width"], report["height"]
    x, y, roi_width, roi_height = roi
    if (x < 0 or y < 0 or min(roi_width, roi_height) <= 0
            or x + roi_width > width or y + roi_height > height):
        raise ValueError("Alignment ROI is outside the derived canvas")
    if (not 0 <= reference < len(rows)
            or any(not 0 <= index < len(rows) for index in frame_ids)):
        raise ValueError("Alignment frame index is outside the derived sequence")
    scene = rows[reference]["scene_id"]
    if (rows[reference]["decision"]["decision"] != "REFERENCE"
            or any(rows[index]["scene_id"] != scene for index in frame_ids)):
        raise ValueError("Alignment reference must be the recorded scene reference")
    masks_report = report.get("valid_masks")
    if not masks_report or masks_report.get("file") != "valid_masks.bin":
        raise ValueError("Derived package has no verified validity masks")
    bytes_per_frame = masks_report["bytes_per_frame"]
    records = []
    with (root / "valid_masks.bin").open("rb") as masks:
        for index in frame_ids:
            row = rows[index]
            masks.seek(index * bytes_per_frame)
            packed = masks.read(bytes_per_frame)
            mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8),
                                 count=width * height).reshape(height, width).astype(bool)
            if image_sha(mask) != row["valid_mask_sha256"]:
                raise ValueError("Alignment mask differs from signed frame ledger")
            transform = row["current_to_reference"]
            records.append({
                "frame_index": index, "source_frame_index": row["source_frame_index"],
                "scene_id": scene, "reference_frame_index": reference,
                "current_to_reference": transform,
                "registration_diagnostics": row["registration_diagnostics"],
                "action": row["action"],
                "eligible_for_fusion": row["action"] == "WARPED_ONCE"
                and (index == reference or transform is not None),
                "validity_mask_roi": mask[y:y + roi_height, x:x + roi_width].copy(),
                "output_pts_us": row["output_pts_us"],
            })
    return {"source_verification": verified, "roi": tuple(roi), "records": records,
            "timestamp_verdict": report["timestamp_verdict"]}
