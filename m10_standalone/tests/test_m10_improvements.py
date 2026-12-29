"""Regression tests for M10 upgrades: IST time, sync discontinuity detection, M8 track_{id} plate handoff, Indian plate taxonomy, and diverse K-selection."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from m10_standalone.clock.synchronizer import (
    epoch_to_iso,
    epoch_to_ist_iso,
    fit_clock_offset_and_drift,
    format_utc_and_ist,
)
from m10_standalone.core.types import (
    LocalVehicleTrackRecord,
    SyncAnchorRecord,
    VehicleObservationSample,
    VehicleQualityReport,
)
from m10_standalone.ingestion.plate_adapter import (
    attach_m8_plates_to_tracks,
    classify_indian_plate_pattern,
    compare_plate_evidence,
)
from m10_standalone.ingestion.track_adapter import select_diverse_topk_samples


def test_ist_formatting_and_discontinuity_detection():
    t = 1733400000.0
    both = format_utc_and_ist(t)
    assert both["utc_iso"].endswith("Z")
    assert "+05:30" in both["ist_iso"]
    assert epoch_to_ist_iso(None) is None

    # Create 3 anchors where anchor 2 has a 25-second DVR step jump discontinuity
    anchors = [
        SyncAnchorRecord(anchor_id="a1", case_id="c1", camera_id="cam1", recording_id="r1", frame_index=0, recorded_time_s=1000.0, reference_time_s=1002.0),
        SyncAnchorRecord(anchor_id="a2", case_id="c1", camera_id="cam1", recording_id="r1", frame_index=50, recorded_time_s=1050.0, reference_time_s=1052.1),
        SyncAnchorRecord(anchor_id="a3", case_id="c1", camera_id="cam1", recording_id="r1", frame_index=100, recorded_time_s=1100.0, reference_time_s=1127.0),
    ]
    cfg, updated, info = fit_clock_offset_and_drift(anchors)
    assert info["discontinuity_detected"] is True
    assert info["method"] == "robust_median_discontinuity_fallback"
    assert "a3" in info["conflicting_anchor_ids"]
    assert cfg.uncertainty_seconds >= 2.0


def test_m8_track_id_handoff_and_indian_plate_preservation():
    q = VehicleQualityReport(width_px=80, height_px=60, area_px=4800, laplacian_sharpness=80.0, composite_quality_score=0.75, quality_grade="GOOD")
    obs = VehicleObservationSample(observation_id="o1", frame_index=12, bbox_xyxy=[100, 100, 300, 260], raw_crop_path="x.png", quality=q)
    tr = LocalVehicleTrackRecord(global_track_uid="c::cam1::r1::trk_4", case_id="c", camera_id="cam1", recording_id="r1", local_track_id=4, observations=[obs])
    m8_res = {
        "observations": [
            {
                "plate_observation_id": "pl_1",
                "associated_m7_vehicle_track_id": "track_4",
                "status": "READ_PARTIAL",
                "partial_pattern": "MH12?B1234",
                "candidates": [{"text": "MH12AB1234", "pattern_text_with_unknowns": "MH12?B1234", "calibrated_confidence": 0.62}],
            }
        ]
    }
    attached = attach_m8_plates_to_tracks([tr], m8_res)
    assert attached[0].plate is not None
    assert attached[0].plate.status == "READ_PARTIAL"
    assert attached[0].plate.partial_pattern == "MH12?B1234"
    assert classify_indian_plate_pattern("MH12AB1234") == "indian_standard"
    assert classify_indian_plate_pattern("22BH1234AA") == "indian_bh"

    # Never copy plates across cameras when one camera is UNREADABLE
    tr_b = tr.model_copy(update={"plate": tr.plate})
    adj, st, _ = compare_plate_evidence(attached[0].plate, None)
    assert adj is None and st == "INSUFFICIENT_PLATE_EVIDENCE"


def test_diverse_topk_selection_across_track_span():
    q = VehicleQualityReport(width_px=64, height_px=48, area_px=3072, laplacian_sharpness=60.0, composite_quality_score=0.7, quality_grade="GOOD")
    samples = []
    # Cluster high-score frames in early part + one decent frame in middle and end
    for fi, sc in [(0, 0.90), (1, 0.89), (2, 0.88), (25, 0.82), (49, 0.80)]:
        s = VehicleObservationSample(observation_id=f"obs_{fi}", frame_index=fi, bbox_xyxy=[0, 0, 50, 50], raw_crop_path="x.png", quality=q)
        samples.append((sc, s))
    chosen = select_diverse_topk_samples(samples, max_obs=3, start_frame=0, end_frame=49)
    fidxs = sorted(c.frame_index for c in chosen)
    assert len(fidxs) == 3
    assert fidxs == [0, 25, 49]
