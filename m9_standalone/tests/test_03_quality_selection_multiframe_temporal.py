"""M9 Source Quality Honesty, Candidate Selection, Multi-Frame Outlier Rejection & Scene Reset Tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from m9_standalone.alignment.face_aligner import align_face_crop_5pt
from m9_standalone.detection.face_detector import detect_faces_in_frame
from m9_standalone.frame_selection.selector import select_best_face_observations
from m9_standalone.fusion.multiframe_face import fuse_compatible_face_observations
from m9_standalone.quality.assessment import assess_face_source_quality
from m9_standalone.restoration.helpers import detect_scene_cut_mad, temporal_ema_blend
from m9_standalone.video.io import decode_single_frame, iter_decoded_frames, probe_video
from m9_standalone.video.samples import ensure_sample_videos


def test_insufficient_source_detail_honesty(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    fr_tiny, _, _ = decode_single_frame(samples["cctv_tiny_unrecoverable"], 0)
    tiny_raw, _, _, geom = align_face_crop_5pt(fr_tiny, [306.0, 156.0, 334.0, 190.0], None, aligned_size=512, enable_alignment=False)
    q = assess_face_source_quality(tiny_raw, landmarks=None, validity_coverage=geom.validity_coverage)
    assert q.insufficient_source_detail is True
    assert q.usability_verdict == "INSUFFICIENT_SOURCE_DETAIL"
    assert len(q.rejection_reasons) >= 1


def test_multiframe_fusion_rejects_occluded_outlier(tmp_path: Path):
    samples = {s["sample_id"]: Path(s["path"]) for s in ensure_sample_videos(tmp_path / "samples")}
    meta = probe_video(samples["cctv_face_normal"])
    items = []
    for idx, pu, fr in iter_decoded_frames(samples["cctv_face_normal"], meta, start_frame=0, end_frame=6):
        dets = detect_faces_in_frame(fr, frame_index=idx, pts_us=pu)
        if not dets:
            continue
        rc, al, vm, gm = align_face_crop_5pt(fr, dets[0].bbox_xyxy, dets[0].landmarks, aligned_size=512)
        if idx == 3:
            # Inject large heavy black scarf occlusion over lower face -> must be rejected by MAD / structural corr
            al[220:480, 90:430] = 0
        q = assess_face_source_quality(rc, landmarks=dets[0].landmarks, validity_coverage=gm.validity_coverage)
        items.append({"frame_index": idx, "pts_us": pu, "frame_bgr": fr, "detection": dets[0], "raw_crop": rc, "aligned_img": al, "validity_mask": vm, "geometry": gm, "quality": q})

    sel = select_best_face_observations(items, top_n=7)
    fused = fuse_compatible_face_observations(sel["accepted"], method="robust_weighted")
    assert fused["applied"] is True
    assert fused["accepted_count"] >= 2
    assert fused["rejected_count"] >= 1
    assert any((not c["accepted"]) and c["frame_index"] == 3 for c in fused["contributors"])


def test_temporal_ema_resets_cleanly_on_scene_cut():
    a = np.full((64, 64, 3), 40, dtype=np.uint8)
    b = np.full((64, 64, 3), 210, dtype=np.uint8)
    assert detect_scene_cut_mad(a, b) is True
    res = temporal_ema_blend(a, b, alpha=0.4, is_scene_cut=True)
    assert np.array_equal(res, b)
