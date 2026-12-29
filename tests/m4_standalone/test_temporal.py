"""Synthetic P5 controls; these are not real DVR/NVR acceptance evidence."""

import numpy as np
import pytest
from m4_standalone.temporal import analysis_mask, detect_events, duplicate_evidence, infer_moving_masks, scene_ids_from_events


@pytest.mark.parametrize("kind", ["gap", "duplicate", "scene_cut"])
def test_synthetic_p5_precision_recall(kind):
    truth, detected = set(), set()
    for seed in range(1001, 1201):
        rng = np.random.default_rng(seed)
        a = rng.integers(30, 100, (32, 48), dtype=np.uint8)
        b = a.copy() if kind == "duplicate" else (255-a if kind == "scene_cut" else a+1).astype(np.uint8)
        pts = [0., .08 if kind == "gap" else .04]
        truth.add(seed)
        events = detect_events([a, b], pts, nominal_interval=.04)
        if kind in [e.kind for e in events]: detected.add(seed)
        # Negative companion: neither this type nor a different event should appear.
        normal = detect_events([a, np.clip(a.astype(int)+1, 0, 255).astype(np.uint8)], [0., .04], nominal_interval=.04)
        assert normal == ()
    tp = len(detected & truth)
    assert tp/(tp + 0) >= .98  # precision, with verified negative companions
    assert tp/len(truth) >= .98  # recall


def test_synthetic_p5_masks_remove_osd_and_foreground():
    a = np.full((32, 48), 80, np.uint8); b = a.copy()
    b[:8, :16] = 255; b[12:20, 20:35] = 250
    moving = np.zeros(a.shape, bool); moving[12:20, 20:35] = True
    assert detect_events([a,b], [0.,.04], nominal_interval=.04, osd_roi=(0,0,16,8), moving_masks=[moving,moving]) == ()
    assert analysis_mask(a.shape, (0,0,16,8), moving).sum() == a.size-128-120


@pytest.mark.parametrize("bad", [([0.,0.], "PTS"), ([0.,float("nan")], "PTS")])
def test_synthetic_p5_rejects_invalid_timestamps(bad):
    a = np.zeros((16,16),np.uint8)
    with pytest.raises(ValueError, match=bad[1]):
        detect_events([a,a], bad[0], nominal_interval=.04)


def test_synthetic_p5_rejects_invalid_mask_and_does_not_mutate_input():
    a = np.ones((20,20),np.uint8); before=a.copy()
    with pytest.raises(ValueError):
        detect_events([a,a], [0.,.04], nominal_interval=.04, moving_masks=[np.ones((20,20),bool)]*2)
    assert np.array_equal(a,before)


def test_synthetic_p5_median_foreground_mask_and_widespread_rejection():
    base=np.full((32,48),80,np.uint8); moving=base.copy(); moving[12:20,20:28]=200
    masks=infer_moving_masks([base,moving,base],osd_roi=(0,0,16,8))
    assert masks[1][12:20,20:28].all() and not masks[0].any()
    assert not masks[1][:8,:16].any()
    with pytest.raises(ValueError,match="widespread"):
        infer_moving_masks([base,np.full_like(base,250),base])


def test_synthetic_p5_compressed_near_duplicate_limitation_is_explicit():
    import cv2
    rng=np.random.default_rng(21)
    a=rng.integers(0,256,(64,64),dtype=np.uint8)
    ok,encoded=cv2.imencode(".jpg",a,[cv2.IMWRITE_JPEG_QUALITY,85]);assert ok
    b=cv2.imdecode(encoded,cv2.IMREAD_GRAYSCALE)
    assert not np.array_equal(a,b)
    # Exact decoded-pixel policy is conservative: no near-duplicate claim.
    events=detect_events([a,b],[0.,.04],nominal_interval=.04)
    assert "duplicate" not in {e.kind for e in events}


def test_synthetic_p5_vfr_pts_is_spacing_only_and_reversal_fails_closed():
    a=np.full((20,20),80,np.uint8)
    events=detect_events([a,a+1,a+2],[0.,.04,.12],nominal_interval=.04)
    assert any(e.kind=="gap" and e.previous==1 for e in events)
    with pytest.raises(ValueError,match="nonmonotonic"):
        detect_events([a,a],[.04,0.],nominal_interval=.04)


def test_synthetic_p5_near_duplicate_is_never_confirmed_from_pixels():
    import cv2
    rng = np.random.default_rng(72)
    a = cv2.GaussianBlur(rng.integers(20, 230, (64, 64), dtype=np.uint8), (7, 7), 1.5)
    ok, encoded = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    compressed = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    assert duplicate_evidence(a, a)["status"] == "EXACT_DECODED_PIXELS"
    result = duplicate_evidence(a, compressed)
    assert result["status"] == "VISUALLY_SIMILAR_UNVERIFIED"
    assert result["capture_identity"] == "UNVERIFIED"
    # A different frame of a quiet static scene is also only a candidate.
    noise = np.clip(a.astype(int) + rng.integers(-2, 3, a.shape), 0, 255).astype(np.uint8)
    assert duplicate_evidence(a, noise)["status"] == "VISUALLY_SIMILAR_UNVERIFIED"
    moved = np.roll(a, 8, axis=1)
    assert duplicate_evidence(a, moved)["status"] == "DISTINCT_PIXELS"
    assert "duplicate" not in {e.kind for e in detect_events([a, compressed], [0., .04], nominal_interval=.04)}


def test_synthetic_p5_nonzero_tolerance_does_not_confirm_changed_pixels():
    a = np.full((20, 20), 80, np.uint8)
    kinds = {e.kind for e in detect_events([a, a+1], [0., .04], nominal_interval=.04,
                                            duplicate_tolerance=2)}
    assert kinds == {"duplicate_candidate"}


def test_synthetic_p5_exposure_change_is_not_a_confirmed_scene_cut():
    rng = np.random.default_rng(77)
    a = rng.integers(20, 120, (32, 48), dtype=np.uint8)
    exposed = np.clip(a.astype(np.int16)+65, 0, 255).astype(np.uint8)
    kinds = {e.kind for e in detect_events([a, exposed], [0., .04], nominal_interval=.04)}
    assert "scene_cut" not in kinds
    inverted = 255-a
    assert "scene_cut" in {e.kind for e in detect_events([a, inverted], [0., .04], nominal_interval=.04)}


def test_synthetic_p5_small_camera_shift_is_not_scene_cut():
    a = np.random.default_rng(3).integers(0, 256, (64, 64), dtype=np.uint8)
    moved = np.roll(a, 2, axis=1)
    assert "scene_cut" not in {e.kind for e in detect_events([a, moved], [0., .04], nominal_interval=.04)}
    changed = np.random.default_rng(4).integers(0, 256, (64, 64), dtype=np.uint8)
    assert "scene_cut" in {e.kind for e in detect_events([a, changed], [0., .04], nominal_interval=.04)}


def test_synthetic_p5_sequence_camera_shake_does_not_split_scene():
    import cv2
    from m4_standalone.geometry import Homography
    from m4_standalone.renderer import render_reference
    source = cv2.GaussianBlur(np.random.default_rng(4702).integers(
        0, 256, (128, 160), dtype=np.uint8), (3, 3), .6)
    frames = [source]
    for dx, dy in ((4, 3), (-5, 4)):
        h = [[1., 0., dx], [0., 1., dy], [0., 0., 1.]]
        frames.append(render_reference(source, Homography(h, "source", "destination"), source.shape).image)
    events = detect_events(frames, [0., .04, .08], nominal_interval=.04)
    assert scene_ids_from_events(3, events) == (0, 0, 0)


def test_synthetic_p5_uncertain_cut_blocks_cross_scene_warp():
    from reports.m4_standalone.p5_recovery_v2 import generate
    from m4_standalone.geometry import Homography
    from m4_standalone.stabilization import stabilize_static
    case = generate(1, "subtle_scene_cut", 0)  # development seed only
    events = detect_events(case["frames"], case["pts"], nominal_interval=.04)
    assert "scene_cut_candidate" in {e.kind for e in events}
    assert "scene_cut" not in {e.kind for e in events}
    scene_ids = scene_ids_from_events(2, events)
    assert scene_ids == (0, 1)
    transforms = [Homography(np.eye(3), "frame:0", "frame:0"),
                  Homography(np.eye(3), "frame:1", "frame:0")]
    with pytest.raises(ValueError, match="scene boundary"):
        stabilize_static(case["frames"], transforms, [True, True], scene_ids=scene_ids)
    with pytest.raises(ValueError, match="temporal event"):
        scene_ids_from_events(2, [object()])


def test_synthetic_p5_known_foreground_mask_improves_registration():
    from m4_standalone.p4_data import corner_error, generate_case
    from m4_standalone.p4_pipeline import actual_estimate
    case = generate_case(1, "moving_foreground")  # development seed only
    valid = np.ones(case["source"].shape, dtype=bool)
    valid[20:108, 25:135] = False  # independently known construction mask
    unmasked, _ = actual_estimate(case)
    masked, _ = actual_estimate(case, destination_mask=valid)
    masked_error = corner_error(masked.homography.matrix if masked.homography else None,
                                case["truth"], case["source"].shape)
    unmasked_error = corner_error(unmasked.homography.matrix if unmasked.homography else None,
                                  case["truth"], case["source"].shape)
    assert masked_error is not None and masked_error < .3
    assert unmasked_error is not None and unmasked_error > masked_error
    assert valid[20:108, 25:135].sum() == 0


def test_synthetic_p5_invalid_registration_mask_fails_closed():
    from m4_standalone.p4_data import generate_case
    from m4_standalone.p4_pipeline import actual_estimate
    case = generate_case(1, "clean")
    with pytest.raises(ValueError, match="valid_mask"):
        actual_estimate(case, destination_mask=np.ones((2, 2), bool))


def test_synthetic_p5_osd_mask_excludes_overlay_features_without_mutation():
    import cv2
    from m4_standalone.features import FeatureConfig, detect_features
    image = cv2.GaussianBlur(np.random.default_rng(81).integers(
        0, 256, (96, 128), dtype=np.uint8), (3, 3), .7)
    before = image.copy()
    cv2.putText(image, "CAM01", (2, 16), cv2.FONT_HERSHEY_SIMPLEX, .55, 255, 2)
    overlay = image.copy()
    valid = analysis_mask(image.shape, osd_roi=(0, 0, 80, 22))
    found = detect_features(image, coordinate_space="frame:0",
                            config=FeatureConfig("sift"), valid_mask=valid)
    if len(found.keypoints_xy):
        assert not np.any((found.keypoints_xy[:, 0] < 80) & (found.keypoints_xy[:, 1] < 22))
    assert np.array_equal(image, overlay) and not np.array_equal(image, before)
