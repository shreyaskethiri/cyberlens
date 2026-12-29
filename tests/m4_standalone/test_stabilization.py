"""Synthetic P6 geometry tests, not evidence of real-video stabilization."""

import numpy as np
import pytest
from m4_standalone.geometry import Homography
from m4_standalone.stabilization import StabilizedFrame,stabilize_static,common_valid_crop


def test_synthetic_common_crop_streaming_intersection_matches_reduce_and_preserves_inputs():
    masks = [np.ones((20, 30), dtype=bool) for _ in range(1000)]
    for mask in masks:
        mask[0, :] = False
        mask[:, 0] = False
    original = [mask.copy() for mask in masks]
    results = tuple(StabilizedFrame(np.zeros((20, 30), np.uint8), mask,
                                    "WARPED_ONCE", None) for mask in masks)
    box, lost = common_valid_crop(results)
    expected = np.logical_and.reduce(masks)
    assert np.array_equal(expected, np.logical_and.reduce(original))
    assert box == (1, 1, 30, 20)
    assert lost == 1 - (29 * 19) / 600
    assert all(np.array_equal(mask, before) for mask, before in zip(masks, original))


def test_synthetic_p6_static_reference_corner_and_jitter_gate():
    rng=np.random.default_rng(4701)
    reference=rng.integers(0,256,(64,80),dtype=np.uint8)
    shifts=[(0,0),(2,1),(-2,-1),(1,-2),(-1,2)]*40
    frames=[np.roll(reference,(dy,dx),(0,1)) for dx,dy in shifts]
    transforms=[Homography([[1,0,-dx],[0,1,-dy],[0,0,1]],f"frame:{i}","frame:0") for i,(dx,dy) in enumerate(shifts)]
    result=stabilize_static(frames,transforms,[True]*len(frames))
    corners=np.array([[0.,0.],[79.,0.],[79.,63.],[0.,63.]])
    errors=[np.sqrt(np.mean(np.sum((t.map_points(corners)-(corners-np.array([dx,dy])))**2,axis=1))) for t,(dx,dy) in zip(transforms,shifts)]
    before=np.std([dx for dx,_ in shifts]); after=np.std([float(t.map_points([40.,30.])[0]+dx) for t,(dx,dy) in zip(transforms,shifts)])
    assert max(errors)<.3
    assert 1-after/before>=.8
    assert all(r.action=="WARPED_ONCE" for r in result)
    box,lost=common_valid_crop(result)
    assert box[2]>box[0] and box[3]>box[1] and 0<lost<1


def test_synthetic_p6_rejected_frame_is_unwarped_and_excluded():
    a=np.arange(400,dtype=np.uint8).reshape(20,20)
    r=stabilize_static([a,a], [Homography(np.eye(3),"frame:0","frame:0"),None],[True,False])
    assert r[1].action=="NO_WARP_EXCLUDE_FUSION" and r[1].transform is None
    assert np.array_equal(r[1].image,a) and not np.shares_memory(r[1].image,a)


def test_synthetic_p6_rejects_wrong_space_and_missing_accepted_transform():
    a=np.zeros((20,20),np.uint8)
    with pytest.raises(ValueError,match="coordinate spaces"):
        stabilize_static([a],[Homography(np.eye(3),"wrong","frame:0")],[True])
    with pytest.raises(ValueError,match="coordinate spaces"):
        stabilize_static([a],[None],[True])


def test_synthetic_p6_multiframe_scene_boundary_fails_closed():
    a = np.arange(400, dtype=np.uint8).reshape(20, 20)
    transforms = [Homography(np.eye(3), f"frame:{i}", "frame:0") for i in range(4)]
    frames = [a, a.copy(), 255-a, 255-a]
    with pytest.raises(ValueError, match="scene boundary"):
        stabilize_static(frames, transforms, [True]*4, scene_ids=[0, 0, 1, 1])
    result = stabilize_static(frames, transforms[:2]+[None, None],
                              [True, True, False, False], scene_ids=[0, 0, 1, 1])
    assert [r.action for r in result] == ["WARPED_ONCE", "WARPED_ONCE",
                                           "NO_WARP_EXCLUDE_FUSION", "NO_WARP_EXCLUDE_FUSION"]
    assert np.array_equal(result[2].image, frames[2])


def test_synthetic_p6_multiframe_registration_temporal_rejection_and_crop():
    from m4_standalone.p4_data import corner_error
    from m4_standalone.p4_pipeline import actual_estimate
    from m4_standalone.p4_reliability import ReliabilityPolicy, decide, measure
    from m4_standalone.renderer import render_reference
    from m4_standalone.temporal import detect_events, scene_ids_from_events
    import cv2

    reference = cv2.GaussianBlur(np.random.default_rng(4702).integers(
        0, 256, (128, 160), dtype=np.uint8), (3, 3), .6)
    forward = [np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])
               for dx, dy in ((4, 3), (-5, 4))]
    transformed = [render_reference(reference, Homography(h, "source", "destination"),
                                    reference.shape).image for h in forward]
    frames = [reference, *transformed, transformed[-1].copy(),
              np.random.default_rng(4703).integers(0, 256, reference.shape, dtype=np.uint8)]
    events = detect_events(frames, [0., .04, .08, .12, .16], nominal_interval=.04)
    assert any(e.kind == "duplicate" and e.current == 3 for e in events)
    assert any(e.kind == "scene_cut" and e.current == 4 for e in events)
    scene_ids = scene_ids_from_events(len(frames), events)
    assert scene_ids == (0, 0, 0, 0, 1)
    policy = ReliabilityPolicy(.75, .5, .25, .85)
    transforms = [Homography(np.eye(3), "frame:0", "frame:0")]
    errors = []
    for i, truth in enumerate(forward, start=1):
        case = {"source": reference, "destination": frames[i], "seed": 2}
        estimate, matches = actual_estimate(case)
        raw = measure(estimate, matches, reference, frames[i],
                      source_space="source", destination_space="destination")
        assert decide(raw, policy)["decision"] == "RELIABLE"
        inverse = np.linalg.inv(estimate.homography.matrix)
        error = corner_error(inverse, np.linalg.inv(truth), reference.shape)
        errors.append(error)
        transforms.append(Homography(inverse, f"frame:{i}", "frame:0"))
    result = stabilize_static(frames, transforms + [None, None],
                              [True, True, True, False, False],
                              scene_ids=scene_ids)
    assert max(errors) < .3
    assert [r.action for r in result] == ["WARPED_ONCE"]*3 + ["NO_WARP_EXCLUDE_FUSION"]*2
    assert np.array_equal(result[3].image, frames[3])
    assert np.array_equal(result[4].image, frames[4])
    box, lost = common_valid_crop(result)
    assert box[2] > box[0] and box[3] > box[1] and 0 < lost < 1
