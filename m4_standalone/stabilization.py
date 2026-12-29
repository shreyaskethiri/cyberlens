"""Standalone static-reference stabilization; rejected frames remain unwarped."""

from dataclasses import dataclass
import numpy as np
from m4_standalone.geometry import Homography
from m4_standalone.renderer import render_reference


@dataclass(frozen=True)
class StabilizedFrame:
    image: np.ndarray
    valid_mask: np.ndarray
    action: str
    transform: Homography | None


def stabilize_static(frames, transforms, reliable, *, reference_index=0, scene_ids=None):
    """Each accepted transform maps this frame directly to the reference frame.

    No cumulative drift, interpolation across gaps, or second image resample.
    A rejected frame is returned byte-identical and must be excluded from fusion.
    """
    if not frames or len(frames) != len(transforms) or len(frames) != len(reliable):
        raise ValueError("frame/transform/decision count mismatch")
    if type(reference_index) is not int or not 0 <= reference_index < len(frames):
        raise ValueError("invalid reference index")
    images = [np.asarray(f) for f in frames]
    shape = images[reference_index].shape
    if len(shape) not in (2,3) or any(f.shape != shape or f.dtype != np.uint8 for f in images):
        raise ValueError("all frames must share uint8 shape")
    if any(type(flag) is not bool for flag in reliable):
        raise ValueError("reliability flags must be boolean")
    if scene_ids is not None:
        if (len(scene_ids) != len(frames) or
                any(type(v) is not int or v < 0 for v in scene_ids)):
            raise ValueError("invalid scene identifiers")
        if any(ok and scene_ids[i] != scene_ids[reference_index]
               for i, ok in enumerate(reliable)):
            raise ValueError("accepted transform crosses a scene boundary")
    results = []
    for i, (image, transform, accepted) in enumerate(zip(images, transforms, reliable)):
        if not accepted:
            results.append(StabilizedFrame(image.copy(), np.ones(shape[:2],bool), "NO_WARP_EXCLUDE_FUSION", None))
            continue
        if not isinstance(transform, Homography) or transform.source_space != f"frame:{i}" or transform.destination_space != f"frame:{reference_index}":
            raise ValueError("accepted transform has wrong coordinate spaces")
        rendered = render_reference(image, transform, shape[:2])
        results.append(StabilizedFrame(rendered.image, rendered.valid_mask, "WARPED_ONCE", transform))
    return tuple(results)


def common_valid_crop(results):
    """Return the maximal fully-valid axis-aligned rectangle and fraction lost."""
    if not results or any(not isinstance(r,StabilizedFrame) for r in results):
        raise ValueError("invalid stabilization results")
    masks = [r.valid_mask for r in results if r.action == "WARPED_ONCE"]
    if not masks: raise ValueError("no accepted frames for crop")
    # Keep one image-sized accumulator instead of stacking every frame mask.
    common = masks[0].copy()
    for mask in masks[1:]:
        np.logical_and(common, mask, out=common)
    # Largest rectangle of true pixels, deterministic top/left tie break.
    heights = np.zeros(common.shape[1],int); best=(0,0,0,0); area=0
    for bottom,row in enumerate(common):
        heights = np.where(row,heights+1,0)
        stack=[]
        for x in range(common.shape[1]+1):
            height = heights[x] if x < common.shape[1] else 0
            left=x
            while stack and stack[-1][1] > height:
                left,h=stack.pop(); size=(x-left)*h
                box=(left,bottom-h+1,x,bottom+1)
                if size>area or size==area and box<best:
                    area,best=size,box
            if height: stack.append((left,height))
    if not area: raise ValueError("no common valid crop")
    return best, 1-area/common.size
