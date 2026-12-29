"""Standalone static-camera temporal flags; timestamps are PTS, not frame numbers."""

from dataclasses import dataclass
import math
import numpy as np

_MEDIAN_TILE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class TemporalEvent:
    kind: str
    previous: int
    current: int
    start_pts: float
    end_pts: float
    score: float


def analysis_mask(shape, osd_roi=None, moving_mask=None):
    """True means usable background. ROI uses integer pixel boundaries (x,y,w,h)."""
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("invalid frame shape")
    mask = np.ones(shape, dtype=bool)
    if osd_roi is not None:
        if len(osd_roi) != 4 or any(type(v) is not int for v in osd_roi):
            raise ValueError("invalid OSD ROI")
        x, y, w, h = osd_roi
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > shape[1] or y+h > shape[0]:
            raise ValueError("OSD ROI outside frame")
        mask[y:y+h, x:x+w] = False
    if moving_mask is not None:
        moving = np.asarray(moving_mask)
        if moving.shape != shape or moving.dtype != bool:
            raise ValueError("moving mask must be bool and frame-sized")
        mask &= ~moving
    if mask.sum() < max(16, mask.size // 10):
        raise ValueError("insufficient unmasked background")
    return mask


def infer_moving_masks(frames, *, osd_roi=None, threshold=50):
    """Conservative three-or-more-frame static-background outlier masks.

    A temporal median is only a proxy for a fixed camera. Widespread motion or
    a scene cut is ambiguous and fails closed; callers must not call it truth.
    """
    images=np.asarray(frames)
    if images.ndim!=3 or images.dtype!=np.uint8 or images.shape[0]<3 or type(threshold) is not int or not 0<threshold<=255:
        raise ValueError("moving-mask inference requires 3+ grayscale uint8 frames")
    base=analysis_mask(images.shape[1:],osd_roi)
    median=np.median(images.astype(np.int16),axis=0)
    masks=[]
    for frame in images:
        moving=(np.abs(frame.astype(np.int16)-median)>threshold)&base
        if moving.sum()>base.sum()//2:
            raise ValueError("widespread change is not a trustworthy foreground mask")
        masks.append(moving)
    return tuple(masks)


def infer_translation_compensated_masks(frames, *, osd_roi=None, threshold=10):
    """Infer foreground after verified integer camera translations only.

    Subpixel, large, low-response or poorly aligned motion is refused. This
    is a development proxy, not an independent foreground annotation.
    Returns masks in each original frame's coordinates and measured shifts.
    """
    import cv2

    images = tuple(np.asarray(frame) for frame in frames)
    if (len(images) < 3 or images[0].ndim != 2 or images[0].dtype != np.uint8 or
            any(image.shape != images[0].shape or image.dtype != np.uint8 for image in images) or
            type(threshold) is not int or not 0 < threshold <= 255):
        raise ValueError("compensated mask inference requires 3+ grayscale uint8 frames")
    shape = images[0].shape
    base = analysis_mask(shape, osd_roi)
    height, width = shape
    reference = images[0].astype(np.float32)
    aligned = []
    shifts = []
    ones = np.ones(shape, np.uint8)
    for image in images:
        (dx, dy), response = cv2.phaseCorrelate(reference, image.astype(np.float32))
        if (not all(math.isfinite(value) for value in (dx, dy, response)) or response < .5 or
                max(abs(dx), abs(dy)) > 12 or
                max(abs(dx - round(dx)), abs(dy - round(dy))) > .25):
            raise ValueError("camera translation cannot be trusted for foreground inference")
        ix, iy = round(dx), round(dy)
        matrix = np.float32([[1, 0, -ix], [0, 1, -iy]])
        shifted = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_NEAREST)
        valid = cv2.warpAffine(ones, matrix, (width, height),
                               flags=cv2.INTER_NEAREST).astype(bool)
        overlap = valid & base
        if overlap.sum() < base.sum() * .8:
            raise ValueError("insufficient aligned background overlap")
        first = reference[overlap].astype(float)
        second = shifted[overlap].astype(float)
        first -= first.mean()
        second -= second.mean()
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denominator <= 1e-12 or float(np.dot(first, second) / denominator) < .8:
            raise ValueError("aligned background pattern is inconsistent")
        aligned.append(shifted)
        shifts.append((ix, iy))
    # The median is exact and independent per pixel. Tile rows so the
    # frame-by-frame stack never spans a whole high-resolution sequence.
    median = np.empty(shape, dtype=np.float64)
    rows_per_tile = max(1, min(height, _MEDIAN_TILE_BYTES // (len(aligned) * width * 2)))
    for top in range(0, height, rows_per_tile):
        bottom = min(height, top + rows_per_tile)
        tile = np.stack([image[top:bottom] for image in aligned]).astype(np.int16)
        median[top:bottom] = np.median(tile, axis=0)
    masks = []
    for image, (ix, iy) in zip(aligned, shifts):
        align_matrix = np.float32([[1, 0, -ix], [0, 1, -iy]])
        valid = cv2.warpAffine(ones, align_matrix, (width, height),
                               flags=cv2.INTER_NEAREST).astype(bool)
        detected = (np.abs(image.astype(np.int16) - median) > threshold) & valid & base
        matrix = np.float32([[1, 0, ix], [0, 1, iy]])
        native = cv2.warpAffine(detected.astype(np.uint8), matrix, (width, height),
                                flags=cv2.INTER_NEAREST).astype(bool)
        native &= base
        if native.sum() > base.sum() // 2:
            raise ValueError("widespread change is not a trustworthy foreground mask")
        analysis_mask(shape, osd_roi, native)
        masks.append(native)
    return tuple(masks), tuple(shifts)


def duplicate_evidence(previous, current, *, tolerance=6):
    """Pixel evidence only; changed pixels cannot prove a repeated capture.

    A blur suppresses codec-scale changes. The resulting candidate is always
    unverified because a quiet static scene can look identical after encoding.
    """
    a, b = np.asarray(previous), np.asarray(current)
    if (a.ndim != 2 or a.shape != b.shape or a.dtype != np.uint8 or
            b.dtype != np.uint8 or min(a.shape) < 8 or
            type(tolerance) is not int or not 0 < tolerance <= 32):
        raise ValueError("invalid duplicate-evidence input")
    if np.array_equal(a, b):
        return {"status": "EXACT_DECODED_PIXELS", "capture_identity": "UNVERIFIED", "blurred_mae": 0.0}
    import cv2
    aa = cv2.GaussianBlur(a, (5, 5), 0).astype(np.int16)
    bb = cv2.GaussianBlur(b, (5, 5), 0).astype(np.int16)
    error = float(np.abs(aa-bb).mean())
    return {"status": "VISUALLY_SIMILAR_UNVERIFIED" if error <= tolerance else "DISTINCT_PIXELS",
            "capture_identity": "UNVERIFIED", "blurred_mae": error}


def _small_translation_explains_change(a, b, mask_a, mask_b, *, min_response=.5):
    """Withhold cut confirmation only for a measured, image-consistent shift."""
    import cv2
    coarse = max(1, int(math.ceil(max(a.shape) / 256)))
    # Point sampling at a coarse stride can alias a genuine high-resolution
    # translation into a low phase response. Retry at native resolution only
    # when the cheap check cannot verify the motion.
    for stride in dict.fromkeys((coarse, 1)):
        aa, bb = a[::stride, ::stride], b[::stride, ::stride]
        ma, mb = mask_a[::stride, ::stride], mask_b[::stride, ::stride]
        height, width = aa.shape
        (shift_x, shift_y), response = cv2.phaseCorrelate(
            aa.astype(np.float32), bb.astype(np.float32))
        if (not all(math.isfinite(value) for value in (shift_x, shift_y, response)) or
                response < min_response or max(abs(shift_x * stride), abs(shift_y * stride)) > 16):
            continue
        center_x, center_y = round(shift_x), round(shift_y)
        for dy in range(center_y-1, center_y+2):
            for dx in range(center_x-1, center_x+2):
                if abs(dx) >= width or abs(dy) >= height:
                    continue
                ya, yb = slice(max(0, -dy), height-max(0, dy)), slice(max(0, dy), height-max(0, -dy))
                xa, xb = slice(max(0, -dx), width-max(0, dx)), slice(max(0, dx), width-max(0, -dx))
                valid = ma[ya, xa] & mb[yb, xb]
                if valid.sum() < max(16, valid.size // 10):
                    continue
                first = aa[ya, xa][valid].astype(np.float64)
                second = bb[yb, xb][valid].astype(np.float64)
                first -= first.mean(); second -= second.mean()
                denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
                if denominator > 1e-12 and np.dot(first, second) / denominator >= .9:
                    return True
    return False


def _broad_change(a, b, usable):
    """Require image-wide support before confirming a two-frame cut.

    Local replacements remain candidates: pixels alone cannot tell a new
    scene from a foreground object covering the same region.
    """
    changed = np.abs(a.astype(np.int16) - b.astype(np.int16)) > 20
    strong = eligible = 0
    for ys in np.array_split(np.arange(a.shape[0]), 4):
        for xs in np.array_split(np.arange(a.shape[1]), 4):
            valid = usable[np.ix_(ys, xs)]
            if valid.sum() < max(4, valid.size // 2):
                continue
            eligible += 1
            strong += bool(changed[np.ix_(ys, xs)][valid].mean() > .5)
    return eligible >= 8 and strong / eligible >= .75


def _stable_border_explains_change(a, b, mask_a, mask_b):
    """A matching image edge after small motion prevents cut confirmation.

    A large foreground object can change most tiles while leaving a narrow
    background border. Such a case remains uncertain, not a proven cut.
    """
    h, w = a.shape
    yh, xw = max(8, h // 10), max(8, w // 10)
    regions = ((slice(0, yh), slice(None)), (slice(h - yh, h), slice(None)),
               (slice(None), slice(0, xw)), (slice(None), slice(w - xw, w)))
    return any(_small_translation_explains_change(
        a[ys, xs], b[ys, xs], mask_a[ys, xs], mask_b[ys, xs], min_response=.2)
        for ys, xs in regions)


def scene_ids_from_events(frame_count, events):
    """Conservative segment IDs: an uncertain cut also starts a new segment."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("invalid frame count")
    boundaries = set()
    for event in events:
        if (not isinstance(event, TemporalEvent) or
                type(event.previous) is not int or type(event.current) is not int or
                not 0 <= event.previous < event.current == event.previous + 1 < frame_count or
                event.kind not in ("gap", "duplicate", "duplicate_candidate", "scene_cut",
                                   "scene_cut_candidate")):
            raise ValueError("invalid temporal event")
        if event.kind in ("scene_cut", "scene_cut_candidate"):
            boundaries.add(event.current)
    segment = 0
    result = []
    for index in range(frame_count):
        if index in boundaries:
            segment += 1
        result.append(segment)
    return tuple(result)


def detect_events(frames, pts, *, nominal_interval, osd_roi=None, moving_masks=None,
                  duplicate_tolerance=0, cut_mean_difference=25., gap_factor=1.5):
    """Exact/near-exact decoded-pixel duplicates and gross cuts on usable pixels.

    Operational thresholds are prototype controls, not formal acceptance gates.
    A gap is inferred from PTS spacing; it does not prove missing source frames.
    """
    if len(frames) != len(pts) or len(frames) < 2 or not math.isfinite(nominal_interval) or nominal_interval <= 0:
        raise ValueError("invalid frame/PTS sequence")
    if moving_masks is not None and len(moving_masks) != len(frames):
        raise ValueError("moving mask count mismatch")
    if type(duplicate_tolerance) is not int or not 0 <= duplicate_tolerance <= 255 or not 0 < cut_mean_difference <= 255 or not 1 < gap_factor < 100:
        raise ValueError("invalid detector controls")
    images = [np.asarray(f) for f in frames]
    shape = images[0].shape
    if len(shape) != 2 or any(f.shape != shape or f.dtype != np.uint8 for f in images):
        raise ValueError("frames must be same-size uint8 grayscale")
    if any(not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(p) for p in pts):
        raise ValueError("nonfinite PTS")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("nonmonotonic PTS")
    if moving_masks is None:
        # No per-frame foreground mask: share the same immutable-in-use mask.
        static_mask = analysis_mask(shape, osd_roi)
        masks = [static_mask] * len(images)
    else:
        masks = [analysis_mask(shape, osd_roi, moving_masks[i]) for i in range(len(images))]
    found = []
    for i in range(1, len(images)):
        usable = masks[i-1] & masks[i]
        if usable.sum() < max(16, usable.size // 10):
            raise ValueError("insufficient shared background")
        diff = np.abs(images[i-1].astype(np.int16) - images[i].astype(np.int16))[usable]
        dt = float(pts[i] - pts[i-1])
        full_max = float(np.abs(images[i-1].astype(np.int16)-images[i].astype(np.int16)).max())
        left = images[i-1][usable].astype(np.float64)
        right = images[i][usable].astype(np.float64)
        left -= left.mean(); right -= right.mean()
        denominator = float(np.linalg.norm(left)*np.linalg.norm(right))
        pattern_correlation = float(np.dot(left, right)/denominator) if denominator > 1e-12 else None
        cut_change = float(diff.mean()) > cut_mean_difference
        # Brightness shifts can have large pixel differences while preserving
        # the scene's spatial pattern. A flat image lacks enough structure to
        # distinguish illumination from a new scene.
        pattern_change = (pattern_correlation is None or pattern_correlation < .8)
        possible_cut = pattern_change and float(diff.mean()) > 6.
        motion_explains = (possible_cut and _small_translation_explains_change(
            images[i-1], images[i], masks[i-1], masks[i]))
        confirmed_cut = (cut_change and pattern_correlation is not None and pattern_change
                         and not motion_explains and _broad_change(images[i-1], images[i], usable)
                         and not _stable_border_explains_change(
                             images[i-1], images[i], masks[i-1], masks[i]))
        uncertain_cut = possible_cut and not confirmed_cut and not motion_explains
        scores = (("gap", dt/nominal_interval, dt > gap_factor*nominal_interval),
                  ("duplicate", full_max, bool(full_max == 0)),
                  ("duplicate_candidate", full_max, bool(0 < full_max <= duplicate_tolerance)),
                  ("scene_cut", float(diff.mean()), confirmed_cut),
                  ("scene_cut_candidate", float(diff.mean()), uncertain_cut))
        for kind, score, detected in scores:
            if detected:
                found.append(TemporalEvent(kind, i-1, i, float(pts[i-1]), float(pts[i]), score))
    return tuple(found)
