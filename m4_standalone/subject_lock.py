"""Conservative translation-only subject locking for an explicitly selected ROI.

The input is a stream of decoded gray8 frames. Coordinates use integer pixel
centres. Each accepted crop is sampled once from the current original frame;
an unreliable frame yields no locked crop and is never substituted by identity.
The correlation values are diagnostics, not geometric ground-truth errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import cv2
import numpy as np

from m4_standalone.geometry import Homography
from m4_standalone.renderer import render_reference


@dataclass(frozen=True)
class SubjectLockFrame:
    index: int
    status: str
    reason: str | None
    reference_to_current: Homography | None
    current_to_crop: Homography | None
    correlation: float | None
    alternative_gap: float | None
    crop: np.ndarray | None


def _image(frame: object, shape: tuple[int, int] | None = None) -> np.ndarray:
    image = np.asarray(frame)
    if image.dtype != np.uint8 or image.ndim != 2 or not image.size:
        raise ValueError("Subject-lock input must be a nonempty gray8 image")
    if shape is not None and image.shape != shape:
        raise ValueError("Subject-lock frame dimensions changed")
    return image


def _roi(roi: object, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    if (not isinstance(roi, (tuple, list)) or len(roi) != 4
            or any(type(v) is not int for v in roi)):
        raise ValueError("Subject ROI must be four integer coordinates")
    x, y, width, height = roi
    if (x < 0 or y < 0 or width < 16 or height < 16
            or x + width > shape[1] or y + height > shape[0]):
        raise ValueError("Subject ROI is outside the frame or too small")
    return x, y, width, height


def _failure(index: int, reason: str, correlation: float | None = None,
             gap: float | None = None) -> SubjectLockFrame:
    return SubjectLockFrame(index, "UNRELIABLE", reason, None, None,
                            correlation, gap, None)


def lock_subject_translation(
    reference: np.ndarray,
    frames: Iterable[np.ndarray],
    roi: tuple[int, int, int, int],
    *,
    maximum_step_px: int = 12,
    minimum_correlation: float = 0.55,
    minimum_peak_gap: float = 0.02,
    reacquire_after: int = 2,
    reacquire_radius_px: int = 48,
) -> Iterator[SubjectLockFrame]:
    """Track a textured ROI by local NCC and ECC, returning one crop per success.

    The first yielded frame must be the reference. Subsequent search windows
    centre on the most recent accepted position. These limits are operational
    fail-closed controls, not the approved P8 accuracy threshold. The caller
    must independently assess geometric accuracy on suitable footage.
    """
    image = _image(reference)
    x, y, width, height = _roi(roi, image.shape)
    if type(maximum_step_px) is not int or not 1 <= maximum_step_px <= 128:
        raise ValueError("maximum_step_px must be an integer in [1,128]")
    if (type(reacquire_after) is not int or not 1 <= reacquire_after <= 100
            or type(reacquire_radius_px) is not int
            or not maximum_step_px <= reacquire_radius_px <= 128):
        raise ValueError("Reacquisition bounds are invalid")
    for name, value in (("minimum_correlation", minimum_correlation),
                        ("minimum_peak_gap", minimum_peak_gap)):
        if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and within [0,1]")
    template = np.ascontiguousarray(image[y:y + height, x:x + width])
    textured = float(np.std(template)) >= 5.0
    previous_dx = previous_dy = 0.0
    lost_frames = 0
    for index, frame in enumerate(frames):
        current = _image(frame, image.shape)
        if index == 0:
            if not np.array_equal(current, image):
                raise ValueError("First subject-lock frame differs from reference")
            identity = Homography(np.eye(3), "reference", "current")
            to_crop = Homography(
                [[1, 0, -x], [0, 1, -y], [0, 0, 1]], "current", "locked_crop"
            )
            yield SubjectLockFrame(0, "REFERENCE", None, identity, to_crop,
                                   1.0, None, template.copy())
            continue
        if not textured:
            lost_frames += 1
            yield _failure(index, "LOW_TEXTURE_REFERENCE")
            continue
        centre_x = x + round(previous_dx)
        centre_y = y + round(previous_dy)
        search_radius = (reacquire_radius_px if lost_frames >= reacquire_after
                         else maximum_step_px)
        left = max(0, centre_x - search_radius)
        top = max(0, centre_y - search_radius)
        right = min(image.shape[1], centre_x + width + search_radius)
        bottom = min(image.shape[0], centre_y + height + search_radius)
        if right - left < width or bottom - top < height:
            lost_frames += 1
            yield _failure(index, "INSUFFICIENT_SEARCH_AREA")
            continue
        scores = cv2.matchTemplate(
            np.ascontiguousarray(current[top:bottom, left:right]),
            template, cv2.TM_CCOEFF_NORMED,
        )
        _minimum, best, _min_loc, (peak_x, peak_y) = cv2.minMaxLoc(scores)
        if not np.isfinite(best) or best < minimum_correlation:
            lost_frames += 1
            yield _failure(index, "LOW_CORRELATION", float(best))
            continue
        alternatives = scores.copy()
        alternatives[max(0, peak_y - 2):peak_y + 3,
                     max(0, peak_x - 2):peak_x + 3] = -1.0
        alternative = float(np.max(alternatives))
        gap = float(best - alternative)
        if gap < minimum_peak_gap:
            lost_frames += 1
            yield _failure(index, "AMBIGUOUS_PATTERN", float(best), gap)
            continue
        coarse_x, coarse_y = left + peak_x, top + peak_y
        patch = np.ascontiguousarray(
            current[coarse_y:coarse_y + height, coarse_x:coarse_x + width]
        )
        try:
            ecc, fine = cv2.findTransformECC(
                template, patch, np.eye(2, 3, dtype=np.float32),
                cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-7),
                None, 1,
            )
        except cv2.error:
            lost_frames += 1
            yield _failure(index, "SUBPIXEL_ALIGNMENT_FAILED", float(best), gap)
            continue
        offset_x, offset_y = float(fine[0, 2]), float(fine[1, 2])
        if (not np.isfinite(ecc) or ecc < minimum_correlation
                or not np.isfinite([offset_x, offset_y]).all()
                or max(abs(offset_x), abs(offset_y)) > 1.0):
            lost_frames += 1
            yield _failure(index, "SUBPIXEL_ALIGNMENT_UNRELIABLE", float(best), gap)
            continue
        dx, dy = coarse_x - x + offset_x, coarse_y - y + offset_y
        forward = Homography(
            [[1, 0, dx], [0, 1, dy], [0, 0, 1]], "reference", "current"
        )
        to_crop = Homography(
            [[1, 0, -(x + dx)], [0, 1, -(y + dy)], [0, 0, 1]],
            "current", "locked_crop",
        )
        rendered = render_reference(current, to_crop, (height, width))
        if not bool(np.all(rendered.valid_mask)):
            lost_frames += 1
            yield _failure(index, "INCOMPLETE_LOCKED_CROP", float(best), gap)
            continue
        previous_dx, previous_dy = dx, dy
        status = "REACQUIRED" if lost_frames else "LOCKED"
        lost_frames = 0
        yield SubjectLockFrame(index, status, None, forward, to_crop,
                               float(ecc), gap, rendered.image)
