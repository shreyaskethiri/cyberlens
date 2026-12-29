"""Deterministic standalone SIFT/ORB feature detection for M4.

Coordinates are returned as ``(x,y)`` in the approved M4 integer pixel-center
convention. OpenCV keypoint coordinates are used directly, without a half-pixel
conversion. RGB input is explicitly converted with ``cv2.COLOR_RGB2GRAY``;
grayscale input is passed through unchanged. Only uint8 grayscale and RGB input
are accepted.

Keypoints and descriptor rows are sorted together by a stable key:
``(y, x, -response, size, angle, octave, class_id, descriptor bytes)``. This
stabilizes output ordering for a fixed OpenCV build and image. The implementation
does not change global OpenCV RNG or thread settings. OpenCV implementation,
CPU, threading, and version differences may still affect detection; cross-build
bit-identical feature output is not claimed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np

DetectorName = Literal["sift", "orb"]


class FeatureDetectionError(RuntimeError):
    """Raised when OpenCV cannot execute a validated feature-detection request."""


@dataclass(frozen=True)
class FeatureConfig:
    """Explicit detector selection and SIFT/ORB parameters."""

    detector: DetectorName
    max_features: int = 1500
    sift_octave_layers: int = 3
    sift_contrast_threshold: float = 0.04
    sift_edge_threshold: float = 10.0
    sift_sigma: float = 1.6
    orb_scale_factor: float = 1.2
    orb_nlevels: int = 8
    orb_edge_threshold: int = 31
    orb_first_level: int = 0
    orb_wta_k: int = 2
    orb_score_type: Literal["HARRIS", "FAST"] = "HARRIS"
    orb_patch_size: int = 31
    orb_fast_threshold: int = 20
    # Preserve the accepted pipeline default. True is an explicit development
    # option, never an automatic fallback or a silent P3 protocol change.
    sift_enable_precise_upscale: bool = False

    def __post_init__(self) -> None:
        if self.detector not in ("sift", "orb"):
            raise ValueError("detector must be exactly 'sift' or 'orb'")
        if type(self.sift_enable_precise_upscale) is not bool:
            raise ValueError("sift_enable_precise_upscale must be a boolean")
        if self.detector != "sift" and self.sift_enable_precise_upscale:
            raise ValueError("sift_enable_precise_upscale applies only to SIFT")
        integer_fields = (
            "max_features", "sift_octave_layers", "orb_nlevels", "orb_edge_threshold",
            "orb_first_level", "orb_wta_k", "orb_patch_size", "orb_fast_threshold",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.max_features <= 0:
            raise ValueError("max_features must be positive")
        if self.sift_octave_layers <= 0 or self.orb_nlevels <= 0:
            raise ValueError("octave layer and pyramid level counts must be positive")
        if self.orb_edge_threshold < 0 or self.orb_first_level < 0 or self.orb_fast_threshold < 0:
            raise ValueError("ORB edge, first-level, and FAST thresholds cannot be negative")
        if self.orb_wta_k not in (2, 3, 4):
            raise ValueError("orb_wta_k must be 2, 3, or 4")
        if self.orb_patch_size <= 0 or self.orb_patch_size % 2 == 0:
            raise ValueError("orb_patch_size must be a positive odd integer")
        if self.orb_score_type not in ("HARRIS", "FAST"):
            raise ValueError("orb_score_type must be 'HARRIS' or 'FAST'")
        real_fields = (
            ("sift_contrast_threshold", self.sift_contrast_threshold, 0.0, None),
            ("sift_edge_threshold", self.sift_edge_threshold, 0.0, None),
            ("sift_sigma", self.sift_sigma, 0.0, None),
            ("orb_scale_factor", self.orb_scale_factor, 1.0, None),
        )
        for name, value, minimum, _ in real_fields:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a real number")
            if not math.isfinite(float(value)) or float(value) <= minimum:
                raise ValueError(f"{name} must be finite and greater than {minimum}")


@dataclass(frozen=True)
class FeatureSet:
    """Keypoints and row-aligned descriptors from one explicitly named image."""

    detector: DetectorName
    coordinate_space: str
    image_size_hw: tuple[int, int]
    keypoints_xy: np.ndarray
    responses: np.ndarray
    sizes: np.ndarray
    angles_degrees: np.ndarray
    octaves: np.ndarray
    class_ids: np.ndarray
    descriptors: np.ndarray
    metadata: dict[str, object]

    @property
    def count(self) -> int:
        return int(self.keypoints_xy.shape[0])


def _validate_input(image: object) -> tuple[np.ndarray, str]:
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image dtype must be uint8; implicit intensity conversion is not performed")
    if image.ndim == 2:
        height, width = image.shape
        mode = "GRAY"
    elif image.ndim == 3 and image.shape[2] == 3:
        height, width = image.shape[:2]
        mode = "RGB"
    else:
        raise ValueError("image must have shape (H,W) grayscale or (H,W,3) RGB")
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    return np.ascontiguousarray(image), mode


def _make_detector(config: FeatureConfig):
    if config.detector == "sift":
        factory = getattr(cv2, "SIFT_create", None)
        if factory is None:
            raise FeatureDetectionError("installed OpenCV build does not provide SIFT")
        return factory(
            nfeatures=int(config.max_features),
            nOctaveLayers=int(config.sift_octave_layers),
            contrastThreshold=float(config.sift_contrast_threshold),
            edgeThreshold=float(config.sift_edge_threshold),
            sigma=float(config.sift_sigma),
            enable_precise_upscale=config.sift_enable_precise_upscale,
        )
    score_type = cv2.ORB_HARRIS_SCORE if config.orb_score_type == "HARRIS" else cv2.ORB_FAST_SCORE
    return cv2.ORB_create(
        nfeatures=int(config.max_features),
        scaleFactor=float(config.orb_scale_factor),
        nlevels=int(config.orb_nlevels),
        edgeThreshold=int(config.orb_edge_threshold),
        firstLevel=int(config.orb_first_level),
        WTA_K=int(config.orb_wta_k),
        scoreType=int(score_type),
        patchSize=int(config.orb_patch_size),
        fastThreshold=int(config.orb_fast_threshold),
    )


def _empty_result(
    config: FeatureConfig, coordinate_space: str, size_hw: tuple[int, int], input_mode: str
) -> FeatureSet:
    descriptor_width = 128 if config.detector == "sift" else 32
    descriptor_dtype = np.float32 if config.detector == "sift" else np.uint8
    return FeatureSet(
        detector=config.detector,
        coordinate_space=coordinate_space,
        image_size_hw=size_hw,
        keypoints_xy=np.empty((0, 2), dtype=np.float64),
        responses=np.empty((0,), dtype=np.float64),
        sizes=np.empty((0,), dtype=np.float64),
        angles_degrees=np.empty((0,), dtype=np.float64),
        octaves=np.empty((0,), dtype=np.int32),
        class_ids=np.empty((0,), dtype=np.int32),
        descriptors=np.empty((0, descriptor_width), dtype=descriptor_dtype),
        metadata={
            "config": asdict(config),
            "opencv_version": cv2.__version__,
            "opencv_threads": int(cv2.getNumThreads()),
            "input_mode": input_mode,
            "gray_conversion": "cv2.COLOR_RGB2GRAY" if input_mode == "RGB" else "none",
            "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
            "keypoint_order": "y,x,-response,size,angle,octave,class_id,descriptor_bytes",
            "determinism_scope": "repeated calls in the same OpenCV build/runtime",
            "empty_reason": "opencv_returned_no_keypoints_or_descriptors",
        },
    )


def detect_features(
    image: np.ndarray,
    *,
    coordinate_space: str,
    config: FeatureConfig,
    valid_mask: np.ndarray | None = None,
) -> FeatureSet:
    """Detect SIFT or ORB features without matching or estimating transforms.

    Args:
        image: uint8 grayscale ``(H,W)`` or RGB ``(H,W,3)`` array.
        coordinate_space: non-empty semantic image-space label, e.g. ``source``.
        config: validated detector selection and parameters.

    Descriptor rows are reordered together with keypoint metadata using the
    stable ordering documented in this module. SIFT descriptors are float32
    ``(N,128)``; ORB descriptors are uint8 ``(N,32)``. Empty results use those
    same shapes with N=0. No global RNG or OpenCV thread setting is modified.
    """
    if not isinstance(config, FeatureConfig):
        raise ValueError("config must be a FeatureConfig")
    if not isinstance(coordinate_space, str) or not coordinate_space.strip():
        raise ValueError("coordinate_space must be a non-empty string")
    source, input_mode = _validate_input(image)
    height, width = source.shape[:2]
    if valid_mask is not None:
        if (not isinstance(valid_mask, np.ndarray) or valid_mask.dtype != np.bool_
                or valid_mask.shape != (height, width) or valid_mask.sum() < 16):
            raise ValueError("valid_mask must be a frame-sized bool array with usable pixels")
        opencv_mask = np.ascontiguousarray(valid_mask.astype(np.uint8) * 255)
    else:
        opencv_mask = None
    if input_mode == "RGB":
        gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    else:
        gray = source
    try:
        detector = _make_detector(config)
    except (cv2.error, TypeError) as exc:
        raise FeatureDetectionError(
            f"OpenCV could not construct the {config.detector.upper()} detector: {exc}"
        ) from exc
    try:
        keypoints, descriptors = detector.detectAndCompute(gray, opencv_mask)
    except cv2.error as exc:
        raise FeatureDetectionError(f"OpenCV {config.detector.upper()} detection failed: {exc}") from exc

    if not keypoints and descriptors is None:
        return _empty_result(config, coordinate_space, (height, width), input_mode)
    if keypoints is None or descriptors is None or len(keypoints) != len(descriptors):
        if not keypoints and descriptors is not None and descriptors.shape[0] == 0:
            return _empty_result(config, coordinate_space, (height, width), input_mode)
        raise FeatureDetectionError("OpenCV returned inconsistent keypoint and descriptor counts")

    expected_dtype = np.float32 if config.detector == "sift" else np.uint8
    expected_width = 128 if config.detector == "sift" else 32
    descriptor_array = np.asarray(descriptors)
    if descriptor_array.dtype != expected_dtype or descriptor_array.shape != (len(keypoints), expected_width):
        raise FeatureDetectionError(
            f"OpenCV {config.detector.upper()} descriptor contract mismatch: "
            f"dtype={descriptor_array.dtype}, shape={descriptor_array.shape}"
        )
    if config.detector == "sift" and not np.isfinite(descriptor_array).all():
        raise FeatureDetectionError("OpenCV SIFT returned non-finite descriptors")

    rows = []
    for index, point in enumerate(keypoints):
        x, y = map(float, point.pt)
        response, size, angle = float(point.response), float(point.size), float(point.angle)
        if not all(math.isfinite(value) for value in (x, y, response, size, angle)):
            raise FeatureDetectionError("OpenCV returned non-finite keypoint metadata")
        if not (0.0 <= x <= width - 1 and 0.0 <= y <= height - 1):
            raise FeatureDetectionError("OpenCV returned a keypoint outside the image pixel-center bounds")
        if valid_mask is not None:
            # OpenCV can refine a detected keypoint across a masked boundary.
            # Require all adjacent pixel centres to be allowed; never let an
            # excluded OSD or foreground centre enter registration matches.
            left, right = math.floor(x), math.ceil(x)
            top, bottom = math.floor(y), math.ceil(y)
            if not valid_mask[top:bottom+1, left:right+1].all():
                continue
        if size <= 0.0:
            raise FeatureDetectionError("OpenCV returned a non-positive keypoint size")
        rows.append((index, x, y, response, size, angle, int(point.octave), int(point.class_id)))

    if not rows:
        return _empty_result(config, coordinate_space, (height, width), input_mode)

    order = sorted(
        range(len(rows)),
        key=lambda i: (
            rows[i][2], rows[i][1], -rows[i][3], rows[i][4], rows[i][5],
            rows[i][6], rows[i][7], descriptor_array[rows[i][0]].tobytes(),
        ),
    )
    ordered = [rows[i] for i in order]
    ordered_descriptors = np.ascontiguousarray(descriptor_array[[rows[i][0] for i in order]])
    xy = np.asarray([[row[1], row[2]] for row in ordered], dtype=np.float64).reshape(-1, 2)
    responses = np.asarray([row[3] for row in ordered], dtype=np.float64)
    sizes = np.asarray([row[4] for row in ordered], dtype=np.float64)
    angles = np.asarray([row[5] for row in ordered], dtype=np.float64)
    octaves = np.asarray([row[6] for row in ordered], dtype=np.int32)
    class_ids = np.asarray([row[7] for row in ordered], dtype=np.int32)
    return FeatureSet(
        detector=config.detector,
        coordinate_space=coordinate_space,
        image_size_hw=(height, width),
        keypoints_xy=xy,
        responses=responses,
        sizes=sizes,
        angles_degrees=angles,
        octaves=octaves,
        class_ids=class_ids,
        descriptors=ordered_descriptors,
        metadata={
            "config": asdict(config),
            "opencv_version": cv2.__version__,
            "opencv_threads": int(cv2.getNumThreads()),
            "input_mode": input_mode,
            "gray_conversion": "cv2.COLOR_RGB2GRAY" if input_mode == "RGB" else "none",
            "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
            "keypoint_order": "y,x,-response,size,angle,octave,class_id,descriptor_bytes",
            "determinism_scope": "repeated calls in the same OpenCV build/runtime",
        },
    )
