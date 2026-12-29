"""Deterministic synthetic images and geometry ground truth for standalone M4.

This module creates small, CCTV-like textured scenes with corners, lines,
regions, and asymmetric landmarks. Pixel coordinates follow the approved M4
integer pixel-center convention. The returned Homography is exact coordinate
ground truth (forward source-to-destination); destination pixels are a rasterized
bilinear sample and therefore include interpolation/rounding effects distinct
from that geometric truth.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from m4_standalone.geometry import Homography, compose, projective_transform, rotation, scale, translation
from m4_standalone.renderer import render_reference
from m4_standalone.replay import build_replay_record, canonical_json_bytes

ColorMode = Literal["gray", "rgb"]
TransformKind = Literal["translation", "rotation", "scale", "affine", "projective"]
SUPPORTED_TRANSFORMS = ("translation", "rotation", "scale", "affine", "projective")
_MAX_DIMENSION = 4096
_MAX_PIXELS = 16_777_216


@dataclass(frozen=True)
class SyntheticCase:
    """One deterministic synthetic pair with exact geometric ground truth."""

    source_image: np.ndarray
    destination_image: np.ndarray
    valid_mask: np.ndarray
    ground_truth: Homography
    metadata: Mapping[str, Any]
    replay_record: Mapping[str, Any]


def _validate_seed(seed: object) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    result = int(seed)
    if not 0 <= result <= (2**64 - 1):
        raise ValueError("seed must be in [0, 2**64-1]")
    return result


def _validate_shape(shape: object) -> tuple[int, int]:
    try:
        dimensions = tuple(shape)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("image_shape must be (height, width)") from exc
    if len(dimensions) != 2 or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
        for value in dimensions
    ):
        raise ValueError("image_shape must contain two integer dimensions")
    height, width = map(int, dimensions)
    if height < 32 or width < 32 or height > _MAX_DIMENSION or width > _MAX_DIMENSION:
        raise ValueError(f"image dimensions must be between 32 and {_MAX_DIMENSION}")
    if height * width > _MAX_PIXELS:
        raise ValueError("image exceeds maximum synthetic pixel count")
    return height, width


def _color(value: Sequence[int], channels: int) -> int | tuple[int, ...]:
    return value[0] if channels == 1 else tuple(value)


def _draw_line(image: np.ndarray, start: tuple[int, int], end: tuple[int, int], color: Sequence[int]) -> None:
    """Integer Bresenham line drawing in x/y pixel-center index coordinates."""
    x0, y0 = start
    x1, y1 = end
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    error = dx - dy
    height, width = image.shape[:2]
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            image[y0, x0] = _color(color, 1 if image.ndim == 2 else image.shape[2])
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * error
        if twice > -dy:
            error -= dy
            x0 += sx
        if twice < dx:
            error += dx
            y0 += sy


def _make_image(height: int, width: int, color_mode: ColorMode, rng: np.random.Generator) -> np.ndarray:
    channels = 1 if color_mode == "gray" else 3
    texture = rng.integers(0, 9, size=(height, width), dtype=np.uint8)
    yy, xx = np.indices((height, width))
    base = (24 + texture.astype(np.int16) + ((xx // 24 + yy // 20) % 3) * 4).clip(0, 255).astype(np.uint8)
    if channels == 1:
        image = base.copy()
    else:
        image = np.stack((base, np.clip(base.astype(np.int16) + 17, 0, 255), np.clip(base.astype(np.int16) + 31, 0, 255)), axis=2).astype(np.uint8)

    def paint_rect(x: int, y: int, rect_width: int, rect_height: int, color: tuple[int, int, int]) -> None:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + rect_width), min(height, y + rect_height)
        if x0 < x1 and y0 < y1:
            image[y0:y1, x0:x1] = _color(color, channels)

    # Repeated line structure plus asymmetric blocks supply edge/corner features.
    for x in range(12, width, 32):
        _draw_line(image, (x, 8), (x, height - 9), (72, 112, 148))
    for y in range(14, height, 29):
        _draw_line(image, (8, y), (width - 9, y), (88, 126, 164))
    paint_rect(width // 9, height // 7, max(8, width // 11), max(7, height // 10), (228, 72, 48))
    paint_rect(width * 5 // 9, height // 5, max(10, width // 7), max(8, height // 12), (42, 208, 94))
    paint_rect(width // 3, height * 3 // 5, max(7, width // 13), max(10, height // 6), (42, 86, 236))
    # Unequal landmark bars make 180-degree/reflection ambiguities visible.
    _draw_line(image, (width - 20, height - 17), (width - 20, height - 17 - max(5, height // 8)), (245, 220, 35))
    _draw_line(image, (width - 20, height - 17), (width - 20 - max(3, width // 12), height - 17), (245, 220, 35))
    paint_rect(width // 2 + 5, height // 2 + 3, 4, 4, (238, 238, 238))
    return image


def _sample_transform(
    kind: TransformKind, height: int, width: int, rng: np.random.Generator
) -> tuple[Homography, dict[str, str]]:
    center = (width / 2.0 - 0.5, height / 2.0 - 0.5)
    src, dst = "source", "destination"
    if kind == "translation":
        tx, ty = float(rng.uniform(-0.09 * width, 0.09 * width)), float(rng.uniform(-0.09 * height, 0.09 * height))
        transform = translation(tx, ty, source_space=src, destination_space=dst)
        parameters = {"tx": tx.hex(), "ty": ty.hex()}
    elif kind == "rotation":
        angle = float(rng.uniform(-0.10, 0.10))
        transform = rotation(angle, source_space=src, destination_space=dst, center_xy=center)
        parameters = {"angle_radians": angle.hex(), "center_xy": [float(v).hex() for v in center]}
    elif kind == "scale":
        sx, sy = float(rng.uniform(0.93, 1.07)), float(rng.uniform(0.93, 1.07))
        transform = scale(sx, sy, source_space=src, destination_space=dst, center_xy=center)
        parameters = {"scale_x": sx.hex(), "scale_y": sy.hex(), "center_xy": [float(v).hex() for v in center]}
    elif kind == "affine":
        a, b = float(rng.uniform(0.96, 1.04)), float(rng.uniform(-0.035, 0.035))
        c, d = float(rng.uniform(-0.035, 0.035)), float(rng.uniform(0.96, 1.04))
        tx, ty = float(rng.uniform(-0.04 * width, 0.04 * width)), float(rng.uniform(-0.04 * height, 0.04 * height))
        cx, cy = center
        matrix = np.array([[a, b, cx - a * cx - b * cy + tx], [c, d, cy - c * cx - d * cy + ty], [0.0, 0.0, 1.0]])
        transform = projective_transform(matrix, source_space=src, destination_space=dst)
        parameters = {"matrix": [[float(v).hex() for v in row] for row in matrix]}
    elif kind == "projective":
        a, d = float(rng.uniform(0.98, 1.02)), float(rng.uniform(0.98, 1.02))
        b, c = float(rng.uniform(-0.025, 0.025)), float(rng.uniform(-0.025, 0.025))
        px = float(rng.uniform(-0.15 / width, 0.15 / width))
        py = float(rng.uniform(-0.15 / height, 0.15 / height))
        cx, cy = center
        local = np.array([[a, b, 0.0], [c, d, 0.0], [px, py, 1.0]])
        to_center = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
        from_center = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
        matrix = to_center @ local @ from_center
        transform = projective_transform(matrix, source_space=src, destination_space=dst)
        parameters = {"matrix": [[float(v).hex() for v in row] for row in matrix]}
    else:
        raise ValueError(f"unsupported transform_kind: {kind!r}")
    return transform, parameters


def generate_synthetic_case(
    *,
    seed: int,
    transform_kind: TransformKind = "translation",
    image_shape: Sequence[int] = (120, 160),
    color_mode: ColorMode = "rgb",
    noise_sigma: float = 0.0,
    partial_overlap: bool = False,
) -> SyntheticCase:
    """Generate one reproducible synthetic image pair and ground truth.

    Noise is added to the source image before the P1.4 renderer creates the
    destination, so the pair shares the same seeded texture/noise field. Setting
    ``partial_overlap=True`` appends a seeded 15%-of-width/height translation.
    No global random state, filenames, timestamps, or environment data are used.
    """
    seed_value = _validate_seed(seed)
    height, width = _validate_shape(image_shape)
    if color_mode not in ("gray", "rgb"):
        raise ValueError("color_mode must be 'gray' or 'rgb'")
    if isinstance(noise_sigma, (bool, np.bool_)) or not isinstance(noise_sigma, (int, float, np.integer, np.floating)):
        raise ValueError("noise_sigma must be a finite real number")
    sigma = float(noise_sigma)
    if not math.isfinite(sigma) or not 0.0 <= sigma <= 64.0:
        raise ValueError("noise_sigma must be finite and in [0,64]")
    if not isinstance(partial_overlap, (bool, np.bool_)):
        raise ValueError("partial_overlap must be boolean")
    if transform_kind not in SUPPORTED_TRANSFORMS:
        raise ValueError(f"unsupported transform_kind: {transform_kind!r}")

    image_seed, transform_seed, overlap_seed, noise_seed = np.random.SeedSequence(seed_value).spawn(4)
    image_rng = np.random.Generator(np.random.PCG64(image_seed))
    transform_rng = np.random.Generator(np.random.PCG64(transform_seed))
    overlap_rng = np.random.Generator(np.random.PCG64(overlap_seed))
    noise_rng = np.random.Generator(np.random.PCG64(noise_seed))

    source = _make_image(height, width, color_mode, image_rng)
    if sigma:
        noise = noise_rng.normal(0.0, sigma, size=source.shape)
        source = np.clip(np.rint(source.astype(np.float64) + noise), 0.0, 255.0).astype(np.uint8)

    base_transform, transform_parameters = _sample_transform(transform_kind, height, width, transform_rng)
    if partial_overlap:
        offset_x = (0.15 * width) * (1.0 if overlap_rng.integers(0, 2) else -1.0)
        offset_y = (0.10 * height) * (1.0 if overlap_rng.integers(0, 2) else -1.0)
        offset = translation(offset_x, offset_y, source_space="pre-offset", destination_space="destination")
        base_transform = Homography(base_transform.matrix, "source", "pre-offset")
        ground_truth = compose(base_transform, offset)
        transform_parameters["partial_overlap_offset_xy"] = [float(offset_x).hex(), float(offset_y).hex()]
    else:
        ground_truth = base_transform

    rendered = render_reference(source, ground_truth, (height, width), fill_value=0)
    corners = [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    replay_record = build_replay_record(
        corners,
        [{
            "type": "projective",
            "source_space": ground_truth.source_space,
            "destination_space": ground_truth.destination_space,
            "parameters": {"matrix": ground_truth.matrix.tolist()},
        }],
    )
    metadata: dict[str, Any] = {
        "generator_schema": "ps09.m4.synthetic-case",
        "generator_version": 1,
        "seed": seed_value,
        "transform_kind": transform_kind,
        "transform_parameters_float64_hex": transform_parameters,
        "coordinate_convention": "m4_integer_pixel_centers_y_down_v1",
        "transform_direction": "forward_source_to_destination",
        "source_space": ground_truth.source_space,
        "destination_space": ground_truth.destination_space,
        "image_shape_hw": [height, width],
        "color_mode": color_mode,
        "noise_sigma_float64_hex": sigma.hex(),
        "noise_application": "source_before_reference_render",
        "partial_overlap": bool(partial_overlap),
        "ground_truth_matrix_float64_hex": [[float(value).hex() for value in row] for row in ground_truth.matrix],
        "geometry_is_distinct_from_rasterization": True,
        "rasterizer": "m4_standalone.renderer.render_reference_v1",
        "valid_pixel_count": int(np.count_nonzero(rendered.valid_mask)),
        "valid_fraction_float64_hex": (float(np.mean(rendered.valid_mask))).hex(),
        "source_image_sha256": hashlib.sha256(source.tobytes(order="C")).hexdigest(),
        "destination_image_sha256": hashlib.sha256(rendered.image.tobytes(order="C")).hexdigest(),
        "valid_mask_sha256": hashlib.sha256(rendered.valid_mask.tobytes(order="C")).hexdigest(),
        "replay_record": replay_record,
    }
    return SyntheticCase(
        source_image=np.ascontiguousarray(source),
        destination_image=np.ascontiguousarray(rendered.image),
        valid_mask=np.ascontiguousarray(rendered.valid_mask),
        ground_truth=ground_truth,
        metadata=metadata,
        replay_record=replay_record,
    )


def synthetic_case_sha256(case: SyntheticCase) -> str:
    """Hash array shapes, dtypes, exact bytes, and canonical deterministic metadata."""
    if not isinstance(case, SyntheticCase):
        raise ValueError("case must be a SyntheticCase")
    digest = hashlib.sha256()
    for label, array in (
        (b"source", case.source_image),
        (b"destination", case.destination_image),
        (b"valid_mask", case.valid_mask),
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(len(label).to_bytes(4, "big"))
        digest.update(label)
        dtype = contiguous.dtype.str.encode("ascii")
        digest.update(len(dtype).to_bytes(4, "big"))
        digest.update(dtype)
        digest.update(len(contiguous.shape).to_bytes(4, "big"))
        for dimension in contiguous.shape:
            digest.update(int(dimension).to_bytes(8, "big", signed=False))
        digest.update(contiguous.tobytes(order="C"))
    digest.update(json.dumps(case.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))
    digest.update(canonical_json_bytes(case.replay_record))
    return digest.hexdigest()
