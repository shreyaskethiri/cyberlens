"""Strict, read-only parsers for the Songdo GCP/case/oracle metadata subset.

This module validates structure and references. It deliberately does not infer
Songdo's pixel origin, transform direction, or annotation truth from appearance.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence


class SongdoAnnotationError(ValueError):
    """Raised when a Songdo annotation or reference manifest is malformed."""


@dataclass(frozen=True)
class GCPAnnotation:
    frame_id: int
    image_path: str
    image_width: int
    image_height: int
    labels: tuple[str, ...]
    points_xy: tuple[tuple[float, float], ...]

    @property
    def coordinate_semantics(self) -> str:
        return "absolute_image_pixel_units; pixel_origin_unspecified"


@dataclass(frozen=True)
class CaseReferences:
    reference_frame_id: int
    frame_ids: tuple[int, ...]
    video_path: str
    image_width: int
    image_height: int


@dataclass(frozen=True)
class OracleReferences:
    reference_frame_id: int
    frame_width: int
    frame_height: int
    pair_keys: tuple[str, ...]
    failed_pair_keys: tuple[str, ...]
    direction_declared_in_payload: bool = False


_GCP_REQUIRED = {"version", "flags", "shapes", "imagePath", "imageData", "imageHeight", "imageWidth"}
_GCP_OPTIONAL = {"stabilo_benchmark"}
_GCP_ALLOWED = _GCP_REQUIRED | _GCP_OPTIONAL
_SHAPE_REQUIRED = {"label", "points", "shape_type", "flags"}
_SHAPE_ALLOWED = _SHAPE_REQUIRED | {"group_id", "description", "mask", "kie_linking", "other_data"}
_ORACLE_KEY = re.compile(r"^(\d{6})->(\d{6})$")
_GCP_FILENAME = re.compile(r"^\d{6}\.json$", re.IGNORECASE)
_SUPPORTED_GCP_LABELME_VERSIONS = {"5.2.1"}


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SongdoAnnotationError(f"{name} must be a positive integer")
    return value


def _frame_id(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SongdoAnnotationError(f"{name} must be a non-negative integer frame ID")
    return value


def parse_gcp_json(
    raw: str | bytes,
    *,
    annotation_filename: str,
    expected_size_wh: tuple[int, int] | None = None,
    max_bytes: int = 2_000_000,
) -> GCPAnnotation:
    """Parse a LabelMe GCP JSON document without assigning a pixel-origin convention."""
    encoded = raw.encode("utf-8") if isinstance(raw, str) else raw
    if not isinstance(encoded, bytes) or len(encoded) > max_bytes:
        raise SongdoAnnotationError("GCP JSON must be bytes or text within the configured size limit")
    try:
        payload = json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SongdoAnnotationError("GCP JSON is malformed or not UTF-8") from exc
    return parse_gcp_payload(payload, annotation_filename=annotation_filename, expected_size_wh=expected_size_wh)


def parse_gcp_payload(
    payload: object,
    *,
    annotation_filename: str,
    expected_size_wh: tuple[int, int] | None = None,
) -> GCPAnnotation:
    if not isinstance(payload, dict):
        raise SongdoAnnotationError("GCP document must be an object")
    keys = set(payload)
    if not _GCP_REQUIRED <= keys or keys - _GCP_ALLOWED:
        raise SongdoAnnotationError("unsupported GCP schema fields")
    if payload["version"] not in _SUPPORTED_GCP_LABELME_VERSIONS:
        raise SongdoAnnotationError("unsupported GCP LabelMe version")
    if not isinstance(payload["flags"], dict):
        raise SongdoAnnotationError("GCP flags must be an object")
    if "stabilo_benchmark" in payload and not isinstance(payload["stabilo_benchmark"], dict):
        raise SongdoAnnotationError("stabilo_benchmark metadata must be an object")

    filename = PureWindowsPath(annotation_filename).name
    if filename != annotation_filename or not _GCP_FILENAME.fullmatch(filename):
        raise SongdoAnnotationError("GCP filename must be a six-digit frame ID ending in .json")
    file_frame_id = int(filename[:-5])
    image_width = _positive_int(payload["imageWidth"], "imageWidth")
    image_height = _positive_int(payload["imageHeight"], "imageHeight")
    if expected_size_wh is not None:
        if (image_width, image_height) != expected_size_wh:
            raise SongdoAnnotationError("GCP metadata dimensions disagree with the referenced image")

    image_path = payload["imagePath"]
    if not isinstance(image_path, str) or not image_path or "\x00" in image_path:
        raise SongdoAnnotationError("imagePath must be a non-empty relative path")
    posix_path = PurePosixPath(image_path)
    windows_path = PureWindowsPath(image_path)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise SongdoAnnotationError("imagePath must be relative")
    if not isinstance(payload["shapes"], list) or not payload["shapes"]:
        raise SongdoAnnotationError("GCP shapes must be a non-empty list")

    labels: list[str] = []
    points: list[tuple[float, float]] = []
    for shape in payload["shapes"]:
        if not isinstance(shape, dict) or not _SHAPE_REQUIRED <= set(shape) or set(shape) - _SHAPE_ALLOWED:
            raise SongdoAnnotationError("unsupported or malformed GCP shape schema")
        if shape["shape_type"] != "point":
            raise SongdoAnnotationError("GCP files may contain point shapes only")
        label = shape["label"]
        if not isinstance(label, str) or not label.strip():
            raise SongdoAnnotationError("GCP point labels must be non-empty strings")
        if not isinstance(shape["flags"], dict):
            raise SongdoAnnotationError("GCP shape flags must be an object")
        raw_points = shape["points"]
        if (not isinstance(raw_points, list) or len(raw_points) != 1
                or not isinstance(raw_points[0], list) or len(raw_points[0]) != 2):
            raise SongdoAnnotationError("each GCP point must contain exactly one (x,y) pair")
        xy: list[float] = []
        for item in raw_points[0]:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                raise SongdoAnnotationError("GCP coordinates must be finite numbers")
            xy.append(float(item))
        x, y = xy
        # Bound only by the closed image extent. Whether the endpoint denotes
        # a pixel center or a raster edge is intentionally left unresolved.
        if x < 0 or y < 0 or x > image_width or y > image_height:
            raise SongdoAnnotationError("GCP coordinate lies outside the declared image extent")
        labels.append(label.strip())
        points.append((x, y))
    if len(set(labels)) != len(labels):
        raise SongdoAnnotationError("GCP labels must be unique within a frame")

    image_data = payload["imageData"]
    if image_data is not None and not isinstance(image_data, str):
        raise SongdoAnnotationError("imageData must be null or a string")
    return GCPAnnotation(file_frame_id, image_path, image_width, image_height, tuple(labels), tuple(points))


def validate_gcp_image_reference(annotation: GCPAnnotation, *, annotation_dir: str) -> str:
    """Return a normalized case-relative image path; reject escape from the case tree."""
    base_parts = list(PurePosixPath(annotation_dir).parts)
    if PurePosixPath(annotation_dir).is_absolute() or ".." in base_parts:
        raise SongdoAnnotationError("annotation_dir must be a case-relative directory")
    combined: list[str] = []
    for part in (*base_parts, *PurePosixPath(annotation.image_path.replace("\\", "/")).parts):
        if part in ("", "."):
            continue
        if part == "..":
            if not combined:
                raise SongdoAnnotationError("GCP imagePath escapes the case directory")
            combined.pop()
        else:
            combined.append(part)
    normalized = "/".join(combined)
    if not normalized or normalized.startswith("/"):
        raise SongdoAnnotationError("GCP imagePath is not a valid case-relative image path")
    if PurePosixPath(normalized).name != f"{annotation.frame_id:06d}.jpg":
        raise SongdoAnnotationError("GCP imagePath frame ID does not match the annotation filename")
    return normalized


def parse_case_payload(payload: object, *, available_frame_ids: Sequence[int] | None = None) -> CaseReferences:
    if not isinstance(payload, dict):
        raise SongdoAnnotationError("CASE.json must contain an object")
    required = {"created", "video", "reference_index", "sampling", "seed", "frames", "n_frames"}
    allowed = required | {"cell", "metadata"}
    if not required <= set(payload) or set(payload) - allowed:
        raise SongdoAnnotationError("unsupported CASE.json schema")
    video = payload["video"]
    if not isinstance(video, dict) or not isinstance(video.get("path"), str) or not video["path"]:
        raise SongdoAnnotationError("CASE.json video path is missing")
    width = _positive_int(video.get("width"), "video.width")
    height = _positive_int(video.get("height"), "video.height")
    frames_raw = payload["frames"]
    if not isinstance(frames_raw, list) or not frames_raw:
        raise SongdoAnnotationError("CASE.json frames must be a non-empty list")
    frames = tuple(_frame_id(item, "frames[]") for item in frames_raw)
    n_frames = payload["n_frames"]
    if (len(set(frames)) != len(frames) or isinstance(n_frames, bool)
            or not isinstance(n_frames, int) or n_frames != len(frames)):
        raise SongdoAnnotationError("CASE.json frame IDs must be unique and n_frames must match")
    reference = _frame_id(payload["reference_index"], "reference_index")
    if reference not in frames:
        raise SongdoAnnotationError("CASE.json reference frame is not in frames")
    if available_frame_ids is not None:
        missing = sorted(set(frames) - set(available_frame_ids))
        extra = sorted(set(available_frame_ids) - set(frames))
        if missing or extra:
            raise SongdoAnnotationError(f"CASE.json/image frame set mismatch (missing={len(missing)}, extra={len(extra)})")
    return CaseReferences(reference, frames, video["path"], width, height)


def parse_oracle_payload(
    payload: object,
    *,
    available_frame_ids: Sequence[int] | None = None,
    expected_size_wh: tuple[int, int] | None = None,
) -> OracleReferences:
    if not isinstance(payload, dict):
        raise SongdoAnnotationError("ORACLE.json must contain an object")
    required = {"reference_index", "frame_size", "n_pairs", "n_failed", "failed_pairs", "homographies"}
    allowed = required | {"created", "pipeline", "diagnostics", "metadata", "caveat"}
    if not required <= set(payload) or set(payload) - allowed:
        raise SongdoAnnotationError("unsupported ORACLE.json schema")
    reference = _frame_id(payload["reference_index"], "oracle.reference_index")
    size = payload["frame_size"]
    if not isinstance(size, dict):
        raise SongdoAnnotationError("oracle frame_size must be an object")
    width = _positive_int(size.get("width"), "oracle.frame_size.width")
    height = _positive_int(size.get("height"), "oracle.frame_size.height")
    if expected_size_wh is not None and (width, height) != expected_size_wh:
        raise SongdoAnnotationError("oracle dimensions disagree with CASE/image dimensions")
    homographies = payload["homographies"]
    failed = payload["failed_pairs"]
    if not isinstance(homographies, dict) or not isinstance(failed, list):
        raise SongdoAnnotationError("oracle homographies and failed_pairs have invalid types")
    n_pairs, n_failed = payload["n_pairs"], payload["n_failed"]
    if (isinstance(n_pairs, bool) or not isinstance(n_pairs, int) or n_pairs < 0
            or isinstance(n_failed, bool) or not isinstance(n_failed, int) or n_failed < 0
            or n_pairs != len(homographies) or n_failed != len(failed)):
        raise SongdoAnnotationError("oracle pair counts disagree with records")
    if any(not isinstance(key, str) for key in failed):
        raise SongdoAnnotationError("oracle failed_pairs keys must be strings")
    failed_set = set(failed)
    if len(failed_set) != len(failed) or failed_set - set(homographies):
        raise SongdoAnnotationError("oracle failed_pairs contains duplicates or unknown keys")
    for key, matrix in homographies.items():
        match = _ORACLE_KEY.fullmatch(key) if isinstance(key, str) else None
        if not match or int(match.group(1)) != reference:
            raise SongdoAnnotationError("oracle pair key must be reference-frame -> current-frame")
        current = int(match.group(2))
        if available_frame_ids is not None and current not in set(available_frame_ids):
            raise SongdoAnnotationError("oracle pair references a missing sampled frame")
        if matrix is None:
            if key not in failed_set:
                raise SongdoAnnotationError("null oracle transform is absent from failed_pairs")
        else:
            if not isinstance(matrix, list) or len(matrix) != 3:
                raise SongdoAnnotationError("oracle homography must be 3x3")
            if key in failed_set:
                raise SongdoAnnotationError("oracle transform/failure status is inconsistent")
            if any(not isinstance(row, list) or len(row) != 3 for row in matrix):
                raise SongdoAnnotationError("oracle homography must be 3x3")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for row in matrix for v in row):
                raise SongdoAnnotationError("oracle homography must contain finite numbers")
    return OracleReferences(reference, width, height, tuple(sorted(homographies)), tuple(sorted(failed)))
