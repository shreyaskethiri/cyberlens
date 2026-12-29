"""Canonical, versioned serialization and replay for M4 geometry experiments.

Replay schema v1 fixes the coordinate contract to integer pixel centers,
top-left origin, x-right/y-down, and forward source-to-destination transforms.
There is no runtime, timestamp, platform, or environment metadata in a record.

Finite float64 values are encoded as canonical ``float.hex()`` strings. This
preserves the exact binary64 value and avoids JSON decimal-rounding ambiguity.
Negative zero is normalized to positive zero when records are built; a loaded
negative-zero representation is rejected as non-canonical. Canonical JSON is
UTF-8, compact, with lexicographically sorted object keys and ordered arrays.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from m4_standalone.geometry import (
    Homography,
    center_aligned_resize,
    identity_transform,
    projective_transform,
    rotation,
    scale,
    translation,
    compose,
)

SCHEMA_ID = "ps09.m4.geometry-replay"
SCHEMA_VERSION = 1
COORDINATE_CONVENTION = "m4_integer_pixel_centers_y_down_v1"
TRANSFORM_DIRECTION = "forward_source_to_destination"
MAX_RECORD_BYTES = 1_048_576

_TOP_KEYS = {
    "schema",
    "schema_version",
    "coordinate_convention",
    "transform_direction",
    "input_space",
    "input_points_xy",
    "operations",
}
_OP_KEYS = {"type", "source_space", "destination_space", "parameters"}
_PARAMETER_KEYS = {
    "identity": set(),
    "translation": {"tx", "ty"},
    "rotation": {"angle_radians", "center_xy"},
    "scale": {"scale_x", "scale_y", "center_xy"},
    "center_aligned_resize": {"scale_x", "scale_y"},
    "projective": {"matrix"},
}


class ReplayRecordError(ValueError):
    """Raised when a replay record is unsupported, malformed, or unsafe."""


def _finite_float(value: object, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ReplayRecordError(f"{field} must be a real numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ReplayRecordError(f"{field} must be finite")
    if isinstance(value, (int, np.integer)) and int(result) != int(value):
        raise ReplayRecordError(f"{field} cannot be represented exactly as float64")
    if isinstance(value, np.floating) and np.asarray(value).dtype.itemsize > 8 and np.longdouble(result) != value:
        raise ReplayRecordError(f"{field} cannot be represented exactly as float64")
    return 0.0 if result == 0.0 else result


def _float_hex(value: object, field: str) -> str:
    return _finite_float(value, field).hex()


def _decode_float(value: object, field: str) -> float:
    if not isinstance(value, str):
        raise ReplayRecordError(f"{field} must be a canonical float64 hex string")
    try:
        decoded = float.fromhex(value)
    except (ValueError, OverflowError) as exc:
        raise ReplayRecordError(f"{field} is not a valid float64 hex string") from exc
    if not math.isfinite(decoded) or decoded.hex() != value or (decoded == 0.0 and math.copysign(1.0, decoded) < 0):
        raise ReplayRecordError(f"{field} is non-finite or non-canonical")
    return decoded


def _space(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReplayRecordError(f"{field} must be a non-empty coordinate-space name")
    return value


def _encode_pair(value: object, field: str) -> list[str]:
    if isinstance(value, (str, bytes)):
        raise ReplayRecordError(f"{field} must contain exactly two numeric coordinates")
    try:
        pair = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ReplayRecordError(f"{field} must contain exactly two numeric coordinates") from exc
    if len(pair) != 2:
        raise ReplayRecordError(f"{field} must contain exactly two numeric coordinates")
    return [_float_hex(pair[0], f"{field}[0]"), _float_hex(pair[1], f"{field}[1]")]


def _decode_pair(value: object, field: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ReplayRecordError(f"{field} must be a two-element array")
    return (_decode_float(value[0], f"{field}[0]"), _decode_float(value[1], f"{field}[1]"))


def _normalize_operation(operation: object, *, encoded: bool) -> dict[str, Any]:
    if not isinstance(operation, Mapping) or set(operation) != _OP_KEYS:
        raise ReplayRecordError("each operation must contain exactly type, source_space, destination_space, and parameters")
    kind = operation["type"]
    if not isinstance(kind, str) or kind not in _PARAMETER_KEYS:
        raise ReplayRecordError(f"unsupported geometry operation: {kind!r}")
    source = _space(operation["source_space"], "operation.source_space")
    destination = _space(operation["destination_space"], "operation.destination_space")
    parameters = operation["parameters"]
    if not isinstance(parameters, Mapping) or set(parameters) != _PARAMETER_KEYS[kind]:
        raise ReplayRecordError(f"{kind} parameters do not match schema v1")

    def number(key: str) -> str:
        value = parameters[key]
        if encoded:
            _decode_float(value, f"{kind}.{key}")
            return value
        return _float_hex(value, f"{kind}.{key}")

    normalized: dict[str, Any]
    if kind in {"identity"}:
        normalized = {}
    elif kind == "translation":
        normalized = {"tx": number("tx"), "ty": number("ty")}
    elif kind == "rotation":
        normalized = {"angle_radians": number("angle_radians"), "center_xy": _encoded_or_raw_pair(parameters["center_xy"], "rotation.center_xy", encoded)}
    elif kind == "scale":
        normalized = {"scale_x": number("scale_x"), "scale_y": number("scale_y"), "center_xy": _encoded_or_raw_pair(parameters["center_xy"], "scale.center_xy", encoded)}
    elif kind == "center_aligned_resize":
        normalized = {"scale_x": number("scale_x"), "scale_y": number("scale_y")}
    else:  # projective
        matrix = parameters["matrix"]
        if not isinstance(matrix, (list, tuple)) or len(matrix) != 3:
            raise ReplayRecordError("projective.matrix must be a 3x3 array")
        if any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in matrix):
            raise ReplayRecordError("projective.matrix must be a 3x3 array")
        if encoded:
            normalized = {"matrix": [[_decoded_hex_string(value, f"projective.matrix[{i}][{j}]") for j, value in enumerate(row)] for i, row in enumerate(matrix)]}
        else:
            normalized = {"matrix": [[_float_hex(value, f"projective.matrix[{i}][{j}]") for j, value in enumerate(row)] for i, row in enumerate(matrix)]}

    result = {"type": kind, "source_space": source, "destination_space": destination, "parameters": normalized}
    _operation_transform(result)  # Enforce geometry API validation at record boundary.
    return result


def _decoded_hex_string(value: object, field: str) -> str:
    _decode_float(value, field)
    return value  # type: ignore[return-value]


def _encoded_or_raw_pair(value: object, field: str, encoded: bool) -> list[str]:
    if encoded:
        if not isinstance(value, list) or len(value) != 2:
            raise ReplayRecordError(f"{field} must be a two-element array")
        return [_decoded_hex_string(value[0], f"{field}[0]"), _decoded_hex_string(value[1], f"{field}[1]")]
    return _encode_pair(value, field)


def _operation_transform(operation: Mapping[str, Any]) -> Homography:
    kind = operation["type"]
    source, destination = operation["source_space"], operation["destination_space"]
    parameters = operation["parameters"]
    if kind == "identity":
        if source != destination:
            raise ReplayRecordError("identity operation source_space and destination_space must match")
        return identity_transform(source)
    if kind == "translation":
        return translation(_decode_float(parameters["tx"], "translation.tx"), _decode_float(parameters["ty"], "translation.ty"), source_space=source, destination_space=destination)
    if kind == "rotation":
        center = _decode_pair(parameters["center_xy"], "rotation.center_xy")
        return rotation(_decode_float(parameters["angle_radians"], "rotation.angle_radians"), source_space=source, destination_space=destination, center_xy=center)
    if kind == "scale":
        center = _decode_pair(parameters["center_xy"], "scale.center_xy")
        return scale(_decode_float(parameters["scale_x"], "scale.scale_x"), _decode_float(parameters["scale_y"], "scale.scale_y"), source_space=source, destination_space=destination, center_xy=center)
    if kind == "center_aligned_resize":
        return center_aligned_resize(_decode_float(parameters["scale_x"], "resize.scale_x"), _decode_float(parameters["scale_y"], "resize.scale_y"), source_space=source, destination_space=destination)
    if kind == "projective":
        matrix = [[_decode_float(value, "projective.matrix") for value in row] for row in parameters["matrix"]]
        return projective_transform(matrix, source_space=source, destination_space=destination)
    raise ReplayRecordError(f"unsupported geometry operation: {kind!r}")


def build_replay_record(input_points_xy: object, operations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a normalized schema-v1 record from finite points and op specs.

    Operation specs use the schema shape, but numeric parameter values may be
    Python/NumPy real numbers; the returned record stores their exact float64
    hexadecimal encodings.
    """
    points = np.asarray(input_points_xy)
    if points.dtype.kind not in "iuf" or points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ReplayRecordError("input_points_xy must be a non-empty real numeric (N, 2) array")
    encoded_points = [_encode_pair(row, f"input_points_xy[{i}]") for i, row in enumerate(points)]
    if not isinstance(operations, Sequence) or isinstance(operations, (str, bytes)) or len(operations) == 0:
        raise ReplayRecordError("operations must be a non-empty ordered sequence")
    encoded_operations = [_normalize_operation(operation, encoded=False) for operation in operations]
    input_space = encoded_operations[0]["source_space"]
    previous = _operation_transform(encoded_operations[0])
    for operation in encoded_operations[1:]:
        current = _operation_transform(operation)
        try:
            previous = compose(previous, current)
        except (TypeError, ValueError) as exc:
            raise ReplayRecordError(f"operation coordinate spaces do not form a valid chain: {exc}") from exc
    return {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "transform_direction": TRANSFORM_DIRECTION,
        "input_space": input_space,
        "input_points_xy": encoded_points,
        "operations": encoded_operations,
    }


def _validate_record(record: object) -> dict[str, Any]:
    if not isinstance(record, Mapping) or set(record) != _TOP_KEYS:
        raise ReplayRecordError("replay record has missing or unexpected fields")
    if record["schema"] != SCHEMA_ID or type(record["schema_version"]) is not int or record["schema_version"] != SCHEMA_VERSION:
        raise ReplayRecordError("unsupported replay schema or version")
    if record["coordinate_convention"] != COORDINATE_CONVENTION:
        raise ReplayRecordError("unsupported coordinate convention")
    if record["transform_direction"] != TRANSFORM_DIRECTION:
        raise ReplayRecordError("unsupported transform direction")
    input_space = _space(record["input_space"], "input_space")
    points = record["input_points_xy"]
    if not isinstance(points, list) or not points:
        raise ReplayRecordError("input_points_xy must be a non-empty array")
    encoded_points = [_encoded_or_raw_pair(row, f"input_points_xy[{i}]", True) for i, row in enumerate(points)]
    operations = record["operations"]
    if not isinstance(operations, list) or not operations:
        raise ReplayRecordError("operations must be a non-empty ordered array")
    encoded_operations = [_normalize_operation(operation, encoded=True) for operation in operations]
    if encoded_operations[0]["source_space"] != input_space:
        raise ReplayRecordError("input_space does not match first operation source_space")
    previous = _operation_transform(encoded_operations[0])
    for operation in encoded_operations[1:]:
        try:
            previous = compose(previous, _operation_transform(operation))
        except (TypeError, ValueError) as exc:
            raise ReplayRecordError(f"operation coordinate spaces do not form a valid chain: {exc}") from exc
    return {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "coordinate_convention": COORDINATE_CONVENTION,
        "transform_direction": TRANSFORM_DIRECTION,
        "input_space": input_space,
        "input_points_xy": encoded_points,
        "operations": encoded_operations,
    }


def canonical_json_bytes(record: object) -> bytes:
    """Return the canonical UTF-8 JSON bytes after strict record validation."""
    normalized = _validate_record(record)
    try:
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ReplayRecordError("record cannot be canonically serialized") from exc


def record_sha256(record: object) -> str:
    """SHA-256 digest of the canonical record bytes."""
    return hashlib.sha256(canonical_json_bytes(record)).hexdigest()


def verify_record_sha256(record: object, expected_sha256: str) -> bool:
    """Compare a record with its separately stored lowercase SHA-256 digest."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_sha256
    ):
        raise ReplayRecordError("expected_sha256 must be 64 lowercase hexadecimal characters")
    actual = record_sha256(record)
    return hmac.compare_digest(actual, expected_sha256)


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReplayRecordError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ReplayRecordError(f"unsupported JSON numeric constant: {value}")


def load_replay_record(data: bytes | str) -> dict[str, Any]:
    """Parse and validate a saved record; input size is capped at 1 MiB."""
    if isinstance(data, bytes):
        if len(data) > MAX_RECORD_BYTES:
            raise ReplayRecordError("replay record exceeds maximum size")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ReplayRecordError("replay record is not valid UTF-8") from exc
    elif isinstance(data, str):
        if len(data.encode("utf-8")) > MAX_RECORD_BYTES:
            raise ReplayRecordError("replay record exceeds maximum size")
        text = data
    else:
        raise ReplayRecordError("replay record must be UTF-8 bytes or text")
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_json_constant)
    except ReplayRecordError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ReplayRecordError("replay record is malformed JSON") from exc
    return _validate_record(parsed)


def replay_record(record: object) -> np.ndarray:
    """Validate and execute the ordered operation chain on recorded points."""
    normalized = _validate_record(record)
    points = np.asarray([[_decode_float(v, "input point") for v in row] for row in normalized["input_points_xy"]], dtype=np.float64)
    transforms = [_operation_transform(operation) for operation in normalized["operations"]]
    composite = transforms[0]
    for transform in transforms[1:]:
        composite = compose(composite, transform)
    return composite.map_points(points)


def replay_sha256(record: object) -> str:
    """Hash the canonical record together with its exact replay output values."""
    normalized = _validate_record(record)
    output = replay_record(normalized)
    result = {
        "record_sha256": hashlib.sha256(canonical_json_bytes(normalized)).hexdigest(),
        "output_points_xy": [[_float_hex(value, "replay output") for value in row] for row in output],
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
