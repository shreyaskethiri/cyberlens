"""RFC 8785 JSON Canonicalization Scheme serialization and hashing."""

import hashlib
import json
import math
from typing import Any


def _ecmascript_number_to_string(value: int | float) -> str:
    """Serialize a Python number as the corresponding ECMAScript binary64 number."""
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("JCS numbers must be finite IEEE 754 binary64 values") from exc
    if not math.isfinite(number):
        raise ValueError("JCS does not permit NaN or Infinity")
    if number == 0:
        return "0"

    text = repr(number).lower()
    sign = ""
    if text.startswith("-"):
        sign, text = "-", text[1:]
    if "e" in text:
        coefficient, exponent_text = text.split("e", 1)
        exponent = int(exponent_text)
    else:
        coefficient, exponent = text, 0

    integer_part, dot, fractional_part = coefficient.partition(".")
    digits = integer_part + fractional_part
    decimal_position = len(integer_part) + exponent

    leading_zeroes = len(digits) - len(digits.lstrip("0"))
    digits = digits[leading_zeroes:]
    decimal_position -= leading_zeroes
    digits = digits.rstrip("0") or "0"

    scientific_exponent = decimal_position - 1
    if -6 <= scientific_exponent < 21:
        if decimal_position <= 0:
            result = "0." + ("0" * -decimal_position) + digits
        elif decimal_position >= len(digits):
            result = digits + ("0" * (decimal_position - len(digits)))
        else:
            result = digits[:decimal_position] + "." + digits[decimal_position:]
        return sign + result

    mantissa = digits[0]
    if len(digits) > 1:
        mantissa += "." + digits[1:]
    exponent_sign = "+" if scientific_exponent >= 0 else ""
    return f"{sign}{mantissa}e{exponent_sign}{scientific_exponent}"


def _serialize_string(value: str) -> str:
    # JCS requires valid Unicode scalar values; reject lone surrogates.
    value.encode("utf-8")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _serialize(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return _ecmascript_number_to_string(value)
    if isinstance(value, str):
        return _serialize_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_serialize(item) for item in value) + "]"
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JCS object property names must be strings")
        keys = sorted(value, key=lambda key: key.encode("utf-16be"))
        pairs = (_serialize_string(key) + ":" + _serialize(value[key]) for key in keys)
        return "{" + ",".join(pairs) + "}"
    raise TypeError(f"Object of type {type(value).__name__} is not valid JSON data")


def canonical_json_dumps(obj: Any) -> str:
    """Serialize JSON-compatible data using RFC 8785 canonical rules."""
    return _serialize(obj)


def canonical_json_bytes(obj: Any) -> bytes:
    """Return the UTF-8 encoded bytes of canonical JSON."""
    return canonical_json_dumps(obj).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Compute the SHA-256 digest of the canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()
