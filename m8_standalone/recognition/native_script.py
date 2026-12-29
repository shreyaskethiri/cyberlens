"""Conservative inspection of native PP-OCR text; never a verified plate identity."""

from __future__ import annotations

import re
from typing import Any, Dict


_MAINLAND_PROVINCES = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")
_LATIN = set("ABCDEFGHJKLMNPQRSTUVWXYZ")
_SERIAL = _LATIN | set("0123456789")


def inspect_native_plate_text(raw_text: str) -> Dict[str, Any]:
    """Report only a structural hint; neither glyphs nor jurisdiction are verified."""
    if not isinstance(raw_text, str):
        raise TypeError("Native OCR text must be a string")
    normalized = re.sub(r"\s+", "", raw_text).upper()
    has_han = any("\u4e00" <= ch <= "\u9fff" for ch in normalized)
    plausible = (
        len(normalized) in (7, 8)
        and normalized[0] in _MAINLAND_PROVINCES
        and normalized[1] in _LATIN
        and all(ch in _SERIAL for ch in normalized[2:])
    )
    return {
        "raw_text": raw_text,
        "normalized_text": normalized,
        "has_han": has_han,
        "structural_hint": "mainland_7_or_8_character_candidate" if plausible else "unmatched",
        "verification_status": "UNVERIFIED_OCR_OUTPUT",
    }
