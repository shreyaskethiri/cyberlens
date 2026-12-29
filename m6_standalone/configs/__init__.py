"""Preset configurations loader for standalone M6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PRESETS_PATH = Path(__file__).resolve().parent / "presets.json"


def load_m6_presets() -> List[Dict[str, Any]]:
    data = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    return list(data.get("presets", []))
