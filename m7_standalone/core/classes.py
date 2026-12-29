"""COCO class taxonomy loader & configurable target filtering for M7."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, List, Optional, Set

CLASSES_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "classes.json"


@lru_cache(maxsize=1)
def load_class_config() -> Dict[str, object]:
    with open(CLASSES_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_coco_classes() -> List[str]:
    cfg = load_class_config()
    return list(cfg["coco_80_classes"])  # type: ignore[arg-type]


def get_coco_id_to_name() -> Dict[int, str]:
    return {i: name for i, name in enumerate(get_coco_classes())}


def resolve_allowed_classes(
    target_group: str = "vehicles_and_people",
    custom_classes: Optional[List[str]] = None,
) -> Optional[Set[str]]:
    """Return allowed lowercase class names or `None` when all supported classes are allowed."""
    valid = set(get_coco_classes())
    g = (target_group or "all").strip().lower()
    if g == "all":
        return None
    if g == "custom":
        selected = {str(c).strip().lower() for c in (custom_classes or []) if str(c).strip()}
        unknown = selected - valid
        if unknown:
            raise ValueError(
                f"Unsupported custom class names not in model vocabulary: {sorted(unknown)}. "
                f"Available COCO classes include {sorted(list(valid))[:12]}..."
            )
        return selected if selected else None

    groups: Dict[str, List[str]] = load_class_config().get("target_groups", {})  # type: ignore[assignment]
    if g not in groups:
        raise ValueError(f"Unknown target_group '{target_group}'. Allowed: {sorted(groups.keys()) + ['custom']}")
    vals = {str(v).lower() for v in groups[g]}
    return vals if vals else None
