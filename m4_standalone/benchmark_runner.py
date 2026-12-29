"""Mandatory preflight gate for standalone M4 Songdo benchmark runs.

All Songdo-dependent benchmark entry points must invoke
``run_songdo_benchmark`` instead of calling benchmark code directly. The full
inventory check happens synchronously before the callback is entered. This is
an application policy gate, not protection against a concurrent or privileged
filesystem modification after verification.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, TypeVar

from m4_standalone.dataset_safety import DatasetPolicyError, verify_dataset_for_run

T = TypeVar("T")
PROTECTED_SONGDO_ROOT = Path(r"C:\ProgramData\PS09\M4\data\songdo")


def run_songdo_benchmark(dataset_root: Path, benchmark: Callable[[Path], T]) -> T:
    """Verify the complete Songdo inventory before entering benchmark code.

    Only the protected production copy is accepted; the original research tree
    is not a benchmark input. The callback receives the resolved protected
    root only after successful verification. Failures propagate as
    ``DatasetPolicyError`` and the callback is never invoked.
    """
    root = Path(dataset_root).resolve(strict=True)
    if root.name.lower() != "songdo" or tuple(part.lower() for part in root.parts[-2:]) != ("data", "songdo"):
        raise DatasetPolicyError("Songdo benchmark runner requires the canonical data/songdo directory")

    if os.name != "nt":
        raise DatasetPolicyError("protected Songdo benchmark path is configured for Windows only")
    try:
        protected_root = Path(PROTECTED_SONGDO_ROOT).resolve(strict=True)
    except OSError as exc:
        raise DatasetPolicyError("protected Songdo copy is unavailable") from exc
    if root != protected_root:
        raise DatasetPolicyError("Songdo benchmark runner requires the protected ProgramData copy")

    result = verify_dataset_for_run(root)
    if not isinstance(result, dict) or result.get("verified") is not True:
        raise DatasetPolicyError("complete Songdo inventory verification did not succeed")

    return benchmark(root)
