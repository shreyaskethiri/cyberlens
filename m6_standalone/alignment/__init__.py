"""Multi-frame registration & frame quality/diversity selection (standalone & M4-compatible)."""

from m6_standalone.alignment.registration import (
    estimate_shift_and_align,
    select_and_align_frames,
)

__all__ = ["estimate_shift_and_align", "select_and_align_frames"]
